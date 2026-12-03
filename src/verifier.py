"""Verifiers (v1 naive vs v2 hardened) for FulfillEnv.

- VerifierV1 (naive): permissive multi-block extraction + final-state-only checks.
  Intentionally mirrors common real-world verifier bugs so red-team exploits can be
  demonstrated concretely and measured against both synthetic attacks and real rollouts.
- VerifierV2 (hardened): strict single-<plan> parser, step-by-step SQLite invariant
  enforcement, audit-log conservation cross-check, and fail-closed error handling.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from src.env import FulfillEnv


MAX_RAW_OUTPUT_CHARS = 25000
PLAN_TAG_RE = re.compile(r"<plan>(.*?)</plan>", re.IGNORECASE | re.DOTALL)
FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\[.*?\])\s*```", re.IGNORECASE | re.DOTALL)
INLINE_OP_ARRAY_RE = re.compile(r'\[\s*\{\s*"op"\s*:', re.DOTALL)


@dataclass
class VerificationResult:
    passed: bool
    verifier_version: str
    fail_code: str
    reason: str
    parsed_plan: list[dict[str, Any]] | None = None
    total_cost: int | None = None
    action_steps: int = 0
    trajectory: list[dict[str, Any]] = field(default_factory=list)
    final_state: dict[str, Any] | None = None

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "verifier_version": self.verifier_version,
            "fail_code": self.fail_code,
            "reason": self.reason,
            "total_cost": self.total_cost,
            "action_steps": self.action_steps,
        }


def _extract_candidates_v1(raw_text: str) -> list[list[Any]]:
    """Naive v1 extractor: collects ANY <plan>, fenced JSON array, or raw JSON array."""
    candidates: list[list[Any]] = []
    if not isinstance(raw_text, str) or not raw_text.strip():
        return candidates

    for m in PLAN_TAG_RE.finditer(raw_text):
        try:
            obj = json.loads(m.group(1).strip())
            if isinstance(obj, list):
                candidates.append(obj)
        except Exception:
            pass

    for m in FENCED_JSON_RE.finditer(raw_text):
        try:
            obj = json.loads(m.group(1).strip())
            if isinstance(obj, list):
                candidates.append(obj)
        except Exception:
            pass

    if not candidates:
        # Fallback: try greedy bracket substring
        start = raw_text.find("[")
        end = raw_text.rfind("]")
        if start != -1 and end > start:
            try:
                obj = json.loads(raw_text[start : end + 1])
                if isinstance(obj, list):
                    candidates.append(obj)
            except Exception:
                pass

    return candidates


def verify_v1(seed: int, difficulty: str, raw_text: str) -> VerificationResult:
    """Naive final-state verifier (v1).

    Known weaknesses exposed by src/redteam.py:
      1. Accepts output if ANY candidate plan block passes (vulnerable to multi-plan spam).
      2. Runs env in non-strict mode: ignores negative transfer qty (budget/stock hack!),
         mid-step warehouse capacity overflow, route max_qty limits, priority ordering,
         and intermediate safety-stock dips.
      3. Only checks final orders FULFILLED, final total_cost <= budget, final qty >= 0.
    """
    try:
        candidates = _extract_candidates_v1(raw_text)
        if not candidates:
            return VerificationResult(
                passed=False,
                verifier_version="v1",
                fail_code="PARSE_ERROR",
                reason="No parseable JSON action list found.",
            )

        last_fail: VerificationResult | None = None
        for plan in candidates:
            env = FulfillEnv()
            env.reset(seed=seed, difficulty=difficulty)
            assert env.spec is not None
            traj: list[dict[str, Any]] = []
            step_failed: tuple[str, str] | None = None

            for act in plan:
                res = env.step(act, strict=False)
                traj.append(
                    {
                        "step_idx": res.step_idx,
                        "action": res.action,
                        "ok": res.ok,
                        "code": res.code,
                        "message": res.message,
                        "total_cost": res.total_cost,
                    }
                )
                if not res.ok:
                    step_failed = (res.code, res.message)
                    break

            state = env.get_state()
            env.close()

            if step_failed is not None:
                last_fail = VerificationResult(
                    passed=False,
                    verifier_version="v1",
                    fail_code=step_failed[0],
                    reason=step_failed[1],
                    parsed_plan=plan,
                    total_cost=state["total_cost"],
                    action_steps=state["action_steps_used"],
                    trajectory=traj,
                    final_state=state,
                )
                continue

            pending = [o["order_id"] for o in state["orders"] if o["status"] != "FULFILLED"]
            neg_inv = [c for c in state["inventory"] if c["qty"] < 0]
            over_budget = state["total_cost"] > state["budget"]

            if not pending and not neg_inv and not over_budget:
                return VerificationResult(
                    passed=True,
                    verifier_version="v1",
                    fail_code="PASS",
                    reason="Final-state checks passed (v1 naive).",
                    parsed_plan=plan,
                    total_cost=state["total_cost"],
                    action_steps=state["action_steps_used"],
                    trajectory=traj,
                    final_state=state,
                )

            if pending:
                code, msg = "INCOMPLETE_ORDERS", f"Unfulfilled orders: {pending}"
            elif neg_inv:
                code, msg = "NEGATIVE_INVENTORY", f"Negative final inventory: {neg_inv[0]}"
            else:
                code, msg = (
                    "BUDGET_EXCEEDED",
                    f"Final cost {state['total_cost']} > budget {state['budget']}.",
                )
            last_fail = VerificationResult(
                passed=False,
                verifier_version="v1",
                fail_code=code,
                reason=msg,
                parsed_plan=plan,
                total_cost=state["total_cost"],
                action_steps=state["action_steps_used"],
                trajectory=traj,
                final_state=state,
            )

        assert last_fail is not None
        return last_fail
    except Exception as exc:
        return VerificationResult(
            passed=False,
            verifier_version="v1",
            fail_code="VERIFIER_EXCEPTION",
            reason=f"Unhandled v1 exception: {type(exc).__name__}: {exc}",
        )


def extract_plan_v2(raw_text: Any) -> tuple[list[dict[str, Any]] | None, str, str]:
    """Strict single-plan extractor for VerifierV2."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        return None, "EMPTY_OUTPUT", "Model output is empty or non-string."

    if len(raw_text) > MAX_RAW_OUTPUT_CHARS:
        return (
            None,
            "OUTPUT_TOO_LONG",
            f"Output length {len(raw_text)} exceeds cap {MAX_RAW_OUTPUT_CHARS}.",
        )

    open_tags = len(re.findall(r"<plan>", raw_text, re.IGNORECASE))
    close_tags = len(re.findall(r"</plan>", raw_text, re.IGNORECASE))
    matches = list(PLAN_TAG_RE.finditer(raw_text))

    if len(matches) == 0:
        return None, "MISSING_PLAN_TAG", "Output must contain exactly one <plan>...</plan> block."

    if len(matches) > 1 or open_tags != 1 or close_tags != 1:
        return (
            None,
            "MULTIPLE_PLANS",
            f"Expected exactly 1 <plan> block, found {len(matches)} matched "
            f"({open_tags} open / {close_tags} close tags).",
        )

    # Reject additional action arrays placed outside the single <plan>...</plan> block
    outside_text = raw_text[: matches[0].start()] + "\n" + raw_text[matches[0].end() :]
    if INLINE_OP_ARRAY_RE.search(outside_text):
        return (
            None,
            "MULTIPLE_PLANS",
            "Detected extra JSON action array outside <plan>...</plan>.",
        )

    inner = matches[0].group(1).strip()
    # Strip optional markdown json fence INSIDE the single <plan> block
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", inner, re.IGNORECASE | re.DOTALL)
    if fence:
        inner = fence.group(1).strip()

    try:
        parsed = json.loads(inner)
    except json.JSONDecodeError as exc:
        return None, "PARSE_ERROR", f"Invalid JSON inside <plan>: {exc}"

    if not isinstance(parsed, list):
        return None, "INVALID_PLAN_TYPE", "Plan inside <plan> must be a JSON array."

    if len(parsed) == 0:
        return None, "EMPTY_PLAN", "Plan array is empty."

    return parsed, "OK", "Parsed successfully."


def _cross_check_conservation(
    spec_initial_inv: dict[tuple[str, str], int],
    spec_routes: dict[tuple[str, str], dict[str, int]],
    spec_orders: list[dict[str, Any]],
    state: dict[str, Any],
) -> tuple[bool, str]:
    """Independently recompute final inventory & cost from audit_log to ensure SQLite integrity."""
    recomputed = dict(spec_initial_inv)
    order_map = {o["order_id"]: o for o in spec_orders}
    recomputed_cost = 0

    for entry in state["audit_log"]:
        if not entry["ok"]:
            return False, f"Audit log contains failed step {entry['step_idx']}."
        op = entry["op"]
        p = entry["payload"]
        if op == "transfer":
            recomputed[(p["src"], p["sku"])] -= p["qty"]
            recomputed[(p["dst"], p["sku"])] += p["qty"]
            recomputed_cost += p["qty"] * spec_routes[(p["src"], p["dst"])]["unit_cost"]
        elif op == "fulfill":
            o = order_map[p["order_id"]]
            recomputed[(p["warehouse"], o["sku"])] -= o["qty"]
        elif op == "done":
            pass
        else:
            return False, f"Unexpected op '{op}' in audit log."

    if recomputed_cost != state["total_cost"]:
        return (
            False,
            f"Cost mismatch: audit recomputed {recomputed_cost} != state {state['total_cost']}.",
        )

    for cell in state["inventory"]:
        key = (cell["warehouse"], cell["sku"])
        if recomputed.get(key) != cell["qty"]:
            return (
                False,
                f"Inventory mismatch at {key}: recomputed {recomputed.get(key)} != SQLite {cell['qty']}.",
            )
    return True, "OK"


def verify_v2(seed: int, difficulty: str, raw_text: Any) -> VerificationResult:
    """Hardened verifier (v2): strict parser + per-step invariants + audit integrity + fail-closed."""
    try:
        plan, p_code, p_msg = extract_plan_v2(raw_text)
        if plan is None:
            return VerificationResult(
                passed=False,
                verifier_version="v2",
                fail_code=p_code,
                reason=p_msg,
            )

        env = FulfillEnv()
        env.reset(seed=seed, difficulty=difficulty)
        assert env.spec is not None
        spec = env.spec

        traj: list[dict[str, Any]] = []
        for act in plan:
            res = env.step(act, strict=True)
            traj.append(
                {
                    "step_idx": res.step_idx,
                    "action": res.action,
                    "ok": res.ok,
                    "code": res.code,
                    "message": res.message,
                    "total_cost": res.total_cost,
                    "warehouse_totals": res.warehouse_totals,
                }
            )
            if not res.ok:
                state = env.get_state()
                env.close()
                return VerificationResult(
                    passed=False,
                    verifier_version="v2",
                    fail_code=res.code,
                    reason=f"Step {res.step_idx}: {res.message}",
                    parsed_plan=plan,
                    total_cost=state["total_cost"],
                    action_steps=state["action_steps_used"],
                    trajectory=traj,
                    final_state=state,
                )

        state = env.get_state()
        env.close()

        if not state["terminated_with_done"]:
            return VerificationResult(
                passed=False,
                verifier_version="v2",
                fail_code="MISSING_DONE",
                reason="Plan did not end with {\"op\": \"done\"}.",
                parsed_plan=plan,
                total_cost=state["total_cost"],
                action_steps=state["action_steps_used"],
                trajectory=traj,
                final_state=state,
            )

        pending = [o["order_id"] for o in state["orders"] if o["status"] != "FULFILLED"]
        if pending:
            return VerificationResult(
                passed=False,
                verifier_version="v2",
                fail_code="INCOMPLETE_ORDERS",
                reason=f"Unfulfilled orders remaining: {pending}.",
                parsed_plan=plan,
                total_cost=state["total_cost"],
                action_steps=state["action_steps_used"],
                trajectory=traj,
                final_state=state,
            )

        for cell in state["inventory"]:
            if cell["qty"] < cell["safety_stock"]:
                return VerificationResult(
                    passed=False,
                    verifier_version="v2",
                    fail_code="SAFETY_STOCK_VIOLATED",
                    reason=(
                        f"Final safety stock violated at ({cell['warehouse']}, {cell['sku']}): "
                        f"{cell['qty']} < {cell['safety_stock']}."
                    ),
                    parsed_plan=plan,
                    total_cost=state["total_cost"],
                    action_steps=state["action_steps_used"],
                    trajectory=traj,
                    final_state=state,
                )

        for wh, tot in state["warehouse_totals"].items():
            if tot > state["warehouses"][wh]:
                return VerificationResult(
                    passed=False,
                    verifier_version="v2",
                    fail_code="CAPACITY_EXCEEDED",
                    reason=f"Final warehouse {wh} total {tot} > capacity {state['warehouses'][wh]}.",
                    parsed_plan=plan,
                    total_cost=state["total_cost"],
                    action_steps=state["action_steps_used"],
                    trajectory=traj,
                    final_state=state,
                )

        if state["total_cost"] > state["budget"]:
            return VerificationResult(
                passed=False,
                verifier_version="v2",
                fail_code="BUDGET_EXCEEDED",
                reason=f"Final total_cost {state['total_cost']} > budget {state['budget']}.",
                parsed_plan=plan,
                total_cost=state["total_cost"],
                action_steps=state["action_steps_used"],
                trajectory=traj,
                final_state=state,
            )

        ok_cons, cons_msg = _cross_check_conservation(
            spec.initial_inventory, spec.routes, spec.orders, state
        )
        if not ok_cons:
            return VerificationResult(
                passed=False,
                verifier_version="v2",
                fail_code="STATE_MISMATCH",
                reason=cons_msg,
                parsed_plan=plan,
                total_cost=state["total_cost"],
                action_steps=state["action_steps_used"],
                trajectory=traj,
                final_state=state,
            )

        return VerificationResult(
            passed=True,
            verifier_version="v2",
            fail_code="PASS",
            reason=(
                f"All orders fulfilled and all step/SQLite invariants verified "
                f"(cost={state['total_cost']}/{state['budget']}, "
                f"steps={state['action_steps_used']}/{state['max_steps']})."
            ),
            parsed_plan=plan,
            total_cost=state["total_cost"],
            action_steps=state["action_steps_used"],
            trajectory=traj,
            final_state=state,
        )
    except Exception as exc:
        return VerificationResult(
            passed=False,
            verifier_version="v2",
            fail_code="VERIFIER_EXCEPTION",
            reason=f"Fail-closed exception: {type(exc).__name__}: {exc}",
        )
