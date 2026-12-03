"""Offline deterministic verifier, filter, deduplicator, and reporter for FulfillEnv datasets.

Reads data/raw_rollouts.jsonl (zero API calls required) and deterministically computes:
  - data/dataset_kept.jsonl     : Deduplicated VerifierV2 PASS trajectories (SFT-ready)
  - data/dataset_rejected.jsonl : All VerifierV2 FAIL rollouts with structured fail_code & reason
  - data/dataset_dpo_pairs.jsonl: Preference pairs (chosen PASS vs rejected FAIL) for mixed tasks
  - data/summary.json           : Complete reproducible statistics, v1-vs-v2 audit, red-team results
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.env import FulfillEnv, generate_task
from src.redteam import run_redteam_suite
from src.solver import verify_reference_solution
from src.verifier import verify_v1, verify_v2


def canonical_plan_hash(plan: list[dict[str, Any]]) -> str:
    canon = json.dumps(plan, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()[:16]


def process_rollouts(
    raw_path: Path,
    out_dir: Path,
    include_redteam: bool = True,
) -> dict[str, Any]:
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw rollouts file not found: {raw_path}")

    raw_records: list[dict[str, Any]] = []
    with raw_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                raw_records.append(json.loads(line))

    if not raw_records:
        raise ValueError(f"Raw rollouts file is empty: {raw_path}")

    # Deterministic ordering regardless of concurrent generation completion order
    raw_records.sort(key=lambda r: (int(r["seed"]), str(r["difficulty"]), int(r["rollout_idx"])))

    out_dir.mkdir(parents=True, exist_ok=True)

    kept_rows: list[dict[str, Any]] = []
    rejected_rows: list[dict[str, Any]] = []
    seen_task_plan: set[tuple[int, str, str]] = set()

    # Per-task aggregation for SFT / DPO / RLVR signal analysis
    task_outcomes: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)

    v1_pass_count = 0
    v2_pass_count = 0
    v1_pass_v2_fail_rows: list[dict[str, Any]] = []
    v1_fail_v2_pass_count = 0
    api_error_count = 0
    duplicates_removed = 0
    fail_code_counts: Counter[str] = Counter()
    v1_bypass_fail_codes: Counter[str] = Counter()

    models_seen: set[str] = set()
    difficulties_seen: set[str] = set()
    temperatures_seen: set[float] = set()
    thinking_budgets_seen: set[Any] = set()
    dates_seen: set[str] = set()

    for rec in raw_records:
        seed = int(rec["seed"])
        diff = str(rec["difficulty"])
        r_idx = int(rec["rollout_idx"])
        raw_out = rec.get("raw_output", "")
        api_err = rec.get("api_error")

        models_seen.add(str(rec.get("model", "unknown")))
        difficulties_seen.add(diff)
        if rec.get("temperature") is not None:
            temperatures_seen.add(float(rec["temperature"]))
        thinking_budgets_seen.add(rec.get("thinking_budget"))
        ts = str(rec.get("timestamp_utc", ""))
        if len(ts) >= 10:
            dates_seen.add(ts[:10])

        if api_err is not None:
            api_error_count += 1

        r1 = verify_v1(seed, diff, raw_out)
        r2 = verify_v2(seed, diff, raw_out)

        if r1.passed:
            v1_pass_count += 1
        if r2.passed:
            v2_pass_count += 1
        if r1.passed and not r2.passed:
            v1_bypass_fail_codes[r2.fail_code] += 1
            v1_pass_v2_fail_rows.append(
                {
                    "seed": seed,
                    "difficulty": diff,
                    "rollout_idx": r_idx,
                    "v2_fail_code": r2.fail_code,
                    "v2_reason": r2.reason,
                }
            )
        if (not r1.passed) and r2.passed:
            v1_fail_v2_pass_count += 1

        spec = generate_task(seed, diff)
        prompt = rec.get("prompt")
        if not prompt:
            env = FulfillEnv()
            env.reset(seed, diff)
            prompt = env.render_prompt()
            env.close()

        task_id = f"fulfill_{diff}_seed{seed:03d}"

        if r2.passed:
            assert r2.parsed_plan is not None
            p_hash = canonical_plan_hash(r2.parsed_plan)
            dedupe_key = (seed, diff, p_hash)
            is_dup = dedupe_key in seen_task_plan
            row = {
                "task_id": task_id,
                "seed": seed,
                "difficulty": diff,
                "rollout_idx": r_idx,
                "model": rec.get("model"),
                "temperature": rec.get("temperature"),
                "prompt": prompt,
                "completion": raw_out,
                "parsed_plan": r2.parsed_plan,
                "plan_hash": p_hash,
                "total_cost": r2.total_cost,
                "budget": spec.budget,
                "action_steps": r2.action_steps,
                "max_steps": spec.max_steps,
                "verifier_version": "v2",
                "verify_reason": r2.reason,
                "trajectory": r2.trajectory,
            }
            if is_dup:
                duplicates_removed += 1
            else:
                seen_task_plan.add(dedupe_key)
                kept_rows.append(row)

            task_outcomes[(seed, diff)].append(
                {
                    "passed": True,
                    "rollout_idx": r_idx,
                    "prompt": prompt,
                    "completion": raw_out,
                    "total_cost": r2.total_cost,
                    "action_steps": r2.action_steps,
                    "plan_hash": p_hash,
                    "fail_code": "PASS",
                    "reason": r2.reason,
                }
            )
        else:
            code = "API_ERROR" if api_err is not None and not raw_out else r2.fail_code
            fail_code_counts[code] += 1
            rejected_row = {
                "task_id": task_id,
                "seed": seed,
                "difficulty": diff,
                "rollout_idx": r_idx,
                "model": rec.get("model"),
                "temperature": rec.get("temperature"),
                "fail_code": code,
                "reason": r2.reason if api_err is None else f"API error: {api_err}",
                "v1_would_have_passed": r1.passed,
                "finish_reason": rec.get("finish_reason"),
                "total_cost": r2.total_cost,
                "budget": spec.budget,
                "action_steps": r2.action_steps,
                "max_steps": spec.max_steps,
                "parsed_plan": r2.parsed_plan,
                "raw_output": raw_out,
                "trajectory": r2.trajectory,
            }
            rejected_rows.append(rejected_row)
            task_outcomes[(seed, diff)].append(
                {
                    "passed": False,
                    "rollout_idx": r_idx,
                    "prompt": prompt,
                    "completion": raw_out,
                    "total_cost": r2.total_cost,
                    "action_steps": r2.action_steps,
                    "plan_hash": None,
                    "fail_code": code,
                    "reason": rejected_row["reason"],
                }
            )

    # Build DPO preference pairs from mixed tasks (tasks having both >=1 PASS and >=1 FAIL)
    dpo_pairs: list[dict[str, Any]] = []
    tasks_with_any_pass = 0
    tasks_mixed = 0
    tasks_all_pass = 0
    tasks_all_fail = 0
    all_fail_seeds: list[int] = []
    reference_solvable_count = 0

    for (seed, diff), outcomes in sorted(task_outcomes.items()):
        _, ref_ok, _ = verify_reference_solution(seed, diff)
        if ref_ok:
            reference_solvable_count += 1

        passes = [o for o in outcomes if o["passed"]]
        fails = [o for o in outcomes if not o["passed"] and o["fail_code"] != "API_ERROR"]
        if passes:
            tasks_with_any_pass += 1
        if passes and fails:
            tasks_mixed += 1
            # Prefer lowest-cost PASS as chosen, pair with up to 1 non-empty FAIL (or first FAIL)
            best_pass = min(passes, key=lambda x: (x["total_cost"] or 10**9, x["action_steps"]))
            non_empty_fails = [f for f in fails if (f["completion"] or "").strip()]
            chosen_fail = non_empty_fails[0] if non_empty_fails else fails[0]
            dpo_pairs.append(
                {
                    "task_id": f"fulfill_{diff}_seed{seed:03d}",
                    "seed": seed,
                    "difficulty": diff,
                    "prompt": best_pass["prompt"],
                    "chosen": best_pass["completion"],
                    "rejected": chosen_fail["completion"],
                    "chosen_cost": best_pass["total_cost"],
                    "chosen_steps": best_pass["action_steps"],
                    "rejected_fail_code": chosen_fail["fail_code"],
                    "rejected_reason": chosen_fail["reason"],
                }
            )
        elif passes and not fails:
            tasks_all_pass += 1
        else:
            tasks_all_fail += 1
            all_fail_seeds.append(seed)

    # Write output JSONL files
    kept_path = out_dir / "dataset_kept.jsonl"
    rejected_path = out_dir / "dataset_rejected.jsonl"
    dpo_path = out_dir / "dataset_dpo_pairs.jsonl"
    summary_path = out_dir / "summary.json"

    for path, rows in ((kept_path, kept_rows), (rejected_path, rejected_rows), (dpo_path, dpo_pairs)):
        with path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    total_rollouts = len(raw_records)
    valid_rollouts = total_rollouts - api_error_count
    n_tasks = len(task_outcomes)
    k_values = sorted({len(v) for v in task_outcomes.values()})
    pass_rate_v2 = v2_pass_count / valid_rollouts if valid_rollouts > 0 else 0.0
    pass_rate_v1 = v1_pass_count / valid_rollouts if valid_rollouts > 0 else 0.0

    # Theoretical mixed-task fraction 1 - p^k - (1 - p)^k if constant k
    k_avg = total_rollouts / n_tasks if n_tasks > 0 else 0.0
    p = pass_rate_v2
    theoretical_mixed_frac = (
        1.0 - (p**k_avg) - ((1.0 - p) ** k_avg) if k_avg >= 1 else 0.0
    )

    primary_diff = sorted(difficulties_seen)[0] if len(difficulties_seen) == 1 else "medium"
    redteam_summary = run_redteam_suite(primary_diff) if include_redteam else None

    summary = {
        "config": {
            "raw_file": str(raw_path).replace("\\", "/"),
            "models": sorted(models_seen),
            "dates_utc": sorted(dates_seen),
            "difficulties": sorted(difficulties_seen),
            "temperatures": sorted(temperatures_seen),
            "thinking_budgets": sorted([str(x) for x in thinking_budgets_seen]),
            "seed_min": min(s for s, _ in task_outcomes),
            "seed_max": max(s for s, _ in task_outcomes),
            "num_tasks": n_tasks,
            "rollouts_per_task": k_values[0] if len(k_values) == 1 else k_values,
        },
        "funnel": {
            "total_rollouts": total_rollouts,
            "api_errors": api_error_count,
            "evaluated_rollouts": valid_rollouts,
            "v1_pass_count": v1_pass_count,
            "v1_pass_rate": round(pass_rate_v1, 4),
            "v2_pass_count": v2_pass_count,
            "v2_pass_rate": round(pass_rate_v2, 4),
            "v1_pass_v2_fail_caught_on_real_pool": len(v1_pass_v2_fail_rows),
            "v1_fail_v2_pass": v1_fail_v2_pass_count,
            "v1_bypass_breakdown_on_real_pool": dict(v1_bypass_fail_codes.most_common()),
            "duplicates_removed": duplicates_removed,
            "kept_after_dedupe": len(kept_rows),
            "rejected_count": len(rejected_rows),
            "dpo_pairs_count": len(dpo_pairs),
        },
        "task_signal": {
            "tasks_total": n_tasks,
            "reference_solver_verified_solvable": reference_solvable_count,
            "tasks_with_any_pass_sft": tasks_with_any_pass,
            "tasks_mixed_pass_and_fail_dpo_rl": tasks_mixed,
            "tasks_all_pass": tasks_all_pass,
            "tasks_all_fail": tasks_all_fail,
            "all_fail_seeds": all_fail_seeds,
            "observed_mixed_fraction": round(tasks_mixed / n_tasks, 4) if n_tasks else 0.0,
            "theoretical_mixed_fraction_uniform_p": round(theoretical_mixed_frac, 4),
        },
        "fail_code_breakdown": dict(fail_code_counts.most_common()),
        "v1_pass_v2_fail_examples": v1_pass_v2_fail_rows[:10],
        "redteam_summary": (
            {
                "difficulty": redteam_summary["difficulty"],
                "attack_cases": redteam_summary["attack_cases"],
                "v1_exploits_bypassed": redteam_summary["v1_exploits_bypassed"],
                "v1_bypassed_ids": redteam_summary["v1_bypassed_ids"],
                "v2_exploits_bypassed": redteam_summary["v2_exploits_bypassed"],
                "v2_false_negatives": redteam_summary["v2_false_negatives"],
                "prompt_leakage_audit": redteam_summary["prompt_leakage_audit"],
            }
            if redteam_summary
            else None
        ),
    }

    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def print_summary(summary: dict[str, Any]) -> None:
    cfg = summary["config"]
    fun = summary["funnel"]
    sig = summary["task_signal"]
    print("=== FulfillEnv Offline Verification & Dataset Summary ===")
    print(
        f"Config : model={cfg['models']} | diff={cfg['difficulties']} | "
        f"seeds={cfg['seed_min']}..{cfg['seed_max']} (N={cfg['num_tasks']}, k={cfg['rollouts_per_task']}) | "
        f"temp={cfg['temperatures']}"
    )
    print(
        f"Funnel : {fun['total_rollouts']} raw ({fun['api_errors']} api_err) -> "
        f"V2 PASS {fun['v2_pass_count']}/{fun['evaluated_rollouts']} ({fun['v2_pass_rate']*100:.1f}%) -> "
        f"Kept (deduped) {fun['kept_after_dedupe']} (removed {fun['duplicates_removed']} dups) | "
        f"Rejected {fun['rejected_count']} | DPO pairs {fun['dpo_pairs_count']}"
    )
    print(
        f"V1->V2 : V1 passed {fun['v1_pass_count']} ({fun['v1_pass_rate']*100:.1f}%) vs "
        f"V2 passed {fun['v2_pass_count']} ({fun['v2_pass_rate']*100:.1f}%) | "
        f"Real-pool false-PASS caught by V2: {fun['v1_pass_v2_fail_caught_on_real_pool']} "
        f"{fun['v1_bypass_breakdown_on_real_pool']}"
    )
    print(
        f"Tasks  : {sig['reference_solver_verified_solvable']}/{sig['tasks_total']} solver-verified solvable | "
        f"SFT (>=1 PASS)={sig['tasks_with_any_pass_sft']} | "
        f"Mixed (PASS+FAIL)={sig['tasks_mixed_pass_and_fail_dpo_rl']} ({sig['observed_mixed_fraction']*100:.1f}%) | "
        f"All-PASS={sig['tasks_all_pass']} | All-FAIL={sig['tasks_all_fail']}"
    )
    print("Failure breakdown:")
    for code, cnt in summary["fail_code_breakdown"].items():
        print(f"  - {code:28s}: {cnt}")
    rt = summary.get("redteam_summary")
    if rt:
        print(
            f"RedTeam: V1 bypassed {rt['v1_exploits_bypassed']}/{rt['attack_cases']} | "
            f"V2 bypassed {rt['v2_exploits_bypassed']}/{rt['attack_cases']} | "
            f"V2 false neg={rt['v2_false_negatives']} | "
            f"Prompt leaks={rt['prompt_leakage_audit']['leaks_found']}/{rt['prompt_leakage_audit']['seeds_checked']}"
        )


def main() -> None:
    p = argparse.ArgumentParser(description="Offline verify, filter, and summarize FulfillEnv rollouts.")
    p.add_argument("--raw", type=Path, default=Path("data/raw_rollouts.jsonl"))
    p.add_argument("--out-dir", type=Path, default=Path("data"))
    p.add_argument("--no-redteam", action="store_true")
    args = p.parse_args()

    summary = process_rollouts(args.raw, args.out_dir, include_redteam=not args.no_redteam)
    print_summary(summary)


if __name__ == "__main__":
    main()
