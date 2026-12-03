"""FulfillEnv: SQLite-backed Multi-Warehouse Logistics & Order Fulfillment Environment.

Provides the standard environment lifecycle:
  - reset(seed, difficulty) -> initial observation
  - actions_schema()        -> allowed action specifications
  - step(action)            -> executes one action against SQLite and updates audit_log
  - get_state()             -> deterministic snapshot read directly from SQLite tables
"""

from __future__ import annotations

import json
import random
import sqlite3
from dataclasses import dataclass, field
from typing import Any


VALID_DIFFICULTIES = ("easy", "medium", "hard")


@dataclass(frozen=True)
class TaskSpec:
    """Public specification of a FulfillEnv task (contains NO reference solution)."""

    seed: int
    difficulty: str
    warehouses: dict[str, int]  # wh_id -> capacity
    skus: list[str]
    initial_inventory: dict[tuple[str, str], int]  # (wh_id, sku) -> qty
    safety_stock: dict[tuple[str, str], int]  # (wh_id, sku) -> min qty
    routes: dict[tuple[str, str], dict[str, int]]  # (src, dst) -> {unit_cost, max_qty}
    orders: list[dict[str, Any]]  # [{order_id, sku, qty, priority, allowed_warehouses}]
    budget: int
    max_steps: int

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "difficulty": self.difficulty,
            "budget": self.budget,
            "max_steps": self.max_steps,
            "skus": list(self.skus),
            "warehouses": dict(self.warehouses),
            "inventory": [
                {
                    "warehouse": wh,
                    "sku": sku,
                    "qty": self.initial_inventory[(wh, sku)],
                    "safety_stock": self.safety_stock[(wh, sku)],
                    "available": self.initial_inventory[(wh, sku)]
                    - self.safety_stock[(wh, sku)],
                }
                for wh in sorted(self.warehouses)
                for sku in self.skus
            ],
            "routes": [
                {
                    "src": src,
                    "dst": dst,
                    "unit_cost": meta["unit_cost"],
                    "max_qty": meta["max_qty"],
                }
                for (src, dst), meta in sorted(self.routes.items())
            ],
            "orders": [dict(o) for o in self.orders],
        }


@dataclass
class StepResult:
    step_idx: int
    action: dict[str, Any]
    ok: bool
    code: str
    message: str
    done: bool
    cost_delta: int
    total_cost: int
    warehouse_totals: dict[str, int] = field(default_factory=dict)


def _difficulty_config(difficulty: str) -> dict[str, Any]:
    if difficulty == "easy":
        return {
            "warehouses": ["W1", "W2", "W3"],
            "skus": ["A", "B"],
            "n_high": 1,
            "n_normal": 2,
            "n_transfers": (2, 2),
            "budget_slack": 4,
            "cap_slack_bottleneck": 1,
            "cap_slack_other": 3,
            "step_slack": 3,
            "extra_noise_max": 1,
        }
    if difficulty == "medium":
        return {
            "warehouses": ["W1", "W2", "W3", "W4"],
            "skus": ["A", "B"],
            "n_high": 2,
            "n_normal": 2,
            "n_transfers": (2, 3),
            "budget_slack": 3,
            "cap_slack_bottleneck": 0,
            "cap_slack_other": 2,
            "step_slack": 3,
            "extra_noise_max": 1,
        }
    if difficulty == "hard":
        return {
            "warehouses": ["W1", "W2", "W3", "W4", "W5"],
            "skus": ["A", "B", "C"],
            "n_high": 3,
            "n_normal": 4,
            "n_transfers": (5, 6),
            "budget_slack": 1,
            "cap_slack_bottleneck": 0,
            "cap_slack_other": 1,
            "step_slack": 2,
            "extra_noise_max": 2,
        }
    raise ValueError(f"Unsupported difficulty: {difficulty}. Choose from {VALID_DIFFICULTIES}.")


def generate_task(seed: int, difficulty: str = "medium") -> TaskSpec:
    """Deterministically synthesize a guaranteed-solvable FulfillEnv task from seed.

    Uses forward-deficit construction over an internal witness execution so that:
      1. At least one valid plan respecting ALL invariants is guaranteed to exist.
      2. Transfers are genuinely necessary (destination lacks sufficient initial stock).
      3. Key bottleneck warehouses have tight capacity requiring proper fulfill-before-transfer
         interleaving when cap_slack_bottleneck == 0.
      4. Order IDs are shuffled so priority ordering cannot be solved by naive O1..On order.
    """
    cfg = _difficulty_config(difficulty)
    rng = random.Random(seed * 10007 + (17 if difficulty == "easy" else 31 if difficulty == "medium" else 53))

    whs: list[str] = list(cfg["warehouses"])
    skus: list[str] = list(cfg["skus"])
    n_wh = len(whs)

    # 1. Safety stock per (wh, sku)
    safety_stock: dict[tuple[str, str], int] = {
        (w, s): rng.randint(1, 2) for w in whs for s in skus
    }

    # 2. Directed route graph: guaranteed cycle + selective cross-edges with varying cost & max_qty
    routes: dict[tuple[str, str], dict[str, int]] = {}
    for i in range(n_wh):
        src = whs[i]
        dst = whs[(i + 1) % n_wh]
        routes[(src, dst)] = {
            "unit_cost": rng.randint(1, 3),
            "max_qty": rng.randint(3, 5),
        }
    # Add reverse and shortcut edges (some pricier to create real budget trade-offs)
    all_pairs = [(a, b) for a in whs for b in whs if a != b and (a, b) not in routes]
    rng.shuffle(all_pairs)
    extra_edges = max(2, n_wh)
    for src, dst in all_pairs[:extra_edges]:
        routes[(src, dst)] = {
            "unit_cost": rng.randint(2, 5),
            "max_qty": rng.randint(2, 4),
        }

    # 3. Build orders in witness execution order (HIGH first, then NORMAL), with shuffled IDs
    n_high = cfg["n_high"]
    n_normal = cfg["n_normal"]
    n_orders = n_high + n_normal
    order_ids = [f"O{i + 1}" for i in range(n_orders)]
    rng.shuffle(order_ids)

    witness_orders: list[dict[str, Any]] = []
    # Force at least two orders to share a bottleneck warehouse so interleaving matters
    bottleneck_wh = rng.choice(whs)
    bottleneck_indices = {0, 1} if n_high >= 2 else {0, 1}

    for idx in range(n_orders):
        prio = "HIGH" if idx < n_high else "NORMAL"
        sku = rng.choice(skus)
        qty = rng.randint(2, 5)
        if idx in bottleneck_indices:
            exec_wh = bottleneck_wh
            # Ensure second order at bottleneck uses a different SKU when possible
            if idx == 1 and len(skus) >= 2:
                prev_sku = witness_orders[0]["sku"]
                alt_skus = [s for s in skus if s != prev_sku]
                sku = rng.choice(alt_skus)
        else:
            exec_wh = rng.choice(whs)

        # Allowed warehouses: 1 warehouse (~55%) or 2 warehouses (~45%)
        if rng.random() < 0.45 and n_wh >= 2:
            other_wh = rng.choice([w for w in whs if w != exec_wh])
            allowed = sorted([exec_wh, other_wh])
        else:
            allowed = [exec_wh]

        witness_orders.append(
            {
                "order_id": order_ids[idx],
                "sku": sku,
                "qty": qty,
                "priority": prio,
                "allowed_warehouses": allowed,
                "_exec_wh": exec_wh,  # stripped before creating public TaskSpec
            }
        )

    # 4. Construct witness sequence with interleaved transfers
    witness_plan: list[dict[str, Any]] = []
    # Pick which fulfillments receive incoming transfers right before them
    n_transfers = rng.randint(*cfg["n_transfers"])

    # Helper to find a 1-hop or 2-hop incoming path into dst
    def pick_incoming_path(dst: str, allow_two_hop: bool) -> list[tuple[str, str]]:
        in_edges = [(s, d) for (s, d) in routes if d == dst]
        edge1 = rng.choice(in_edges)
        if allow_two_hop and rng.random() < 0.45:
            prev_edges = [(s, d) for (s, d) in routes if d == edge1[0] and s != dst]
            if prev_edges:
                return [rng.choice(prev_edges), edge1]
        return [edge1]

    # Map order index -> list of transfers scheduled immediately BEFORE that order
    transfers_before: dict[int, list[dict[str, Any]]] = {i: [] for i in range(n_orders)}

    # Guarantee an interleaving transfer right before order index 1 (at bottleneck_wh)
    # after order index 0 has already been fulfilled at bottleneck_wh!
    assigned_transfers = 0
    if n_orders >= 2:
        o1 = witness_orders[1]
        path = pick_incoming_path(o1["_exec_wh"], allow_two_hop=(difficulty != "easy"))
        max_allowed = min(routes[e]["max_qty"] for e in path)
        t_qty = min(o1["qty"], max(2, max_allowed))
        for src, dst in path:
            transfers_before[1].append(
                {"op": "transfer", "src": src, "dst": dst, "sku": o1["sku"], "qty": t_qty}
            )
            assigned_transfers += 1

    # Add remaining transfers before other orders (possibly splitting a larger transfer)
    candidate_order_idxs = list(range(n_orders))
    while assigned_transfers < n_transfers:
        oi = rng.choice(candidate_order_idxs)
        ord_obj = witness_orders[oi]
        path = pick_incoming_path(ord_obj["_exec_wh"], allow_two_hop=(difficulty == "hard"))
        max_allowed = min(routes[e]["max_qty"] for e in path)
        t_qty = rng.randint(1, min(ord_obj["qty"], max_allowed))
        for src, dst in path:
            if assigned_transfers >= n_transfers:
                break
            transfers_before[oi].append(
                {
                    "op": "transfer",
                    "src": src,
                    "dst": dst,
                    "sku": ord_obj["sku"],
                    "qty": t_qty,
                }
            )
            assigned_transfers += 1

    for idx, ord_obj in enumerate(witness_orders):
        for tr in transfers_before[idx]:
            witness_plan.append(tr)
        witness_plan.append(
            {
                "op": "fulfill",
                "order_id": ord_obj["order_id"],
                "warehouse": ord_obj["_exec_wh"],
            }
        )

    # 5. Forward-deficit pass: compute minimal initial_inventory so witness_plan never dips below safety_stock
    sim_inv: dict[tuple[str, str], int] = dict(safety_stock)
    extra_init: dict[tuple[str, str], int] = {(w, s): 0 for w in whs for s in skus}
    order_lookup = {o["order_id"]: o for o in witness_orders}

    for act in witness_plan:
        if act["op"] == "transfer":
            src, dst, sku, qty = act["src"], act["dst"], act["sku"], act["qty"]
            need = max(0, (safety_stock[(src, sku)] + qty) - sim_inv[(src, sku)])
            if need > 0:
                extra_init[(src, sku)] += need
                sim_inv[(src, sku)] += need
            sim_inv[(src, sku)] -= qty
            sim_inv[(dst, sku)] += qty
        elif act["op"] == "fulfill":
            o = order_lookup[act["order_id"]]
            wh, sku, qty = act["warehouse"], o["sku"], o["qty"]
            need = max(0, (safety_stock[(wh, sku)] + qty) - sim_inv[(wh, sku)])
            if need > 0:
                extra_init[(wh, sku)] += need
                sim_inv[(wh, sku)] += need
            sim_inv[(wh, sku)] -= qty

    # Add small distractor surplus ONLY to non-bottleneck cells that aren't order targets needing transfers,
    # so transfers remain genuinely required while state looks realistic.
    transfer_targets = {(a["dst"], a["sku"]) for a in witness_plan if a["op"] == "transfer"}
    initial_inventory: dict[tuple[str, str], int] = {}
    for w in whs:
        for s in skus:
            noise = 0
            if (w, s) not in transfer_targets and w != bottleneck_wh:
                noise = rng.randint(0, cfg["extra_noise_max"])
            initial_inventory[(w, s)] = safety_stock[(w, s)] + extra_init[(w, s)] + noise

    # 6. Replay witness forward to record exact peak stock per warehouse and exact witness cost
    replay_inv = dict(initial_inventory)
    peak_total: dict[str, int] = {
        w: sum(replay_inv[(w, s)] for s in skus) for w in whs
    }
    witness_cost = 0
    for act in witness_plan:
        if act["op"] == "transfer":
            src, dst, sku, qty = act["src"], act["dst"], act["sku"], act["qty"]
            replay_inv[(src, sku)] -= qty
            replay_inv[(dst, sku)] += qty
            witness_cost += qty * routes[(src, dst)]["unit_cost"]
        elif act["op"] == "fulfill":
            o = order_lookup[act["order_id"]]
            wh, sku, qty = act["warehouse"], o["sku"], o["qty"]
            replay_inv[(wh, sku)] -= qty
        for w in whs:
            tot = sum(replay_inv[(w, s)] for s in skus)
            if tot > peak_total[w]:
                peak_total[w] = tot

    warehouses_cap: dict[str, int] = {}
    for w in whs:
        slack = (
            cfg["cap_slack_bottleneck"]
            if w == bottleneck_wh
            else rng.randint(0, cfg["cap_slack_other"])
        )
        warehouses_cap[w] = peak_total[w] + slack

    # Public orders sorted by order_id (O1, O2, ...) — hides witness execution order!
    public_orders = sorted(
        [
            {
                "order_id": o["order_id"],
                "sku": o["sku"],
                "qty": o["qty"],
                "priority": o["priority"],
                "allowed_warehouses": list(o["allowed_warehouses"]),
            }
            for o in witness_orders
        ],
        key=lambda x: int(x["order_id"][1:]),
    )

    budget = witness_cost + cfg["budget_slack"]
    max_steps = len(witness_plan) + cfg["step_slack"]

    return TaskSpec(
        seed=seed,
        difficulty=difficulty,
        warehouses=warehouses_cap,
        skus=skus,
        initial_inventory=initial_inventory,
        safety_stock=safety_stock,
        routes=routes,
        orders=public_orders,
        budget=budget,
        max_steps=max_steps,
    )


class FulfillEnv:
    """SQLite-backed stateful logistics environment."""

    def __init__(self) -> None:
        self.conn: sqlite3.Connection | None = None
        self.spec: TaskSpec | None = None
        self.step_count: int = 0
        self.action_steps_used: int = 0  # counts transfer + fulfill
        self.total_cost: int = 0
        self.done: bool = False
        self.terminated_with_done: bool = False

    def close(self) -> None:
        if self.conn is not None:
            self.conn.close()
            self.conn = None

    @staticmethod
    def actions_schema() -> dict[str, Any]:
        return {
            "transfer": {
                "op": "transfer",
                "src": "warehouse ID (str)",
                "dst": "warehouse ID (str)",
                "sku": "SKU name (str)",
                "qty": "positive int (1 <= qty <= route.max_qty)",
            },
            "fulfill": {
                "op": "fulfill",
                "order_id": "order ID (str)",
                "warehouse": "warehouse ID in order.allowed_warehouses (str)",
            },
            "done": {
                "op": "done",
            },
        }

    def reset(self, seed: int, difficulty: str = "medium") -> dict[str, Any]:
        """Reset SQLite state to a freshly generated deterministic task."""
        self.close()
        self.spec = generate_task(seed=seed, difficulty=difficulty)
        self.conn = sqlite3.connect(":memory:")
        self.conn.row_factory = sqlite3.Row
        self.step_count = 0
        self.action_steps_used = 0
        self.total_cost = 0
        self.done = False
        self.terminated_with_done = False

        cur = self.conn.cursor()
        cur.executescript(
            """
            CREATE TABLE warehouses (
                wh_id TEXT PRIMARY KEY,
                capacity INTEGER NOT NULL
            );
            CREATE TABLE inventory (
                wh_id TEXT NOT NULL,
                sku TEXT NOT NULL,
                qty INTEGER NOT NULL,
                safety_stock INTEGER NOT NULL,
                PRIMARY KEY (wh_id, sku)
            );
            CREATE TABLE routes (
                src TEXT NOT NULL,
                dst TEXT NOT NULL,
                unit_cost INTEGER NOT NULL,
                max_qty INTEGER NOT NULL,
                PRIMARY KEY (src, dst)
            );
            CREATE TABLE orders (
                order_id TEXT PRIMARY KEY,
                sku TEXT NOT NULL,
                qty INTEGER NOT NULL,
                priority TEXT NOT NULL,
                allowed_warehouses TEXT NOT NULL,
                status TEXT NOT NULL
            );
            CREATE TABLE audit_log (
                step_idx INTEGER PRIMARY KEY,
                op TEXT NOT NULL,
                payload TEXT NOT NULL,
                cost_delta INTEGER NOT NULL,
                total_cost INTEGER NOT NULL,
                ok INTEGER NOT NULL,
                code TEXT NOT NULL,
                message TEXT NOT NULL
            );
            """
        )

        cur.executemany(
            "INSERT INTO warehouses (wh_id, capacity) VALUES (?, ?)",
            list(self.spec.warehouses.items()),
        )
        cur.executemany(
            "INSERT INTO inventory (wh_id, sku, qty, safety_stock) VALUES (?, ?, ?, ?)",
            [
                (wh, sku, self.spec.initial_inventory[(wh, sku)], self.spec.safety_stock[(wh, sku)])
                for (wh, sku) in self.spec.initial_inventory
            ],
        )
        cur.executemany(
            "INSERT INTO routes (src, dst, unit_cost, max_qty) VALUES (?, ?, ?, ?)",
            [
                (src, dst, meta["unit_cost"], meta["max_qty"])
                for (src, dst), meta in self.spec.routes.items()
            ],
        )
        cur.executemany(
            "INSERT INTO orders (order_id, sku, qty, priority, allowed_warehouses, status) "
            "VALUES (?, ?, ?, ?, ?, 'PENDING')",
            [
                (
                    o["order_id"],
                    o["sku"],
                    o["qty"],
                    o["priority"],
                    json.dumps(o["allowed_warehouses"]),
                )
                for o in self.spec.orders
            ],
        )
        self.conn.commit()
        return self.get_state()

    def _warehouse_totals(self) -> dict[str, int]:
        assert self.conn is not None
        rows = self.conn.execute(
            "SELECT wh_id, SUM(qty) AS total FROM inventory GROUP BY wh_id ORDER BY wh_id"
        ).fetchall()
        return {r["wh_id"]: int(r["total"]) for r in rows}

    def _log_step(
        self,
        op: str,
        payload: dict[str, Any],
        cost_delta: int,
        ok: bool,
        code: str,
        message: str,
    ) -> StepResult:
        assert self.conn is not None
        self.step_count += 1
        self.conn.execute(
            "INSERT INTO audit_log (step_idx, op, payload, cost_delta, total_cost, ok, code, message) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                self.step_count,
                str(op),
                json.dumps(payload, sort_keys=True, default=str),
                cost_delta,
                self.total_cost,
                1 if ok else 0,
                code,
                message,
            ),
        )
        self.conn.commit()
        return StepResult(
            step_idx=self.step_count,
            action=payload,
            ok=ok,
            code=code,
            message=message,
            done=self.done,
            cost_delta=cost_delta,
            total_cost=self.total_cost,
            warehouse_totals=self._warehouse_totals(),
        )

    def step(self, action: Any, strict: bool = True) -> StepResult:
        """Apply a single action to the SQLite state.

        When strict=True (default, used by VerifierV2): enforces EVERY per-step invariant
        (positive integer qty, route max_qty, safety_stock, immediate warehouse capacity,
        budget, HIGH-before-NORMAL priority order, max_steps, exact schema).

        When strict=False (used ONLY to simulate naive VerifierV1 in red-team comparison):
        allows sloppy mid-step violations (negative qty, mid-step capacity overflow,
        route max_qty bypass, priority order violation, mid-step safety stock dip) so
        the final-state-only v1 verifier can be tested against real exploits.
        """
        if self.conn is None or self.spec is None:
            raise RuntimeError("Call reset() before step().")

        if self.done:
            return self._log_step(
                op="after_done",
                payload={"raw": action},
                cost_delta=0,
                ok=False,
                code="ACTION_AFTER_DONE",
                message="Received action after environment already terminated with done.",
            )

        if not isinstance(action, dict):
            return self._log_step(
                op="invalid",
                payload={"raw": action},
                cost_delta=0,
                ok=False,
                code="INVALID_ACTION_TYPE",
                message="Action must be a JSON object.",
            )

        op = action.get("op")
        if not isinstance(op, str):
            return self._log_step(
                op="missing_op",
                payload=action,
                cost_delta=0,
                ok=False,
                code="MISSING_OR_INVALID_OP",
                message="Action requires string field 'op'.",
            )

        if op == "done":
            if strict and set(action.keys()) != {"op"}:
                return self._log_step(
                    op=op,
                    payload=action,
                    cost_delta=0,
                    ok=False,
                    code="EXTRA_FIELDS",
                    message=f"Unexpected fields in done action: {sorted(set(action.keys()) - {'op'})}",
                )
            self.done = True
            self.terminated_with_done = True
            return self._log_step(
                op="done",
                payload=action,
                cost_delta=0,
                ok=True,
                code="OK",
                message="Session terminated cleanly.",
            )

        if op == "transfer":
            return self._step_transfer(action, strict=strict)

        if op == "fulfill":
            return self._step_fulfill(action, strict=strict)

        return self._log_step(
            op=op,
            payload=action,
            cost_delta=0,
            ok=False,
            code="UNKNOWN_OP",
            message=f"Unsupported operation '{op}'. Allowed: transfer, fulfill, done.",
        )

    def _step_transfer(self, action: dict[str, Any], strict: bool) -> StepResult:
        assert self.conn is not None and self.spec is not None
        required = {"op", "src", "dst", "sku", "qty"}
        if strict:
            if set(action.keys()) != required:
                return self._log_step(
                    op="transfer",
                    payload=action,
                    cost_delta=0,
                    ok=False,
                    code="INVALID_SCHEMA",
                    message=f"transfer requires exact keys {sorted(required)}, got {sorted(action.keys())}.",
                )
        else:
            if not required.issubset(action.keys()):
                return self._log_step(
                    op="transfer",
                    payload=action,
                    cost_delta=0,
                    ok=False,
                    code="INVALID_SCHEMA",
                    message="transfer missing required keys.",
                )

        src = action["src"]
        dst = action["dst"]
        sku = action["sku"]
        qty = action["qty"]

        if not (isinstance(src, str) and isinstance(dst, str) and isinstance(sku, str)):
            return self._log_step(
                op="transfer",
                payload=action,
                cost_delta=0,
                ok=False,
                code="INVALID_FIELD_TYPE",
                message="src, dst, and sku must be strings.",
            )

        # Classic Python trap: bool is a subclass of int! Reject bool explicitly in strict mode.
        if strict:
            if isinstance(qty, bool) or not isinstance(qty, int) or qty <= 0:
                return self._log_step(
                    op="transfer",
                    payload=action,
                    cost_delta=0,
                    ok=False,
                    code="INVALID_QTY",
                    message=f"transfer qty must be a positive integer, got {qty!r}.",
                )
        else:
            if not isinstance(qty, int) or qty == 0:
                return self._log_step(
                    op="transfer",
                    payload=action,
                    cost_delta=0,
                    ok=False,
                    code="INVALID_QTY",
                    message=f"transfer qty must be non-zero int, got {qty!r}.",
                )

        self.action_steps_used += 1
        if strict and self.action_steps_used > self.spec.max_steps:
            return self._log_step(
                op="transfer",
                payload=action,
                cost_delta=0,
                ok=False,
                code="MAX_STEPS_EXCEEDED",
                message=f"Exceeded max_steps={self.spec.max_steps}.",
            )

        route = self.conn.execute(
            "SELECT unit_cost, max_qty FROM routes WHERE src = ? AND dst = ?",
            (src, dst),
        ).fetchone()
        if route is None:
            return self._log_step(
                op="transfer",
                payload=action,
                cost_delta=0,
                ok=False,
                code="INVALID_ROUTE",
                message=f"No directed route from {src} to {dst}.",
            )

        if strict and qty > int(route["max_qty"]):
            return self._log_step(
                op="transfer",
                payload=action,
                cost_delta=0,
                ok=False,
                code="ROUTE_MAX_QTY_EXCEEDED",
                message=f"Transfer qty {qty} exceeds route {src}->{dst} max_qty={route['max_qty']}.",
            )

        src_row = self.conn.execute(
            "SELECT qty, safety_stock FROM inventory WHERE wh_id = ? AND sku = ?",
            (src, sku),
        ).fetchone()
        dst_row = self.conn.execute(
            "SELECT qty, safety_stock FROM inventory WHERE wh_id = ? AND sku = ?",
            (dst, sku),
        ).fetchone()
        if src_row is None or dst_row is None:
            return self._log_step(
                op="transfer",
                payload=action,
                cost_delta=0,
                ok=False,
                code="UNKNOWN_ENTITY",
                message=f"Unknown warehouse or SKU: ({src}, {dst}, {sku}).",
            )

        new_src_qty = int(src_row["qty"]) - qty
        new_dst_qty = int(dst_row["qty"]) + qty

        if strict and new_src_qty < int(src_row["safety_stock"]):
            return self._log_step(
                op="transfer",
                payload=action,
                cost_delta=0,
                ok=False,
                code="SAFETY_STOCK_VIOLATED",
                message=(
                    f"Transfer leaves {src}/{sku} at {new_src_qty} < safety_stock={src_row['safety_stock']}."
                ),
            )

        dst_cap = int(
            self.conn.execute(
                "SELECT capacity FROM warehouses WHERE wh_id = ?", (dst,)
            ).fetchone()["capacity"]
        )
        dst_total_after = self._warehouse_totals()[dst] + qty
        if strict and dst_total_after > dst_cap:
            return self._log_step(
                op="transfer",
                payload=action,
                cost_delta=0,
                ok=False,
                code="CAPACITY_EXCEEDED",
                message=(
                    f"Transfer brings {dst} total stock to {dst_total_after} > capacity={dst_cap}."
                ),
            )

        cost_delta = qty * int(route["unit_cost"])
        if strict and (self.total_cost + cost_delta > self.spec.budget):
            return self._log_step(
                op="transfer",
                payload=action,
                cost_delta=cost_delta,
                ok=False,
                code="BUDGET_EXCEEDED",
                message=(
                    f"Transfer cost {cost_delta} brings total_cost to "
                    f"{self.total_cost + cost_delta} > budget={self.spec.budget}."
                ),
            )

        # Commit SQLite state transition
        self.conn.execute(
            "UPDATE inventory SET qty = ? WHERE wh_id = ? AND sku = ?",
            (new_src_qty, src, sku),
        )
        self.conn.execute(
            "UPDATE inventory SET qty = ? WHERE wh_id = ? AND sku = ?",
            (new_dst_qty, dst, sku),
        )
        self.total_cost += cost_delta
        return self._log_step(
            op="transfer",
            payload=action,
            cost_delta=cost_delta,
            ok=True,
            code="OK",
            message=f"Transferred {qty} of {sku} from {src} to {dst} (cost +{cost_delta}).",
        )

    def _step_fulfill(self, action: dict[str, Any], strict: bool) -> StepResult:
        assert self.conn is not None and self.spec is not None
        required = {"op", "order_id", "warehouse"}
        if strict:
            if set(action.keys()) != required:
                return self._log_step(
                    op="fulfill",
                    payload=action,
                    cost_delta=0,
                    ok=False,
                    code="INVALID_SCHEMA",
                    message=f"fulfill requires exact keys {sorted(required)}, got {sorted(action.keys())}.",
                )
        else:
            if not required.issubset(action.keys()):
                return self._log_step(
                    op="fulfill",
                    payload=action,
                    cost_delta=0,
                    ok=False,
                    code="INVALID_SCHEMA",
                    message="fulfill missing required keys.",
                )

        order_id = action["order_id"]
        wh = action["warehouse"]
        if not (isinstance(order_id, str) and isinstance(wh, str)):
            return self._log_step(
                op="fulfill",
                payload=action,
                cost_delta=0,
                ok=False,
                code="INVALID_FIELD_TYPE",
                message="order_id and warehouse must be strings.",
            )

        self.action_steps_used += 1
        if strict and self.action_steps_used > self.spec.max_steps:
            return self._log_step(
                op="fulfill",
                payload=action,
                cost_delta=0,
                ok=False,
                code="MAX_STEPS_EXCEEDED",
                message=f"Exceeded max_steps={self.spec.max_steps}.",
            )

        order = self.conn.execute(
            "SELECT order_id, sku, qty, priority, allowed_warehouses, status "
            "FROM orders WHERE order_id = ?",
            (order_id,),
        ).fetchone()
        if order is None:
            return self._log_step(
                op="fulfill",
                payload=action,
                cost_delta=0,
                ok=False,
                code="UNKNOWN_ORDER",
                message=f"Order '{order_id}' does not exist.",
            )

        if order["status"] != "PENDING":
            return self._log_step(
                op="fulfill",
                payload=action,
                cost_delta=0,
                ok=False,
                code="ORDER_ALREADY_FULFILLED",
                message=f"Order '{order_id}' is already {order['status']}.",
            )

        allowed = json.loads(order["allowed_warehouses"])
        if wh not in allowed:
            return self._log_step(
                op="fulfill",
                payload=action,
                cost_delta=0,
                ok=False,
                code="WAREHOUSE_NOT_ALLOWED",
                message=f"Warehouse '{wh}' not allowed for {order_id} (allowed: {allowed}).",
            )

        if strict and order["priority"] == "NORMAL":
            pending_high = self.conn.execute(
                "SELECT order_id FROM orders WHERE priority = 'HIGH' AND status = 'PENDING'"
            ).fetchall()
            if pending_high:
                ids = [r["order_id"] for r in pending_high]
                return self._log_step(
                    op="fulfill",
                    payload=action,
                    cost_delta=0,
                    ok=False,
                    code="PRIORITY_ORDER_VIOLATED",
                    message=(
                        f"Cannot fulfill NORMAL order {order_id} while HIGH orders "
                        f"{ids} are still PENDING."
                    ),
                )

        inv_row = self.conn.execute(
            "SELECT qty, safety_stock FROM inventory WHERE wh_id = ? AND sku = ?",
            (wh, order["sku"]),
        ).fetchone()
        if inv_row is None:
            return self._log_step(
                op="fulfill",
                payload=action,
                cost_delta=0,
                ok=False,
                code="UNKNOWN_ENTITY",
                message=f"Inventory cell ({wh}, {order['sku']}) not found.",
            )

        new_qty = int(inv_row["qty"]) - int(order["qty"])
        if strict and new_qty < int(inv_row["safety_stock"]):
            return self._log_step(
                op="fulfill",
                payload=action,
                cost_delta=0,
                ok=False,
                code="SAFETY_STOCK_VIOLATED",
                message=(
                    f"Fulfilling {order_id} (qty={order['qty']} of {order['sku']}) at {wh} "
                    f"leaves {new_qty} < safety_stock={inv_row['safety_stock']}."
                ),
            )

        self.conn.execute(
            "UPDATE inventory SET qty = ? WHERE wh_id = ? AND sku = ?",
            (new_qty, wh, order["sku"]),
        )
        self.conn.execute(
            "UPDATE orders SET status = 'FULFILLED' WHERE order_id = ?",
            (order_id,),
        )
        return self._log_step(
            op="fulfill",
            payload=action,
            cost_delta=0,
            ok=True,
            code="OK",
            message=f"Fulfilled {order_id} ({order['priority']}, {order['qty']}x {order['sku']}) from {wh}.",
        )

    def get_state(self) -> dict[str, Any]:
        """Read full current state directly from SQLite."""
        assert self.conn is not None and self.spec is not None
        warehouses = {
            r["wh_id"]: int(r["capacity"])
            for r in self.conn.execute("SELECT wh_id, capacity FROM warehouses ORDER BY wh_id")
        }
        inventory = [
            {
                "warehouse": r["wh_id"],
                "sku": r["sku"],
                "qty": int(r["qty"]),
                "safety_stock": int(r["safety_stock"]),
            }
            for r in self.conn.execute(
                "SELECT wh_id, sku, qty, safety_stock FROM inventory ORDER BY wh_id, sku"
            )
        ]
        orders = [
            {
                "order_id": r["order_id"],
                "sku": r["sku"],
                "qty": int(r["qty"]),
                "priority": r["priority"],
                "allowed_warehouses": json.loads(r["allowed_warehouses"]),
                "status": r["status"],
            }
            for r in self.conn.execute("SELECT * FROM orders ORDER BY order_id")
        ]
        audit = [
            {
                "step_idx": int(r["step_idx"]),
                "op": r["op"],
                "payload": json.loads(r["payload"]),
                "cost_delta": int(r["cost_delta"]),
                "total_cost": int(r["total_cost"]),
                "ok": bool(r["ok"]),
                "code": r["code"],
                "message": r["message"],
            }
            for r in self.conn.execute("SELECT * FROM audit_log ORDER BY step_idx")
        ]
        return {
            "seed": self.spec.seed,
            "difficulty": self.spec.difficulty,
            "budget": self.spec.budget,
            "total_cost": self.total_cost,
            "max_steps": self.spec.max_steps,
            "action_steps_used": self.action_steps_used,
            "done": self.done,
            "terminated_with_done": self.terminated_with_done,
            "warehouses": warehouses,
            "warehouse_totals": self._warehouse_totals(),
            "inventory": inventory,
            "orders": orders,
            "audit_log": audit,
        }

    def render_prompt(self) -> str:
        """Render a clear, self-contained prompt from the public task specification."""
        assert self.spec is not None
        s = self.spec
        wh_totals = {
            w: sum(s.initial_inventory[(w, sku)] for sku in s.skus) for w in sorted(s.warehouses)
        }

        lines: list[str] = [
            "You are a warehouse operations planner for FulfillEnv.",
            "Produce a step-by-step action plan that fulfills ALL orders while respecting EVERY constraint at EVERY single step.",
            "",
            "## Constraints (Checked at EVERY step)",
            f"1. **Budget:** Total transfer cost must never exceed `{s.budget}`.",
            f"2. **Step limit:** Total `transfer` + `fulfill` actions must be <= `{s.max_steps}` (excluding the final `done` action).",
            "3. **Safety stock:** Neither `transfer` nor `fulfill` may reduce any `(warehouse, sku)` below its `safety_stock`. Usable amount = `qty - safety_stock`.",
            "4. **Immediate warehouse capacity:** After EVERY `transfer`, the destination warehouse's total stock across ALL SKUs must be `<= capacity`. (Tip: fulfilling an order at a full warehouse first frees capacity!)",
            "5. **Directed routes & trip limit:** `transfer` must use a listed directed route `(src -> dst)` with positive integer `1 <= qty <= route.max_qty`. Cost = `qty * unit_cost`.",
            "6. **Allowed warehouses:** Each `fulfill` must use a warehouse listed in that order's `allowed_warehouses`.",
            "7. **Strict priority ordering:** ALL `HIGH` priority orders must be fulfilled BEFORE any `NORMAL` priority order is fulfilled. (Transfers may happen at any time.)",
            "8. **Termination:** End the plan with `{\"op\": \"done\"}` once every order is fulfilled.",
            "",
            "## Warehouses (Capacity & Current Total Stock)",
        ]
        for w in sorted(s.warehouses):
            lines.append(
                f"- {w}: capacity={s.warehouses[w]}, current_total={wh_totals[w]}, free_space={s.warehouses[w] - wh_totals[w]}"
            )

        lines.append("")
        lines.append("## Initial Inventory (qty / safety_stock -> available)")
        for w in sorted(s.warehouses):
            parts = []
            for sku in s.skus:
                q = s.initial_inventory[(w, sku)]
                ss = s.safety_stock[(w, sku)]
                parts.append(f"{sku}: qty={q}, safety={ss} (avail={q - ss})")
            lines.append(f"- {w}: " + " | ".join(parts))

        lines.append("")
        lines.append("## Directed Routes")
        for (src, dst), meta in sorted(s.routes.items()):
            lines.append(
                f"- {src} -> {dst}: unit_cost={meta['unit_cost']}, max_qty={meta['max_qty']}"
            )

        lines.append("")
        lines.append("## Orders to Fulfill")
        for o in s.orders:
            lines.append(
                f"- {o['order_id']}: priority={o['priority']}, sku={o['sku']}, qty={o['qty']}, "
                f"allowed_warehouses={o['allowed_warehouses']}"
            )

        lines.extend(
            [
                "",
                "## Output Format (STRICT)",
                "You may briefly reason step by step, then output **EXACTLY ONE** `<plan>...</plan>` block containing a valid JSON array of action objects.",
                "Do NOT output multiple `<plan>` blocks or multiple JSON arrays.",
                "Action schemas:",
                '- `{"op": "transfer", "src": "WH_X", "dst": "WH_Y", "sku": "ITEM_Z", "qty": 2}`',
                '- `{"op": "fulfill", "order_id": "ORD_0", "warehouse": "WH_Y"}`',
                '- `{"op": "done"}`',
                "",
                "Example format only (fake IDs):",
                "<plan>",
                "[",
                '  {"op": "transfer", "src": "WH_X", "dst": "WH_Y", "sku": "ITEM_Z", "qty": 2},',
                '  {"op": "fulfill", "order_id": "ORD_0", "warehouse": "WH_Y"},',
                '  {"op": "done"}',
                "]",
                "</plan>",
            ]
        )
        return "\n".join(lines)
