"""Independent Reference Solver for FulfillEnv.

Solves a FulfillEnv TaskSpec strictly from its public specification (without access
to any generation witness) using Pareto-pruned best-first search over goal-directed
actions, verifying that generated seeds are genuinely solvable.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Any

from src.env import FulfillEnv, TaskSpec


@dataclass
class SolverResult:
    solvable: bool
    plan: list[dict[str, Any]]
    total_cost: int | None
    action_steps: int | None
    expansions: int
    reason: str


def _all_pairs_shortest_paths(
    warehouses: list[str], routes: dict[tuple[str, str], dict[str, int]]
) -> tuple[dict[tuple[str, str], int], dict[tuple[str, str], list[str]]]:
    """Compute minimum unit-cost paths between all warehouse pairs."""
    INF = 10**9
    dist: dict[tuple[str, str], int] = {}
    next_hops: dict[tuple[str, str], list[str]] = {}

    for src in warehouses:
        # Dijkstra from src
        d: dict[str, int] = {w: INF for w in warehouses}
        d[src] = 0
        pq: list[tuple[int, str]] = [(0, src)]
        while pq:
            cur_d, u = heapq.heappop(pq)
            if cur_d > d[u]:
                continue
            for (ru, rv), meta in routes.items():
                if ru != u:
                    continue
                nd = cur_d + meta["unit_cost"]
                if nd < d[rv]:
                    d[rv] = nd
                    heapq.heappush(pq, (nd, rv))
        for dst in warehouses:
            dist[(src, dst)] = d[dst]

    # Collect valid first hops on shortest or near-shortest paths (after all dist populated)
    for src in warehouses:
        for dst in warehouses:
            if src == dst or dist[(src, dst)] >= INF:
                next_hops[(src, dst)] = []
                continue
            hops: list[tuple[int, str]] = []
            for (ru, rv), meta in routes.items():
                if ru == src and dist[(rv, dst)] < INF:
                    path_cost = meta["unit_cost"] + dist[(rv, dst)]
                    # Keep optimal and near-optimal hops (handles tight capacity on optimal intermediate)
                    if path_cost <= dist[(src, dst)] + 2:
                        hops.append((path_cost, rv))
            hops.sort()
            next_hops[(src, dst)] = [rv for _, rv in hops[:3]]

    return dist, next_hops


def solve_task(spec: TaskSpec, max_expansions: int = 30000) -> SolverResult:
    """Find a valid plan solving spec using best-first search with Pareto dominance."""
    whs = sorted(spec.warehouses.keys())
    skus = list(spec.skus)
    wh_idx = {w: i for i, w in enumerate(whs)}
    sku_idx = {s: i for i, s in enumerate(skus)}
    n_wh = len(whs)
    n_sku = len(skus)

    def cell_i(wi: int, si: int) -> int:
        return wi * n_sku + si

    safety_flat = tuple(spec.safety_stock[(w, s)] for w in whs for s in skus)
    init_avail = tuple(
        spec.initial_inventory[(w, s)] - spec.safety_stock[(w, s)]
        for w in whs
        for s in skus
    )
    wh_cap = tuple(spec.warehouses[w] for w in whs)
    wh_safety_sum = tuple(
        sum(spec.safety_stock[(w, s)] for s in skus) for w in whs
    )

    orders = spec.orders
    n_orders = len(orders)
    order_info = [
        (
            o["order_id"],
            sku_idx[o["sku"]],
            o["qty"],
            o["priority"] == "HIGH",
            tuple(wh_idx[w] for w in o["allowed_warehouses"]),
        )
        for o in orders
    ]
    high_mask_all = sum(1 << i for i, info in enumerate(order_info) if info[3])
    full_pending = (1 << n_orders) - 1

    dist, next_hops = _all_pairs_shortest_paths(whs, spec.routes)

    # Precompute integer-indexed route map and hop lookup
    routes_idx: dict[tuple[int, int], tuple[int, int]] = {
        (wh_idx[s], wh_idx[d]): (meta["unit_cost"], meta["max_qty"])
        for (s, d), meta in spec.routes.items()
    }
    next_hops_idx: dict[tuple[int, int], list[int]] = {
        (wh_idx[s], wh_idx[d]): [wh_idx[h] for h in hs]
        for (s, d), hs in next_hops.items()
    }
    dist_idx: dict[tuple[int, int], int] = {
        (wh_idx[s], wh_idx[d]): c for (s, d), c in dist.items()
    }

    def heuristic(avail: tuple[int, ...], pending: int) -> tuple[int, int]:
        """Fast lower-bound-like estimate of (remaining_cost, remaining_steps)."""
        rem_orders = pending.bit_count()
        est_cost = 0
        est_transfers = 0
        # Aggregate deficit per (allowed_set, sku) approximately per order
        for oi in range(n_orders):
            if not (pending & (1 << oi)):
                continue
            _, si, qty, _, allowed = order_info[oi]
            best_add = 10**9
            for wi in allowed:
                have = avail[cell_i(wi, si)]
                if have >= qty:
                    best_add = 0
                    break
                shortfall = qty - have
                # Find cheapest warehouse currently holding stock of si
                min_unit = 10**9
                for src_i in range(n_wh):
                    if src_i != wi and avail[cell_i(src_i, si)] > 0:
                        d_c = dist_idx[(src_i, wi)]
                        if d_c < min_unit:
                            min_unit = d_c
                if min_unit < 10**9:
                    best_add = min(best_add, shortfall * min_unit)
            if best_add == 10**9:
                return (10**6, 10**6)
            if best_add > 0:
                est_cost += best_add
                est_transfers += 1
        return (est_cost, rem_orders + est_transfers)

    # Priority queue elements: (f_score, pending_count, cost, steps, tie_id, avail, pending, path)
    # Using parent pointers keeps memory tiny.
    h_cost0, h_steps0 = heuristic(init_avail, full_pending)
    nodes: list[tuple[int, dict[str, Any] | None]] = [(-1, None)]  # (parent_idx, action)
    pq: list[tuple[int, int, int, int, int, tuple[int, ...], int, int]] = [
        (h_cost0 * 3 + h_steps0 * 5, n_orders, 0, 0, 0, init_avail, full_pending, 0)
    ]

    # Pareto frontier per (avail, pending): list of (cost, steps)
    frontier: dict[tuple[tuple[int, ...], int], list[tuple[int, int]]] = {
        (init_avail, full_pending): [(0, 0)]
    }

    def is_dominated(key: tuple[tuple[int, ...], int], cost: int, steps: int) -> bool:
        pts = frontier.get(key)
        if not pts:
            return False
        for pc, ps in pts:
            if pc <= cost and ps <= steps:
                return True
        return False

    def record_state(key: tuple[tuple[int, ...], int], cost: int, steps: int) -> None:
        pts = frontier.get(key)
        if not pts:
            frontier[key] = [(cost, steps)]
            return
        frontier[key] = [(pc, ps) for (pc, ps) in pts if not (cost <= pc and steps <= ps)]
        frontier[key].append((cost, steps))

    expansions = 0
    tie = 0

    while pq and expansions < max_expansions:
        _, _, cost, steps, _, avail, pending, node_id = heapq.heappop(pq)
        if pending == 0:
            # Reconstruct plan
            plan: list[dict[str, Any]] = []
            cur = node_id
            while cur > 0:
                parent, act = nodes[cur]
                assert act is not None
                plan.append(act)
                cur = parent
            plan.reverse()
            plan.append({"op": "done"})
            return SolverResult(
                solvable=True,
                plan=plan,
                total_cost=cost,
                action_steps=steps,
                expansions=expansions,
                reason="OK",
            )

        if steps >= spec.max_steps:
            continue

        expansions += 1
        rem_steps = spec.max_steps - steps
        rem_orders = pending.bit_count()
        if rem_orders > rem_steps:
            continue

        # Compute free capacity at every warehouse
        free_cap = [
            wh_cap[wi] - (wh_safety_sum[wi] + sum(avail[wi * n_sku : (wi + 1) * n_sku]))
            for wi in range(n_wh)
        ]

        high_pending = pending & high_mask_all
        eligible_mask = high_pending if high_pending else pending

        # 1. Try fulfilling eligible orders
        can_fulfill_any = False
        for oi in range(n_orders):
            if not (eligible_mask & (1 << oi)):
                continue
            oid, si, qty, _, allowed = order_info[oi]
            for wi in allowed:
                ci = cell_i(wi, si)
                if avail[ci] >= qty:
                    can_fulfill_any = True
                    new_avail = list(avail)
                    new_avail[ci] -= qty
                    new_avail_t = tuple(new_avail)
                    new_pending = pending ^ (1 << oi)
                    new_steps = steps + 1
                    key = (new_avail_t, new_pending)
                    if not is_dominated(key, cost, new_steps):
                        record_state(key, cost, new_steps)
                        hc, hs = heuristic(new_avail_t, new_pending)
                        if cost + hc <= spec.budget and new_steps + new_pending.bit_count() <= spec.max_steps:
                            tie += 1
                            nodes.append(
                                (node_id, {"op": "fulfill", "order_id": oid, "warehouse": whs[wi]})
                            )
                            heapq.heappush(
                                pq,
                                (
                                    (cost + hc) * 3 + (new_steps + hs) * 5 + new_pending.bit_count() * 8,
                                    new_pending.bit_count(),
                                    cost,
                                    new_steps,
                                    tie,
                                    new_avail_t,
                                    new_pending,
                                    len(nodes) - 1,
                                ),
                            )

        # 2. Generate goal-directed transfers toward current priority phase (eligible orders first)
        if rem_steps > rem_orders:
            # Aggregate needed qty per (target_wh, sku) across eligible orders in current phase
            target_needs: dict[tuple[int, int], set[int]] = {}
            for oi in range(n_orders):
                if not (eligible_mask & (1 << oi)):
                    continue
                _, si, qty, _, allowed = order_info[oi]
                for wi in allowed:
                    deficit = qty - avail[cell_i(wi, si)]
                    if deficit > 0:
                        target_needs.setdefault((wi, si), set()).add(deficit)

            # Also sum combined deficit for same (wi, si) when multiple eligible orders share it
            combined_need: dict[tuple[int, int], int] = {}
            for oi in range(n_orders):
                if not (eligible_mask & (1 << oi)):
                    continue
                _, si, qty, _, allowed = order_info[oi]
                if len(allowed) == 1:
                    wi = allowed[0]
                    combined_need[(wi, si)] = combined_need.get((wi, si), 0) + qty
            for (wi, si), tot_q in combined_need.items():
                comb_def = tot_q - avail[cell_i(wi, si)]
                if comb_def > 0:
                    target_needs.setdefault((wi, si), set()).add(comb_def)

            candidate_transfers: set[tuple[int, int, int, int]] = set()
            for (dst_wi, si), deficits in target_needs.items():
                for src_wi in range(n_wh):
                    if src_wi == dst_wi:
                        continue
                    src_have = avail[cell_i(src_wi, si)]
                    if src_have <= 0:
                        continue
                    for hop_wi in next_hops_idx.get((src_wi, dst_wi), []):
                        ucost, max_q = routes_idx[(src_wi, hop_wi)]
                        max_possible = min(src_have, max_q, free_cap[hop_wi])
                        if max_possible <= 0:
                            continue
                        for d_val in deficits:
                            q = min(d_val, max_possible)
                            if q > 0 and cost + q * ucost <= spec.budget:
                                candidate_transfers.add((src_wi, hop_wi, si, q))

            # Rare capacity-relief transfer if a needed target warehouse is completely full
            if not can_fulfill_any:
                full_targets = {wi for (wi, _) in target_needs if free_cap[wi] == 0}
                for tw in full_targets:
                    for (ru, rv), (ucost, max_q) in routes_idx.items():
                        if ru != tw or free_cap[rv] <= 0:
                            continue
                        for si in range(n_sku):
                            have = avail[cell_i(tw, si)]
                            if have <= 0:
                                continue
                            q = min(have, max_q, free_cap[rv])
                            if q > 0 and cost + q * ucost <= spec.budget:
                                candidate_transfers.add((tw, rv, si, q))

            # If an eligible order can be fulfilled immediately and needs no transfer, prioritize fulfilling
            # by still allowing transfers only when fewer than all eligible orders are ready
            for src_wi, dst_wi, si, q in candidate_transfers:
                ucost, _ = routes_idx[(src_wi, dst_wi)]
                new_cost = cost + q * ucost
                new_steps = steps + 1
                new_avail = list(avail)
                new_avail[cell_i(src_wi, si)] -= q
                new_avail[cell_i(dst_wi, si)] += q
                new_avail_t = tuple(new_avail)
                key = (new_avail_t, pending)
                if not is_dominated(key, new_cost, new_steps):
                    record_state(key, new_cost, new_steps)
                    hc, hs = heuristic(new_avail_t, pending)
                    if new_cost + hc <= spec.budget and new_steps + rem_orders <= spec.max_steps:
                        tie += 1
                        nodes.append(
                            (
                                node_id,
                                {
                                    "op": "transfer",
                                    "src": whs[src_wi],
                                    "dst": whs[dst_wi],
                                    "sku": skus[si],
                                    "qty": q,
                                },
                            )
                        )
                        heapq.heappush(
                            pq,
                            (
                                (new_cost + hc) * 3 + (new_steps + hs) * 5 + rem_orders * 8,
                                rem_orders,
                                new_cost,
                                new_steps,
                                tie,
                                new_avail_t,
                                pending,
                                len(nodes) - 1,
                            ),
                        )

    return SolverResult(
        solvable=False,
        plan=[],
        total_cost=None,
        action_steps=None,
        expansions=expansions,
        reason=f"Search exhausted after {expansions} expansions.",
    )


def verify_reference_solution(seed: int, difficulty: str = "medium") -> tuple[SolverResult, bool, str]:
    """Solve seed from scratch and execute the resulting plan in strict FulfillEnv."""
    env = FulfillEnv()
    env.reset(seed=seed, difficulty=difficulty)
    assert env.spec is not None
    sol = solve_task(env.spec)
    if not sol.solvable:
        env.close()
        return sol, False, sol.reason

    for act in sol.plan:
        res = env.step(act, strict=True)
        if not res.ok:
            env.close()
            return sol, False, f"Step {res.step_idx} failed: {res.code} ({res.message})"

    st = env.get_state()
    pending = [o["order_id"] for o in st["orders"] if o["status"] != "FULFILLED"]
    env.close()
    if pending:
        return sol, False, f"Pending orders left: {pending}"
    return sol, True, "OK"
