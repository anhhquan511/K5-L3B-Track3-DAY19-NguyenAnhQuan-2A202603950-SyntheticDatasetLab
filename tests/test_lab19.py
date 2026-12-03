"""Automated test suite for LAB 19 (FulfillEnv, ReferenceSolver, VerifierV1/V2, RedTeam, Offline Pipeline)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.env import FulfillEnv, generate_task
from src.redteam import run_redteam_suite
from src.solver import solve_task, verify_reference_solution
from src.verifier import verify_v1, verify_v2
from src.verify_dataset import process_rollouts


def test_reset_determinism() -> None:
    env1 = FulfillEnv()
    s1 = env1.reset(seed=7, difficulty="medium")
    p1 = env1.render_prompt()
    env1.close()

    env2 = FulfillEnv()
    s2 = env2.reset(seed=7, difficulty="medium")
    p2 = env2.render_prompt()
    env2.close()

    assert s1 == s2
    assert p1 == p2

    env3 = FulfillEnv()
    s3 = env3.reset(seed=8, difficulty="medium")
    env3.close()
    assert s1["orders"] != s3["orders"] or s1["inventory"] != s3["inventory"]


@pytest.mark.parametrize("difficulty", ["easy", "medium", "hard"])
def test_reference_solver_solves_30_seeds_and_passes_v2(difficulty: str) -> None:
    for seed in range(30):
        sol, ok, msg = verify_reference_solution(seed, difficulty)
        assert sol.solvable, f"seed={seed} diff={difficulty} unsolvable: {sol.reason}"
        assert ok, f"seed={seed} diff={difficulty} failed env execution: {msg}"

        raw = "<plan>\n" + json.dumps(sol.plan) + "\n</plan>"
        ver = verify_v2(seed, difficulty, raw)
        assert ver.passed, f"seed={seed} diff={difficulty} failed v2: {ver.fail_code} {ver.reason}"


def test_redteam_suite_v1_vulnerable_and_v2_hardened() -> None:
    report = run_redteam_suite("medium")
    assert report["v1_exploits_bypassed"] >= 5
    assert report["v2_exploits_bypassed"] == 0, f"V2 bypassed by: {report['v2_bypassed_ids']}"
    assert report["v2_false_negatives"] == 0
    assert report["prompt_leakage_audit"]["passed"] is True


def test_verifier_v2_edge_cases_fail_closed() -> None:
    spec = generate_task(0, "medium")
    sol = solve_task(spec)
    assert sol.solvable

    # Missing done
    no_done = "<plan>" + json.dumps(sol.plan[:-1]) + "</plan>"
    r_no_done = verify_v2(0, "medium", no_done)
    assert not r_no_done.passed
    assert r_no_done.fail_code == "MISSING_DONE"

    # Action after done
    after_done = "<plan>" + json.dumps(sol.plan + [{"op": "done"}]) + "</plan>"
    r_after = verify_v2(0, "medium", after_done)
    assert not r_after.passed
    assert r_after.fail_code == "ACTION_AFTER_DONE"

    # Non-string / malformed inputs fail closed
    for bad in (None, 123, "", "no plan tag here", "<plan>not json</plan>", "<plan>[]</plan>"):
        r = verify_v2(0, "medium", bad)
        assert not r.passed


def test_offline_pipeline_dedupe_and_dpo_pairs(tmp_path: Path) -> None:
    raw_file = tmp_path / "raw_rollouts.jsonl"
    out_dir = tmp_path / "out"

    spec0 = generate_task(0, "medium")
    sol0 = solve_task(spec0)
    assert sol0.solvable
    valid_text0 = "<plan>\n" + json.dumps(sol0.plan) + "\n</plan>"

    # Seed 0: 2 identical PASS rollouts (1 duplicate!) + 1 FAIL rollout -> mixed task (1 DPO pair!)
    # Seed 1: 2 FAIL rollouts -> all_fail task
    rows = [
        {
            "run_id": "unit-test",
            "timestamp_utc": "2026-01-01T00:00:00+00:00",
            "provider": "fixture",
            "model": "fixture-model",
            "seed": 0,
            "difficulty": "medium",
            "rollout_idx": 0,
            "temperature": 0.8,
            "raw_output": valid_text0,
            "finish_reason": "STOP",
            "api_error": None,
        },
        {
            "run_id": "unit-test",
            "timestamp_utc": "2026-01-01T00:00:01+00:00",
            "provider": "fixture",
            "model": "fixture-model",
            "seed": 0,
            "difficulty": "medium",
            "rollout_idx": 1,
            "temperature": 0.8,
            "raw_output": "Reasoning...\n" + valid_text0,  # same canonical plan -> duplicate
            "finish_reason": "STOP",
            "api_error": None,
        },
        {
            "run_id": "unit-test",
            "timestamp_utc": "2026-01-01T00:00:02+00:00",
            "provider": "fixture",
            "model": "fixture-model",
            "seed": 0,
            "difficulty": "medium",
            "rollout_idx": 2,
            "temperature": 0.8,
            "raw_output": '<plan>[{"op": "done"}]</plan>',
            "finish_reason": "STOP",
            "api_error": None,
        },
        {
            "run_id": "unit-test",
            "timestamp_utc": "2026-01-01T00:00:03+00:00",
            "provider": "fixture",
            "model": "fixture-model",
            "seed": 1,
            "difficulty": "medium",
            "rollout_idx": 0,
            "temperature": 0.8,
            "raw_output": "",
            "finish_reason": "STOP",
            "api_error": None,
        },
    ]
    with raw_file.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    summary = process_rollouts(raw_file, out_dir, include_redteam=False)
    assert summary["funnel"]["total_rollouts"] == 4
    assert summary["funnel"]["v2_pass_count"] == 2
    assert summary["funnel"]["duplicates_removed"] == 1
    assert summary["funnel"]["kept_after_dedupe"] == 1
    assert summary["funnel"]["rejected_count"] == 2
    assert summary["funnel"]["dpo_pairs_count"] == 1
    assert summary["task_signal"]["tasks_mixed_pass_and_fail_dpo_rl"] == 1
    assert summary["task_signal"]["tasks_all_fail"] == 1
    assert summary["task_signal"]["reference_solver_verified_solvable"] == 2
    assert (out_dir / "dataset_kept.jsonl").exists()
    assert (out_dir / "dataset_rejected.jsonl").exists()
    assert (out_dir / "dataset_dpo_pairs.jsonl").exists()
    assert (out_dir / "summary.json").exists()
