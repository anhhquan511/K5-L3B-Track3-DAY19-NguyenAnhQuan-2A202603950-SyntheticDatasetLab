"""Gemini API rollout generator for FulfillEnv (pure Python stdlib, no external SDK required).

Calls the Google Gemini REST API using GEMINI_API_KEY from environment or local .env file,
runs N tasks x k rollouts, and checkpoints every raw response to JSONL so offline
verification/filtering can be reproduced without an API key.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime as dt
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from src.env import VALID_DIFFICULTIES, FulfillEnv
from src.verifier import verify_v2


GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"


def load_dotenv(env_path: Path = Path(".env")) -> None:
    """Minimal .env loader (does not overwrite existing environment variables)."""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def get_api_key() -> str:
    load_dotenv()
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
    key = key.strip()
    if not key or key == "your_gemini_api_key_here":
        raise RuntimeError(
            "GEMINI_API_KEY not found. Create a local .env file with GEMINI_API_KEY=... "
            "(see .env.example) or set the GEMINI_API_KEY environment variable."
        )
    return key


def list_gemini_models(api_key: str) -> list[str]:
    """List available Gemini models supporting generateContent."""
    url = f"{GEMINI_API_BASE}/models?pageSize=100"
    req = urllib.request.Request(
        url,
        headers={"x-goog-api-key": api_key, "Accept": "application/json"},
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    models: list[str] = []
    for m in data.get("models", []):
        methods = m.get("supportedGenerationMethods", [])
        if "generateContent" in methods:
            name = m.get("name", "")
            if name.startswith("models/"):
                name = name[len("models/") :]
            models.append(name)
    return models


def call_gemini(
    api_key: str,
    model: str,
    prompt: str,
    temperature: float = 0.8,
    max_output_tokens: int = 2048,
    thinking_budget: int | None = None,
    max_retries: int = 5,
    timeout_sec: int = 90,
) -> dict[str, Any]:
    """Send a single generateContent request with exponential backoff on rate limits."""
    url = f"{GEMINI_API_BASE}/models/{model}:generateContent"
    gen_cfg: dict[str, Any] = {
        "temperature": temperature,
        "maxOutputTokens": max_output_tokens,
    }
    if thinking_budget is not None:
        gen_cfg["thinkingConfig"] = {"thinkingBudget": thinking_budget}

    payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": gen_cfg,
    }
    body = json.dumps(payload).encode("utf-8")

    last_err: str | None = None
    for attempt in range(max_retries):
        t0 = time.perf_counter()
        req = urllib.request.Request(
            url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": api_key,
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                raw_resp = json.loads(resp.read().decode("utf-8"))
            latency_ms = int((time.perf_counter() - t0) * 1000)

            candidates = raw_resp.get("candidates") or []
            if not candidates:
                return {
                    "raw_output": "",
                    "finish_reason": "NO_CANDIDATES",
                    "usage_metadata": raw_resp.get("usageMetadata", {}),
                    "latency_ms": latency_ms,
                    "api_error": f"No candidates returned: {raw_resp.get('promptFeedback')}",
                }

            cand0 = candidates[0]
            parts = cand0.get("content", {}).get("parts", [])
            # Exclude internal thought parts if API ever returns them separately
            text_parts = [p.get("text", "") for p in parts if not p.get("thought")]
            text = "\n".join(tp for tp in text_parts if tp)
            return {
                "raw_output": text,
                "finish_reason": cand0.get("finishReason", "UNKNOWN"),
                "usage_metadata": raw_resp.get("usageMetadata", {}),
                "latency_ms": latency_ms,
                "api_error": None,
            }
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:500]
            except Exception:
                pass
            last_err = f"HTTP {exc.code}: {err_body}"
            if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < max_retries:
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                wait_s = float(retry_after) if retry_after and retry_after.isdigit() else min(60.0, 2.0 ** (attempt + 1) * 2.0)
                print(
                    f"  [retry {attempt + 1}/{max_retries - 1}] HTTP {exc.code}; sleeping {wait_s:.1f}s...",
                    file=sys.stderr,
                    flush=True,
                )
                time.sleep(wait_s)
                continue
            return {
                "raw_output": "",
                "finish_reason": f"HTTP_{exc.code}",
                "usage_metadata": {},
                "latency_ms": int((time.perf_counter() - t0) * 1000),
                "api_error": last_err,
            }
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            if attempt + 1 < max_retries:
                wait_s = min(30.0, 2.0 ** (attempt + 1))
                print(
                    f"  [retry {attempt + 1}/{max_retries - 1}] {last_err}; sleeping {wait_s:.1f}s...",
                    file=sys.stderr,
                    flush=True,
                )
                time.sleep(wait_s)
                continue
            return {
                "raw_output": "",
                "finish_reason": "CLIENT_ERROR",
                "usage_metadata": {},
                "latency_ms": int((time.perf_counter() - t0) * 1000),
                "api_error": last_err,
            }

    return {
        "raw_output": "",
        "finish_reason": "EXHAUSTED_RETRIES",
        "usage_metadata": {},
        "latency_ms": 0,
        "api_error": last_err,
    }


def load_completed_keys(out_path: Path) -> set[tuple[int, str, int]]:
    done: set[tuple[int, str, int]] = set()
    if not out_path.exists():
        return done
    with out_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if rec.get("api_error") is None:
                    done.add((int(rec["seed"]), str(rec["difficulty"]), int(rec["rollout_idx"])))
            except Exception:
                pass
    return done


def parse_args() -> argparse.Namespace:
    load_dotenv()
    p = argparse.ArgumentParser(description="Generate FulfillEnv rollouts using Gemini API.")
    p.add_argument("--list-models", action="store_true", help="List available Gemini models and exit.")
    p.add_argument(
        "--model",
        default=os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        help="Gemini model name (default: GEMINI_MODEL env or gemini-3.5-flash-lite).",
    )
    p.add_argument("--difficulty", choices=VALID_DIFFICULTIES, default="medium")
    p.add_argument("--start-seed", type=int, default=0)
    p.add_argument("--num-tasks", type=int, default=25, help="Number of distinct seeds N.")
    p.add_argument("--k", type=int, default=4, help="Rollouts per task.")
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--max-output-tokens", type=int, default=4096)
    p.add_argument(
        "--thinking-budget",
        type=int,
        default=None,
        help="Optional Gemini 2.5 thinkingBudget (e.g. 0 to disable thinking tokens).",
    )
    p.add_argument("--delay", type=float, default=0.5, help="Seconds between API requests per worker.")
    p.add_argument("--workers", type=int, default=1, help="Concurrent worker threads (1-4 recommended).")
    p.add_argument("--out", type=Path, default=Path("data/raw_rollouts.jsonl"))
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Start fresh instead of resuming existing output file.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    api_key = get_api_key()

    if args.list_models:
        models = list_gemini_models(api_key)
        print(f"Found {len(models)} generateContent models:")
        for m in models:
            print(f"  - {m}")
        return

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.overwrite and args.out.exists():
        args.out.unlink()

    completed = set() if args.overwrite else load_completed_keys(args.out)
    total_planned = args.num_tasks * args.k
    run_id = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    print(
        f"Generating FulfillEnv rollouts | model={args.model} | difficulty={args.difficulty} | "
        f"seeds={args.start_seed}..{args.start_seed + args.num_tasks - 1} | k={args.k} | "
        f"temp={args.temperature} | thinking_budget={args.thinking_budget}"
    )
    if completed:
        print(f"Resuming: {len(completed)} rollouts already completed in {args.out}")

    jobs: list[tuple[int, int, str]] = []
    for seed in range(args.start_seed, args.start_seed + args.num_tasks):
        env = FulfillEnv()
        env.reset(seed=seed, difficulty=args.difficulty)
        prompt = env.render_prompt()
        env.close()
        for r_idx in range(args.k):
            if (seed, args.difficulty, r_idx) not in completed:
                jobs.append((seed, r_idx, prompt))

    pass_cnt = 0
    done_cnt = 0
    err_cnt = 0
    write_lock = threading.Lock()
    workers = max(1, int(args.workers))

    def run_one(job: tuple[int, int, str]) -> dict[str, Any]:
        seed, r_idx, prompt = job
        resp = call_gemini(
            api_key=api_key,
            model=args.model,
            prompt=prompt,
            temperature=args.temperature,
            max_output_tokens=args.max_output_tokens,
            thinking_budget=args.thinking_budget,
        )
        if args.delay > 0:
            time.sleep(args.delay)
        return {
            "run_id": run_id,
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "provider": "google_gemini_api",
            "model": args.model,
            "seed": seed,
            "difficulty": args.difficulty,
            "rollout_idx": r_idx,
            "temperature": args.temperature,
            "max_output_tokens": args.max_output_tokens,
            "thinking_budget": args.thinking_budget,
            "prompt": prompt,
            "raw_output": resp["raw_output"],
            "finish_reason": resp["finish_reason"],
            "usage_metadata": resp["usage_metadata"],
            "latency_ms": resp["latency_ms"],
            "api_error": resp["api_error"],
        }

    def handle_record(fout: Any, record: dict[str, Any]) -> None:
        nonlocal pass_cnt, done_cnt, err_cnt
        with write_lock:
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            fout.flush()

            done_cnt += 1
            if record["api_error"] is not None:
                err_cnt += 1
                status = f"API_ERR ({record['finish_reason']})"
            else:
                ver = verify_v2(record["seed"], args.difficulty, record["raw_output"])
                if ver.passed:
                    pass_cnt += 1
                    status = f"PASS (cost={ver.total_cost}, steps={ver.action_steps})"
                else:
                    status = f"FAIL:{ver.fail_code}"

            pct = 100.0 * pass_cnt / max(done_cnt - err_cnt, 1)
            print(
                f"  [{done_cnt + len(completed):3d}/{total_planned}] "
                f"seed={record['seed']:02d} r={record['rollout_idx'] + 1}/{args.k} | "
                f"{record['latency_ms']:4d}ms | {status:34s} | "
                f"running pass={pass_cnt}/{done_cnt - err_cnt} ({pct:.1f}%)",
                flush=True,
            )

    with args.out.open("a", encoding="utf-8") as fout:
        if workers == 1:
            for job in jobs:
                handle_record(fout, run_one(job))
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [pool.submit(run_one, job) for job in jobs]
                for fut in as_completed(futs):
                    handle_record(fout, fut.result())

    print(
        f"Done! New rollouts={done_cnt} (api_errors={err_cnt}, new_pass={pass_cnt}). "
        f"Run `python -m src.verify_dataset` to score, filter, and compute exact stats."
    )


if __name__ == "__main__":
    main()
