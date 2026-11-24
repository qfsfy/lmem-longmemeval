"""Run the synthetic product update benchmark with GLM-5.3-Flash and no embeddings."""
from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import benchmark_semantic_updates as bench
from systems.config import load_env, zhipu_config


def main() -> None:
    cases = (*bench.CASES, *bench.HOLDOUT_CASES, *bench.PROSPECTIVE_CASES, *bench.TEMPORAL_CASES)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=1)
    parser.add_argument("--case", action="append", choices=[case.name for case in (*cases, *bench.TRANSFER_CASES)])
    parser.add_argument("--transfer-only", action="store_true", help="Run the separate six-case generalization check")
    parser.add_argument("--request-timeout", type=float, default=45.0)
    parser.add_argument("--operation-timeout", type=float, default=100.0)
    args = parser.parse_args()
    if args.transfer_only:
        cases = bench.TRANSFER_CASES
    elif args.case:
        cases = (*cases, *bench.TRANSFER_CASES)
    if args.case:
        cases = tuple(case for case in cases if case.name in args.case)
        if not cases:
            parser.error("No selected cases belong to this suite.")
    args.disable_adjudication = False
    load_env()
    cfg = zhipu_config()
    if cfg.name != "glm-5.3-flash" or cfg.base_url.rstrip("/") not in (
        "https://open.bigmodel.cn/api/coding/paas/v4", "https://open.bigmodel.cn/api/paas/v4",
    ):
        parser.error("Select glm-5.3-flash at an official BigModel endpoint.")
    if not cfg.has_key():
        parser.error("Set ZAI_CODING_KEY in the environment or the working directory's .env file.")
    model = bench.LLMChoice("openai", cfg.name, cfg.base_url, "ENV:" + cfg.api_key_env)
    measured = (
        "src/lmem/llm/client.py", "src/lmem/memory/grounding.py", "src/lmem/memory/schema.py",
        "src/lmem/memory/sources.py", "src/lmem/memory/store.py", "systems/interactive.py",
        "systems/prompts.py", "systems/update_review.py", "systems/write.py",
        "scripts/benchmark_semantic_updates.py", "scripts/benchmark_glm_updates.py",
    )
    rows = []
    result = {
        "model": cfg.name, "arm": "structured", "embedding": "none", "workers": args.workers,
        "request_timeout": args.request_timeout, "operation_timeout": args.operation_timeout,
        "source_sha256": {name: hashlib.sha256((bench.ROOT / name).read_bytes()).hexdigest()
                          for name in measured}, "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for start in range(0, len(cases), args.workers):
            batch = cases[start:start + args.workers]
            pending = [pool.submit(bench.evaluate, case, "structured", args, llm=model) for case in batch]
            rows.extend(job.result() for job in pending)
            errors = {call["error"] for row in rows[start:]
                      for call in row["model_calls"] if "error" in call}
            result["summary"] = bench.summarize(rows)
            args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(f"{len(rows)}/{len(cases)}", json.dumps(result["summary"]), flush=True)
            # An SDK request timeout is a measured product outcome for this case.
            errors.discard("APITimeoutError")
            if errors:
                raise SystemExit("Provider error(s): " + ", ".join(sorted(errors)))


if __name__ == "__main__":
    main()
