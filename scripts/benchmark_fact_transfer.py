"""Probe co-occurrence in grounded fact cards using synthetic conversations on a local server.

Only the speaker and the co-occurrence of the supplied values are scored. This
cannot evaluate entailment or the correctness of a generated answer.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import sys
import unicodedata


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from lmem.llm.client import OpenAICompatBackend
from lmem.memory.schema import Session, Turn
from lmem.runtime import FallbackConfig
from systems.interactive import InteractiveMemory, LLMChoice


def matches(check, card):
    # Source speaker is not necessarily the grammatical subject of the fact.
    speaker = "assistant" if card.assertion_type == "assistant_statement" else "user"
    text = unicodedata.normalize("NFKC", card.content)
    return speaker == check["speaker"] and all(
        re.search(term, text, re.IGNORECASE) for term in check["terms"]
    )


class ObservedBackend(OpenAICompatBackend):
    def __init__(self):
        super().__init__()
        self.usage = Counter()
        self.protocols = set()

    def complete(self, **kwargs):
        if kwargs["task"] != "extract":
            raise AssertionError("Unexpected additional model call")
        contract = kwargs["system"] + json.dumps(kwargs["schema"].model_json_schema(), sort_keys=True)
        self.protocols.add(hashlib.sha256(contract.encode()).hexdigest())
        self.usage["calls"] += 1
        reply = super().complete(**kwargs)
        for key in ("prompt_tokens", "completion_tokens"):
            self.usage[key] += int((reply.usage or {}).get(key, 0))
        return reply


def evaluate(case, llm):
    # The expected terms are not available to the memory or its model.
    session = Session(case["id"], "2026-09-17", [Turn(*pair) for pair in case["turns"]])
    backend = ObservedBackend()
    with InteractiveMemory(llm=llm, backend=backend, owns_backend=True, store_path=":memory:",
                           fallback=FallbackConfig(enabled=False), verify=False, source_recall=False,
                           source_excerpts=False, source_retention_minutes=0) as memory:
        result = memory.ingest_session(session)
        cards = memory.store.all_cards()
        linked = [c for c in cards if memory.sources.reference_locations(c.id)]
        hits = [any(matches(check, c) for c in linked) for check in case["checks"]]
        remaining = memory.store.conn.execute(
            "SELECT count(*) FROM source_messages WHERE content<>''").fetchone()[0]
        return dict(id=case["id"], checks=hits, status=result["extract_status"],
                    cards=len(cards), linked=len(linked), remaining_messages=remaining,
                    usage=dict(backend.usage), protocol_sha256=sorted(backend.protocols))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases", type=Path, default=Path(__file__).with_name("fact_transfer_zh.json"))
    p.add_argument("--port", type=int, default=8321)
    p.add_argument("--model", default="qwen3-4b-instruct-2507")
    p.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=1)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    if not 1 <= args.port <= 65535 or args.output.exists():
        p.error("Use an available local port and a new output path.")
    data = args.cases.read_bytes()
    cases = json.loads(data)
    if len(set(c["id"] for c in cases)) != len(cases) or not cases:
        p.error("Cases must be non-empty and have unique IDs.")
    llm = LLMChoice("openai", args.model, f"http://127.0.0.1:{args.port}/v1", "local")
    report = dict(fixtures_sha256=hashlib.sha256(data).hexdigest(), model=args.model, cases=[])
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(lambda case: evaluate(case, llm), cases):
            report["cases"].append(result)
            print(len(report["cases"]), result["id"], result["status"], flush=True)
    checks = [hit for case in report["cases"] for hit in case["checks"]]
    report.update(total=len(checks), hits=sum(checks))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(f"{sum(checks)}/{len(checks)} values found together")


if __name__ == "__main__":
    main()
