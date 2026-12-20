"""Probe co-occurrence in grounded fact cards locally or on an explicit Coding Plan route.

Only speaker and value co-occurrence can be scored mechanically. Fixtures with
split_at produce two consecutive writes and derived cards for semantic review.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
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
from lmem.runtime import FallbackConfig, ResilienceConfig
from systems.config import coding_plan_config, load_env
from systems.interactive import InteractiveMemory, LLMChoice


def matches(check, card):
    # Source speaker is not necessarily the grammatical subject of the fact.
    speaker = "assistant" if card.assertion_type == "assistant_statement" else "user"
    if speaker != check["speaker"]:
        return False
    if "number" in check:
        # Literal association probes have no gold answer visible at extraction time.
        def compact(value):
            return "".join(unicodedata.normalize("NFKC", value).casefold().split()).replace(",", "")

        event = getattr(card, "event", None)
        # An amount next to a different option in the same group does not
        # support this pairing. Do not match item ordinals as quantities.
        if event and event.items:
            from lmem.memory.events import option_label
            values = (v if event.group else (option_label(v, i) or v)
                      for i, v in enumerate(event.items, 1) if v)
        else:
            values = (card.content,)
        item = compact(check["item"])
        number = re.escape(compact(check["number"]))
        return any(item in text and re.search(rf"(?<![\d.]){number}(?!\d|\.\d)", text)
                   for text in map(compact, values))
    text = unicodedata.normalize("NFKC", card.content)
    return all(re.search(term, text, re.IGNORECASE) for term in check["terms"])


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


def evaluate(case, llm, *, detailed_events=False, repair_replies=False):
    # The expected terms are not available to the memory or its model.
    session = Session(case["id"], "2026-09-17", [Turn(*pair) for pair in case["turns"]])
    backend = ObservedBackend()
    split = case.get("split_at")
    options = {}
    if split is not None:
        options["resilience"] = ResilienceConfig(llm_timeout_s=90, operation_timeout_s=210)
    with InteractiveMemory(llm=llm, backend=backend, owns_backend=True, store_path=":memory:",
                           fallback=FallbackConfig(enabled=False), verify=False, source_recall=False,
                           source_excerpts=False, source_retention_minutes=0,
                           detailed_events=detailed_events, repair_replies=repair_replies, **options) as memory:
        if split is not None:
            statuses = []
            for i, turns in enumerate((session.turns[:split], session.turns[split:])):
                result = memory.ingest_session(Session(f"step-{i}", session.date, turns,
                                                       conversation_id="test"))
                statuses.append(result["extract_status"])
                if memory.store.conn.execute(
                        "SELECT 1 FROM source_messages WHERE content<>'' LIMIT 1").fetchone():
                    raise RuntimeError("Source text survived a write")
            facts = [{"session": c.session_id, "fact": c.content, "subject": c.subject,
                      "assertion_type": c.assertion_type, "observed_at": c.observed_at,
                      "event_time": c.event_time, "time_precision": c.time_precision,
                      "event": c.event.as_dict() if c.event else None} for c in memory.store.all_cards()
                     if memory.sources.reference_locations(c.id)]
            return dict(id=case["id"], status=statuses, facts=facts, remaining_messages=0,
                        usage=dict(backend.usage), protocol_sha256=sorted(backend.protocols))
        result = memory.ingest_session(session)
        cards = memory.store.all_cards()
        linked = [c for c in cards if memory.sources.reference_locations(c.id)]
        checks = case["positive"] if "positive" in case else case["checks"]
        hits = [any(matches(check, c) for c in linked) for check in checks]
        conflicts = [any(matches(check, c) for c in linked) for check in case.get("negative", [])]
        remaining = memory.store.conn.execute(
            "SELECT count(*) FROM source_messages WHERE content<>''").fetchone()[0]
        if remaining:
            raise RuntimeError("Source text survived a write")
        return dict(id=case["id"], checks=hits, conflicts=conflicts, status=result["extract_status"],
                    cards=len(cards), linked=len(linked), remaining_messages=remaining,
                    usage=dict(backend.usage), protocol_sha256=sorted(backend.protocols))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases", type=Path, default=Path(__file__).with_name("fact_transfer_zh.json"),
                   help="Path to the JSON cases. Source distributions omit the input files.")
    p.add_argument("--port", type=int)
    p.add_argument("--model")
    p.add_argument("--coding-plan", action="store_true",
                   help="Send these fixtures to GLM-5.3-Flash with the dedicated ZAI_CODING_KEY")
    writers = p.add_mutually_exclusive_group()
    writers.add_argument("--repair-replies", action="store_true",
                         help="Enable one bounded extra call for missing structured assistant lists")
    writers.add_argument("--detailed-events", action="store_true",
                   help="Request separate event arguments and ordered assistant replies")
    p.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=1)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    if args.output.exists() or (args.port is not None and not 1 <= args.port <= 65535):
        p.error("Use an available local port and a new output path.")
    if args.coding_plan and (args.port is not None or args.model is not None):
        p.error("--port and --model configure the local route only")
    try:
        data = args.cases.read_bytes()
    except OSError as exc:
        p.error(f"Cannot read {args.cases} ({exc.strerror}). Supply a readable JSON file with --cases. "
                "See docs/结构化事实抽取与泛化.md for the published examples.")
    cases = json.loads(data)
    if len(set(c["id"] for c in cases)) != len(cases) or not cases:
        p.error("Cases must be non-empty and have unique IDs.")
    split = any("split_at" in c for c in cases)
    if split and not all(type(c.get("split_at")) is int and 0 < c["split_at"] < len(c["turns"])
                         for c in cases):
        p.error("Every case in a split suite must specify two non-empty groups of turns.")
    if args.coding_plan:
        load_env(ROOT / ".env")
        try:
            cfg = coding_plan_config()
        except ValueError as exc:
            p.error(str(exc))
        llm = LLMChoice("openai", cfg.name, cfg.base_url, "ENV:" + cfg.api_key_env,
                        extra_body={"reasoning_effort": "low"})
    else:
        llm = LLMChoice("openai", args.model or "qwen3-4b-instruct-2507",
                        f"http://127.0.0.1:{args.port or 8321}/v1", "local")
    report = dict(fixtures_sha256=hashlib.sha256(data).hexdigest(), model=llm.model,
                  endpoint=llm.base_url, embedding="none", detailed_events=args.detailed_events,
                  repair_replies=args.repair_replies, cases=[])
    probe = partial(evaluate, llm=llm, detailed_events=args.detailed_events, repair_replies=args.repair_replies)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(probe, cases):
            report["cases"].append(result)
            print(len(report["cases"]), result["id"], result["status"], flush=True)
    if split:
        report["scoring"] = "manual"
    else:
        checks = [hit for case in report["cases"] for hit in case["checks"]]
        conflicts = [hit for case in report["cases"] for hit in case["conflicts"]]
        report.update(total=len(checks), hits=sum(checks),
                      negative_total=len(conflicts), negative_hits=sum(conflicts))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
        f.write("\n")
    if split:
        print("Review the derived facts against the separate fixture file.")
        return
    print(f"{sum(checks)}/{len(checks)} values found together")
    if conflicts:
        print(f"{sum(conflicts)}/{len(conflicts)} negative pairs found together (review for false positives)")


if __name__ == "__main__":
    main()
