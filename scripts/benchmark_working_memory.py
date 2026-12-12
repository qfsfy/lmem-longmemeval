"""Compare evidence ranking and optional local model answers on fixed scoped follow-ups."""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
import unicodedata
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from lmem.config import ModelConfig
from lmem.memory.schema import Session, Turn
from lmem.memory.strength import DecayConfig
from lmem.runtime import FallbackConfig, ResilienceConfig
from scripts.benchmark_product_oracle import trace_model_calls
from systems.interactive import EmbedChoice, InteractiveMemory, LLMChoice
from systems.model_catalog import normalize_base_url


EVIDENCE_TOKENS = 512
EXCERPT_LIMIT = 6
QUERY_DAY = "2024-10-09"
TARGET_DAY = "2024-10-07"
DISTRACTOR_DAY = "2024-10-08"
READER_MAX_TOKENS = 400
LOCAL_RESILIENCE = ResilienceConfig(llm_timeout_s=45, operation_timeout_s=90, llm_cooldown_s=0)


@dataclass(frozen=True)
class Followup:
    name: str
    prompt: str
    target: str
    target_value: str
    distractor: str
    distractor_value: str


FOLLOWUPS = (
    Followup("temporary-code", "What was that code again?",
             "The field crew will check in with Alder-Finch.", "Alder-Finch",
             "That code again for the backup field crew is Birch-Heron.", "Birch-Heron"),
    Followup("release-milestone", "What did we settle on just now?",
             "Release rehearsal is set for October 21.", "October 21",
             "We settled on October 22 just now.", "October 22"),
    Followup("outreach-owner", "Who was that owner we mentioned earlier?",
             "The partner inbox lands with Amira Cole.", "Amira Cole",
             "The owner we mentioned earlier for this inbox was Aaron Park.", "Aaron Park"),
    Followup("visit-cap", "What was the limit we just set?",
             "Keep this trial group to 18 guests.", "18 guests",
             "The limit we just set for the other trial is 24 guests.", "24 guests"),
    Followup("room-label", "What was that room again?",
             "The orientation takes place in Room Juniper.", "Room Juniper",
             "The workshop room again is Room Chestnut.", "Room Chestnut"),
    Followup("dispatch-time", "What time did you just say?",
             "The courier departs at 14:35.", "14:35",
             "The departure time I just said for this courier was 16:20.", "16:20"),
    Followup("archive-copy", "Which folder did we mention earlier?",
             "Keep the archive copy in the Cedarbox folder.", "Cedarbox",
             "The folder we mentioned earlier for the archive copy is Pinebox.", "Pinebox"),
    Followup("sample-count", "What was that sample count again?",
             "The required sample count is 72 specimens.", "72 specimens",
             "For a separate order, we requested 48 specimens.", "48 specimens"),
    Followup("cn-access-label", "刚才那个代号是什么？",
             "这组访客使用晴湾通行。", "晴湾",
             "另一个活动刚才那个代号是银桥。", "银桥"),
    Followup("cn-checkpoint", "我们刚才定的是哪一天？",
             "第二次内测安排在十月十九日。", "十月十九日",
             "另一次演练我们刚才定的日期是十月二十日。", "十月二十日"),
    Followup("cn-delivery-point", "前面提到的交接地点是哪里？",
             "样机最终放到白桦交接点。", "白桦交接点",
             "这组设备前面提到的交接地点是沙枣交接点。", "沙枣交接点"),
    Followup("cn-sheet-owner", "刚才说的排期表负责人是谁？",
             "排期表负责人：秦霜。", "秦霜",
             "冯遥会收集下个月的会议记录。", "冯遥"),
)


def capture_fixture(memory: InteractiveMemory) -> None:
    for case in FOLLOWUPS:
        memory.capture_source_session(Session(
            f"{case.name}-target", TARGET_DAY,
            [Turn("user", "Please record the latest decision for my project."),
             Turn("assistant", case.target)], conversation_id=case.name,
        ))
        memory.capture_source_session(Session(
            f"{case.name}-distractor", DISTRACTOR_DAY,
            [Turn("user", "Please file this under my separate project."),
             Turn("assistant", case.distractor)], conversation_id=f"{case.name}-other",
        ))


def rank_of(evidence: list[dict], session_id: str, value: str) -> int | None:
    return next((rank for rank, item in enumerate(evidence, 1)
                 if item.get("session_id") == session_id and value in item.get("content", "")), None)


def normalized_answer(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def measure_arm(typed_memory: bool, model: ModelConfig | None = None) -> dict:
    with InteractiveMemory(
        llm=LLMChoice(protocol="openai" if model else "mock"), model_config=model,
        embed=EmbedChoice(tier="none"), fallback=FallbackConfig(), decay_cfg=DecayConfig(),
        resilience=LOCAL_RESILIENCE if model else ResilienceConfig(),
        store_path=":memory:", verify=False, touch_on_answer=False, source_excerpts=True,
        excerpt_ranking="passage", excerpt_limit=EXCERPT_LIMIT, evidence_tokens=EVIDENCE_TOKENS,
        typed_memory=typed_memory,
    ) as memory:
        capture_fixture(memory)
        calls = trace_model_calls(memory.backend) if model else []
        followups = {}
        for case in FOLLOWUPS:
            start = len(calls)
            result = memory.answer(case.prompt, known_at=QUERY_DAY, conversation_id=case.name)
            evidence = result["evidence"]
            row = followups[case.name] = {
                "gold_rank": rank_of(evidence, f"{case.name}-target", case.target_value),
                "distractor_rank": rank_of(evidence, f"{case.name}-distractor", case.distractor_value),
                "out_of_scope_working_items": sum(
                    item.get("memory_type") == "working"
                    and item.get("session_id") != f"{case.name}-target"
                    for item in evidence
                ),
            }
            if model:
                answer = normalized_answer(result["answer"])
                generated = result["generated"]
                target_hit = generated and normalized_answer(case.target_value) in answer
                distractor_hit = generated and normalized_answer(case.distractor_value) in answer
                row.update(
                    prompt=case.prompt, target_value=case.target_value, distractor_value=case.distractor_value,
                    answer=result["answer"], generated=generated, abstained=result["meta"]["abstained"],
                    answer_hit=target_hit and not distractor_hit, target_hit=target_hit,
                    distractor_hit=distractor_hit, llm_status=result["llm_status"],
                    degraded_to=result["degraded_to"], evidence_items=len(evidence), model_calls=calls[start:],
                )

        control_queries = {
            "no-conversation": ("What was that code again?", QUERY_DAY, ""),
            "unknown-conversation": ("What was that code again?", QUERY_DAY, "unknown"),
            "standalone-question": ("The Cedarbox folder", QUERY_DAY, "temporary-code"),
            "before-archive": ("What was that code again?", "2024-10-06", "temporary-code"),
        }
        controls = {}
        if not model:
            for name, (prompt, known_at, conversation_id) in control_queries.items():
                evidence = memory.answer(prompt, known_at=known_at, conversation_id=conversation_id)["evidence"]
                controls[name] = {
                    "evidence_items": len(evidence),
                    "working_items": sum(item.get("memory_type") == "working" for item in evidence),
                }

    gold_ranks = [row["gold_rank"] for row in followups.values()]
    arm = {
        "metrics": {
            "queries": len(gold_ranks),
            "hit_at_1": sum(rank == 1 for rank in gold_ranks),
            "hit_at_3": sum(rank is not None and rank <= 3 for rank in gold_ranks),
            "mrr": round(sum(1 / rank for rank in gold_ranks if rank is not None) / len(gold_ranks), 4),
            "paired_distractor_at_1": sum(row["distractor_rank"] == 1 for row in followups.values()),
            "out_of_scope_working_items": sum(row["out_of_scope_working_items"] for row in followups.values()),
        },
        "followups": followups,
    }
    if model:
        arm["answer_metrics"] = {
            "queries": len(followups),
            "generated": sum(row["generated"] for row in followups.values()),
            "not_generated": sum(not row["generated"] for row in followups.values()),
            "not_generated_no_evidence": sum(
                not row["generated"] and not row["evidence_items"] for row in followups.values()
            ),
            "model_failures": sum(row["llm_status"] != "ok" for row in followups.values()),
            "backend_calls": len(calls),
            "backend_exceptions": sum("error_type" in call for call in calls),
            "abstained": sum(row["abstained"] for row in followups.values()),
            "target_hits": sum(row["target_hit"] for row in followups.values()),
            "distractor_hits": sum(row["distractor_hit"] for row in followups.values()),
            "answer_hits": sum(row["answer_hit"] for row in followups.values()),
        }
    else:
        arm["controls"] = controls
    return arm


def _legacy_reader():
    """Frozen working-reference detector from 8d7f5c2 and the old global type weighting."""
    from scripts.benchmark_memory_types import _legacy_rank
    from systems import interactive
    from systems.prompts import build_prompt

    near = re.compile(
        r"\b(?:just now|(?:i|we|you) just (?:discussed|said|mentioned|chose|picked|decided|agreed|set)|"
        r"(?:that|those)\b[^.!?]{0,42}\bagain|(?:the|that) (?:one|option) (?:above|we just))\b"
        r"|刚才|刚刚|方才|前面(?:那个|提到的|选的|说的)|上面(?:那个|提到的|选的|说的)|这轮(?:对话|讨论)",
        re.I)
    return patch.multiple(interactive, refers_to_working_memory=near.search, rank_memory_types=_legacy_rank,
                          prioritize_recent_facts=lambda store, cards, *args: cards,
                          focus_working_answer=lambda cards, question: cards,
                          build_prompt=lambda *args, **kwargs: build_prompt(*args, typed_memory=False))


def measure_legacy(model=None):
    with _legacy_reader():
        return measure_arm(True, model)


FACT_PAIRS = (
    ("我喜欢蓝色。", "我喜欢红色。", "刚才我喜欢什么颜色？", "蓝色", "红色"),
    ("我的猫叫团团。", "我的猫叫圆圆。", "刚才说的小猫叫什么名字？", "团团", "圆圆"),
    ("我计划周一爬山。", "我计划周二游泳。", "刚才我的计划是什么？", "周一爬山", "周二游泳"),
    ("I bought a red kite.", "I bought a blue car.", "What did I just say I bought?", "a red kite", "a blue car"),
    ("I play tennis.", "I play soccer.", "What did I just say I play?", "tennis", "soccer"),
    ("I visited London.", "I visited Berlin.", "Which city did I just say I visited?", "London", "Berlin"),
)


def measure_facts(model=None, legacy=True):
    """Write each synthetic pair once. Ask the same question from both conversations."""
    def deny_text(action, table, column, schema, trigger):
        if action == sqlite3.SQLITE_READ and (table, column) == ("source_messages", "content"):
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    options = dict(embed=EmbedChoice("none"), source_excerpts=False, verify=False, touch_on_answer=False,
                   evidence_tokens=EVIDENCE_TOKENS, decay_cfg=DecayConfig(), resilience=LOCAL_RESILIENCE,
                   fallback=FallbackConfig(enabled=False))
    arms = {key: [] for key in (("off", "legacy", "on") if legacy else ("off", "on"))}
    conversations = ("one", "two")
    for left, right, question, a, b in FACT_PAIRS:
        with InteractiveMemory(llm=LLMChoice("mock"), store_path=":memory:", **options) as writer:
            for cid, text in zip(conversations, (left, right)):
                writer.ingest_session(Session(cid, "2026-01-01", [Turn("user", text)], conversation_id=cid))
            if [c.value for c in writer.store.all_cards()] != [a, b]:
                raise ValueError("Unexpected rule extraction for a fact pair")
            with InteractiveMemory(llm=LLMChoice("openai" if model else "mock"), model_config=model,
                                   store=writer.store, owns_store=False, **options) as reader:
                reader.store.conn.set_authorizer(deny_text)
                for cid, target, other in zip(conversations, (a, b), (b, a)):
                    for name, cases in arms.items():
                        reader.typed_memory = name != "off"
                        with _legacy_reader() if name == "legacy" else nullcontext():
                            result = reader.answer(question, conversation_id=cid, use_source_excerpts=False)
                        evidence = result["evidence"]
                        first = bool(evidence and evidence[0]["session_id"] == cid)
                        case = dict(question=question, target=target, distractor=other, first=first)
                        if model:
                            answer = normalized_answer(result["answer"])
                            hit = normalized_answer(target) in answer and normalized_answer(other) not in answer
                            case.update(answer=result["answer"], usage=result["meta"].get("usage"),
                                        passed=bool(result["generated"] and result["llm_status"] == "ok" and hit))
                        cases.append(case)
                reader.store.conn.set_authorizer(None)
    return {name: dict(first=sum(r["first"] for r in rows), cases=rows,
                       passed=sum(r["passed"] for r in rows) if model else None) for name, rows in arms.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Write the JSON report to this path.")
    parser.add_argument("--url", help="OpenAI-compatible API root for the local reader.")
    parser.add_argument("--model", help="Model name for the local reader.")
    parser.add_argument("--legacy", action="store_true", help="Include the 2026-11-25 working-memory arm")
    parser.add_argument("--facts-only", action="store_true", help="Use the six fact pairs and deny source body reads")
    args = parser.parse_args()
    if bool(args.url) != bool(args.model):
        parser.error("--url and --model must be supplied together.")
    model = None
    if args.url:
        try:
            url = normalize_base_url("openai", args.url)
        except ValueError as exc:
            parser.error(str(exc))
        model = ModelConfig(name=args.model, base_url=url, api_key_value="local",
                            temperature=0, max_tokens=READER_MAX_TOKENS)
    report = {
        "benchmark": "scoped-working-followups-v1",
        "scope": "Handwritten English and Chinese retrieval stress cases and four controls. "
                 "Their values and source locations are scored in answer evidence without generated QA scoring.",
        "settings": {
            "source_sessions": 2 * len(FOLLOWUPS), "evidence_tokens": EVIDENCE_TOKENS,
            "excerpt_limit": EXCERPT_LIMIT, "excerpt_ranking": "passage", "embedding": "none",
            "reader": "mock", "known_at": QUERY_DAY,
        },
    }
    if model:
        report["scope"] = (
            "Handwritten English and Chinese retrieval stress cases. Evidence is scored by source and value. "
            "Answer hits require a generated answer containing the target value and excluding the paired "
            "distractor value after Unicode NFKC, case folding and whitespace normalization."
        )
        report["settings"].update(
            reader="openai-compatible", base_url=model.base_url, model=model.name,
            temperature=model.temperature, max_output_tokens=model.max_tokens,
            request_timeout_s=LOCAL_RESILIENCE.llm_timeout_s,
            operation_timeout_s=LOCAL_RESILIENCE.operation_timeout_s, workers=1,
        )
    if args.facts_only:
        report.update(benchmark="scoped-fact-pairs-v1", scope="Six pairs, two questions per pair.",
                      **measure_facts(model, args.legacy))
        report["settings"].update(source_sessions=2 * len(FACT_PAIRS), source_excerpts=False, excerpt_limit=0,
                                  known_at=None, excerpt_ranking=None)
    else:
        report["off"] = measure_arm(False, model)
        if args.legacy:
            report["legacy"] = measure_legacy(model)
        report["on"] = measure_arm(True, model)
    output = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.out:
        args.out.write_text(output, encoding="utf-8")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
