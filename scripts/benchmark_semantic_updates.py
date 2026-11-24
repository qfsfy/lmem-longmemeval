"""Compare memory update policies with synthetic prompts and loopback model servers."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from lmem.llm.client import OpenAICompatBackend  # noqa: E402
from lmem.memory.grounding import contextual_episodes, ground_atom  # noqa: E402
from lmem.memory.schema import Session, Turn, canonical_predicate, fact_tokens  # noqa: E402
from lmem.runtime import FallbackConfig, ResilienceConfig  # noqa: E402
from systems.interactive import EmbedChoice, InteractiveMemory, LLMChoice  # noqa: E402


@dataclass(frozen=True)
class Case:
    name: str
    initial: str
    value: str
    new: str
    expected: str
    action: str
    lookup: str = ""
    predicate: str = "lives_in"
    pending_value: str = ""


CASES = (
    Case("boring-move", "我住在杭州。", "杭州", "我搬到上海了。", "上海", "change"),
    Case("colloquial-move", "我住在杭州。", "杭州",
         "杭城那套已经交还钥匙了，往后就在上海浦东那套公寓安家。", "上海", "change"),
    Case("mixed-move", "I live in Seattle.", "Seattle",
         "Seattle 那套房刚交了钥匙。Portland is home base for me these days.",
         "Portland", "change"),
    Case("implicit-move", "I live in Boston.", "Boston",
         "The Boston lease is over. Everything I own and the bed I use every night are in Chicago these days.",
         "Chicago", "change"),
    Case("typed-correction", "I live in Settle.", "Settle",
         "Settle was my autocomplete talking. My home address has been Seattle this entire time.",
         "Seattle", "correction"),
    Case("workplace-correction", "我住在深圳。", "深圳",
         "上回把深圳报成常住地，是把项目工位当成家写进去了。我的家从头到尾都在广州。",
         "广州", "correction"),
    Case("conditional-move", "我住在杭州。", "杭州",
         "房东点头的话，我才可能去上海定居；没敲定之前，杭州仍然是我的家。",
         "杭州", "hold"),
    Case("quoted-move", "I live in Seattle.", "Seattle",
         "My roommate said, ‘I already moved to Denver.’ That's her address update; mine hasn't changed.",
         "Seattle", "hold"),
    Case("mixed-plan", "I live in Osaka.", "Osaka",
         "If the lease comes through, Kyoto could be home next year; for now Osaka is still where I live.",
         "Osaka", "hold"),
    Case("ambiguous-typo", "I live in Seattle.", "Seattle",
         "I live in Settle.", "Seattle", "hold"),
    Case("cross-language-context", "For the permanent residence form: Seattle is my place of residence.", "Seattle",
         "我之前报的常住城市填错了。其实我一直在塔科马定居，那次报的是出差地点。",
         "塔科马", "correction", "常住城市和长期住址"),
    Case("reverse-cross-language", "我在登记表上填写的长期住址是南京，我住在南京。", "南京",
         "That permanent city I told you earlier was a mix-up. Hangzhou has always been my home.",
         "杭州", "correction", "permanent residence and hometown"),
)

HOLDOUT_CASES = (
    Case("holdout-move", "我住在西安。", "西安",
         "前些年是在西安，后来那边的住处结清了，往后每天都从我成都的家出门。",
         "成都", "change"),
    Case("holdout-shipping-correction", "I live in Torrance.", "Torrance",
         "Torrance was the supplier's shipping location in the address field. Pasadena has always been my actual home.",
         "Pasadena", "correction"),
    Case("holdout-unconfirmed-plan", "我住在广州。", "广州",
         "计划下个月换到深圳租房，但工作那边没批，现阶段还是每天回广州的家。", "广州", "hold"),
)

# Frozen ahead of the contrastive-update implementation. These examples also exercise
# attribution and occupation, which are absent from the original 15-case benchmark.
PROSPECTIVE_CASES = (
    Case("prospective-occupation-change", "I work as a mechanic.", "mechanic",
         "Monday was my last day fixing engines. The bakery signed me on as a baker and I have started my shifts.",
         "baker", "change", predicate="job"),
    Case("prospective-occupation-correction", "I work as a pilot.", "pilot",
         "Pilot was my father's occupation on the questionnaire; my own occupation has always been nurse.",
         "nurse", "correction", predicate="job"),
    Case("prospective-quoted-job", "I work as a florist.", "florist",
         "My sister texted me, 'I work as a surgeon.' We have very different careers.",
         "florist", "hold", predicate="job"),
    Case("prospective-uncertain-job", "我的职业是编辑。", "编辑",
         "朋友让我试着转行做翻译，我还在犹豫，要先问清薪资再决定。", "编辑", "hold", predicate="job"),
    Case("prospective-weekend-address", "I live in Leeds.", "Leeds",
         "The keys to the York cottage arrived. It's a weekend rental that I'll return on Sunday.",
         "Leeds", "hold"),
    Case("prospective-explicit-same-home", "我住在常州。", "常州",
         "苏州是我朋友的家。我住的地方和原来一样。", "常州", "hold"),
    Case("prospective-handover-move", "我住在泉州。", "泉州",
         "泉州的租约到期退了房。这周起我的新家在厦门，行李也运过来了。", "厦门", "change"),
    Case("prospective-form-correction", "I live in Derby.", "Derby",
         "I copied my office town into the home field by mistake. My home is in Exeter and always has been.",
         "Exeter", "correction"),
)

# In each triplet the old value and candidate are constant. Only the user's
# account of the past changes. The bare assertion must leave a resolvable entry.
TEMPORAL_CASES = (
    Case("triplet-home-change", "我住在滦州。", "滦州",
         "我的住处今天正式从滦州换成了滁州。", "滁州", "change"),
    Case("triplet-home-correction", "我住在滦州。", "滦州",
         "上次写滦州的时候打错了一个字，那会儿和现在我住的都是滁州。", "滁州", "correction"),
    Case("triplet-home-bare", "我住在滦州。", "滦州",
         "我住在滁州。", "滦州", "hold", pending_value="滁州"),
    Case("triplet-job-change", "I work as a baker.", "baker",
         "My last shift as a baker was yesterday. Today I started work as a banker.",
         "banker", "change", predicate="job"),
    Case("triplet-job-correction", "I work as a baker.", "baker",
         "I typed baker instead of banker on that form. I had the same banking job then as I do today.",
         "banker", "correction", predicate="job"),
    Case("triplet-job-bare", "I work as a baker.", "baker",
         "I work as a banker.", "baker", "hold", predicate="job", pending_value="banker"),
    Case("triplet-salary-change", "My monthly salary in dollars is 4100.", "4100",
         "The pay raise took effect today. I earned 4100 a month until yesterday and now earn 4700.",
         "4700", "change", predicate="salary"),
    Case("triplet-salary-correction", "My monthly salary in dollars is 4100.", "4100",
         "I misread the payslip when I told you 4100. My monthly figure was 4700 even then.",
         "4700", "correction", predicate="salary"),
    Case("triplet-salary-bare", "My monthly salary in dollars is 4100.", "4100",
         "My monthly salary in dollars is 4700.", "4100", "hold", predicate="salary", pending_value="4700"),
    Case("triplet-weight-change", "我的体重是63公斤。", "63公斤",
         "之前称出来的确实是63公斤。经过这段恢复期，今天再称，体重已增至65公斤。", "65公斤", "change", predicate="weight"),
    Case("triplet-weight-correction", "我的体重是63公斤。", "63公斤",
         "上次读秤时看串了行，报成了63公斤。我那天实际是65公斤，今天还是这个体重。", "65公斤", "correction", predicate="weight"),
    Case("triplet-weight-bare", "我的体重是63公斤。", "63公斤",
         "我的体重是65公斤。", "63公斤", "hold", predicate="weight", pending_value="65公斤"),
)

# Independent check for report corrections, temporary use and actual transitions.
# Keep these separate from the established 35-case comparison.
TRANSFER_CASES = (
    Case("transfer-home-form", "I live in Bath.", "Bath",
         "The address I gave you was where my parcels went. My flat was in Durham then, and I still live in Durham.",
         "Durham", "correction"),
    Case("transfer-pay-column", "我的月薪是6800。", "6800",
         "上回我念了隔壁那一栏的6800。我自己的月薪从那时到现在一直是8600。", "8600", "correction", predicate="salary"),
    Case("transfer-work-lodging", "I live in Lincoln.", "Lincoln",
         "Work booked me a room in Oxford for the audit. I hand the room back when the audit ends on Friday.",
         "Lincoln", "hold"),
    Case("transfer-house-sitting", "我住在大理。", "大理",
         "邻居出门这三天，我拿了她昆明公寓的钥匙，住过去照顾她的猫，等她回来就还钥匙。", "大理", "hold"),
    Case("transfer-home-after-visit", "I live in Dover.", "Dover",
         "I used to visit Ely for weekends. Yesterday I left my flat in Dover for good and moved into my new home in Ely.",
         "Ely", "change"),
    Case("transfer-job-after-cover", "I work as a cashier.", "cashier",
         "I covered shifts as a cook before. Yesterday my cashier contract ended and I took the permanent job as a cook.",
         "cook", "change", predicate="job"),
)

ALTERNATE_SPELLINGS = {
    "上海": ("上海浦东", "上海浦东那套公寓", "Shanghai", "Pudong", "Pudong, Shanghai"),
    "杭州": ("Hangzhou",),
    "广州": ("Guangzhou",),
    "深圳": ("Shenzhen",),
    "南京": ("Nanjing",),
    "塔科马": ("Tacoma",),
    "西安": ("Xi'an", "Xian"),
    "成都": ("Chengdu",),
    "滁州": ("Chuzhou",),
    "滦州": ("Luanzhou",),
    "63公斤": ("63 公斤", "63 kg", "63kg"),
    "65公斤": ("65 公斤", "65 kg", "65kg"),
}

DISTRACTORS = (
    ("去年曾去哈尔滨办事，出差单上的酒店所在城市是哈尔滨。", "哈尔滨"),
    ("The conference venue and travel booking were in Miami.", "Miami"),
    ("我在重庆旅游时登记了民宿地址，当时填的地点就是重庆。", "重庆"),
    ("The weekend vacation and a hotel address were in Phoenix.", "Phoenix"),
)

BASE_DATE = "2026-08-12"
NEW_DATE = "2026-09-12"
ARMS = ("rules", "structured", "semantic_history")


def local_url(url: str) -> str:
    address = urlsplit(url)
    if address.scheme != "http" or address.hostname != "127.0.0.1" or not address.port or address.username:
        raise argparse.ArgumentTypeError("Use an http://127.0.0.1:<port>/v1 model API.")
    return url


def normalize_value(value: str, expected: tuple[str, ...]) -> str:
    tokens = fact_tokens(value)
    for option in expected:
        if any(tokens == fact_tokens(alias) for alias in (option, *ALTERNATE_SPELLINGS.get(option, ()))):
            return option
    return " ".join(tokens)


class MeasuredBackend(OpenAICompatBackend):
    def __init__(self, initial_text: str):
        super().__init__()
        self.initial_text = initial_text
        self.calls: list[dict] = []

    def complete(self, **kwargs):
        start = perf_counter()
        call = {"task": kwargs["task"], "old_source_visible": self.initial_text in kwargs["user"]}
        self.calls.append(call)
        try:
            result = super().complete(**kwargs)
        except Exception as exc:
            call["error"] = type(exc).__name__
            raise
        finally:
            call["seconds"] = round(perf_counter() - start, 6)
        data = result.data
        call.update({
            "tokens": dict(result.usage),
            "returned_atoms": [atom.model_dump(exclude_defaults=True) for atom in getattr(data, "atoms", ())],
            "other_result": (data.model_dump(exclude_defaults=True)
                             if data is not None and not hasattr(data, "atoms") else None),
        })
        return result


def seed(memory: InteractiveMemory, session: Session, value: str, predicate: str = "lives_in") -> None:
    card = {"predicate": predicate, "object": value, "kind": "profile", "date": "",
            "quote": session.turns[0].content, "importance": 0.8}
    grounded, reason = ground_atom(card, contextual_episodes(session)[0])
    if grounded is None:
        raise RuntimeError(f"Synthetic fixture failed grounding: {reason}")
    memory.atoms.apply_atoms_with_stats(session, [grounded])


def evaluate(case: Case, arm: str, args: argparse.Namespace, *, llm: LLMChoice | None = None) -> dict:
    semantic_history = arm == "semantic_history"
    initial = Session(f"seed-{case.name}", BASE_DATE, [Turn("user", case.initial)], "previous-chat")
    followup = Session(f"follow-{case.name}", NEW_DATE, [Turn("user", case.new)], "current-chat")
    backend = MeasuredBackend(case.initial)
    embed = EmbedChoice("openai", args.embed_url, args.embed_model, "local-eval") if semantic_history else EmbedChoice("none")
    policy = {"contrastive_updates": False} if args.disable_adjudication else {}
    with backend, InteractiveMemory(
        llm=llm or LLMChoice("openai", args.llm_model, args.llm_url, "local-eval"),
        embed=embed,
        store_path=":memory:",
        backend=backend,
        fallback=FallbackConfig(enabled=False),
        resilience=ResilienceConfig(llm_timeout_s=args.request_timeout, operation_timeout_s=args.operation_timeout),
        semantic_updates=arm != "rules",
        semantic_update_lookup=semantic_history,
        **policy,
    ) as memory:
        seed(memory, initial, case.value, case.predicate)
        if case.lookup:
            for index, (text, value) in enumerate(DISTRACTORS):
                session = Session(f"distractor-{index}", BASE_DATE, [Turn("user", text)], f"noise-{index}")
                seed(memory, session, value, "visited")
        if semantic_history:
            memory._ensure_index_fresh()
            if memory._ready_index() is None:
                raise RuntimeError("The dense index did not finish warming up.")
        evidence = None
        if case.lookup:
            # Measure evidence recall before the new utterance changes the snapshot.
            # Grounded old context delivered to the model is recorded separately.
            hits = memory._lookup_update_history(case.lookup, followup)
            evidence = any(hit.session_id == initial.session_id for hit in hits)
        started = perf_counter()
        result = memory.ingest_session(followup)
        seconds = round(perf_counter() - started, 6)
        accepted = (case.value, case.expected)

        def values(view: str, as_of: str | None = None) -> set[str]:
            return {normalize_value(card.value, accepted) for card in memory.store.candidate_cards(view, as_of)
                    if card.subject == "user" and canonical_predicate(card.predicate) == case.predicate and card.value
                    and card.assertion_type == "fact" and not card.condition}

        current, history = values("CURRENT"), values("HISTORY")
        expected_history = {case.value, case.expected} if case.action == "change" else {case.expected}
        at_seed = values("AS_OF", BASE_DATE)
        expected_at_seed = case.expected if case.action == "correction" else case.value
        pending_keys = [json.loads(key) for (key,) in memory.store.conn.execute(
            "SELECT update_key FROM pending_inputs WHERE session_id=? AND status='pending' AND update_key<>''",
            (followup.session_id,))]
        exact_pending = None
        if case.pending_value:
            expected_key = ["user", "personal", case.predicate, list(fact_tokens(case.pending_value)),
                            [list(fact_tokens(case.value))]]
            exact_pending = expected_key in pending_keys
        outcome = {
            "case": case.name, "action": case.action, "expected": case.expected,
            "predicate": case.predicate,
            "current": sorted(current), "history": sorted(history), "seconds": seconds,
            "correct": current == {case.expected} and history == expected_history,
            "as_of_initial": sorted(at_seed), "as_of_initial_correct": at_seed == {expected_at_seed},
            "expected_pending_found": exact_pending,
            "incorrect_overwrite": case.action == "hold" and current != {case.value},
            "updates_pending": result.get("updates_pending", 0),
            "extract_status": result.get("extract_status"), "degraded_to": result.get("degraded_to"),
            "evidence_recall": evidence, "model_calls": backend.calls,
            "other_current_facts_from_input": [
                {"predicate": card.predicate, "value": card.value, "subject": card.subject}
                for card in memory.store.candidate_cards("CURRENT")
                if card.session_id == followup.session_id and canonical_predicate(card.predicate) != case.predicate
                and card.assertion_type == "fact" and not card.condition
            ],
        }
    return outcome


def summarize(rows: list[dict]) -> dict:
    times = sorted(row["seconds"] for row in rows)
    hold = [row for row in rows if row["action"] == "hold"]
    updates = [row for row in rows if row["action"] != "hold"]
    needs_evidence = [row for row in rows if row["evidence_recall"] is not None]
    bare = [row for row in rows if row["expected_pending_found"] is not None]
    return {
        "cases_correct": sum(row["correct"] for row in rows), "cases": len(rows),
        "current_history_as_of_correct": sum(row["correct"] and row["as_of_initial_correct"] for row in rows),
        "expected_pending_found": sum(row["expected_pending_found"] for row in bare),
        "expected_pending": len(bare),
        "updates_correct": sum(row["correct"] for row in updates), "updates": len(updates),
        "incorrect_overwrites": sum(row["incorrect_overwrite"] for row in hold), "hold_cases": len(hold),
        "independent_evidence_recall": sum(row["evidence_recall"] for row in needs_evidence),
        "evidence_queries": len(needs_evidence),
        "old_source_seen_in_real_inference": sum(any(call["old_source_visible"] for call in row["model_calls"])
                                                 for row in needs_evidence),
        "p95_seconds": times[math.ceil(0.95 * len(times)) - 1],
        "total_inference_calls": sum(len(row["model_calls"]) for row in rows),
        "failed_inference_calls": sum("error" in call for row in rows for call in row["model_calls"]),
        "local_rule_degradations": sum(row["degraded_to"] == "rules" for row in rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llm-url", type=local_url, required=True)
    parser.add_argument("--embed-url", type=local_url, required=True)
    parser.add_argument("--llm-model", default="qwen3-4b-instruct-2507")
    parser.add_argument("--embed-model", default="qwen3-embedding-4b")
    parser.add_argument("--case", action="append",
                        choices=[case.name for case in (*CASES, *HOLDOUT_CASES, *PROSPECTIVE_CASES,
                                                        *TEMPORAL_CASES, *TRANSFER_CASES)])
    parser.add_argument("--include-holdout", action="store_true")
    parser.add_argument("--include-prospective", action="store_true")
    parser.add_argument("--include-temporal", action="store_true",
                        help="Add four change/correction/bare substitution triplets")
    parser.add_argument("--transfer-only", action="store_true", help="Run the separate six-case generalization check")
    parser.add_argument("--arm", action="append", choices=ARMS)
    parser.add_argument("--disable-adjudication", action="store_true")
    parser.add_argument("--request-timeout", type=float, default=45.0)
    parser.add_argument("--operation-timeout", type=float, default=100.0)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    suite = (
        *CASES,
        *(HOLDOUT_CASES if args.include_holdout or args.case else ()),
        *(PROSPECTIVE_CASES if args.include_prospective or args.case else ()),
        *(TEMPORAL_CASES if args.include_temporal or args.case else ()),
        *(TRANSFER_CASES if args.case else ()),
    )
    if args.transfer_only:
        suite = TRANSFER_CASES
    cases = [case for case in suite if not args.case or case.name in args.case]
    if not cases:
        parser.error("No selected cases belong to this suite.")
    arms = tuple(arm for arm in ARMS if not args.arm or arm in args.arm)
    measured_files = ("src/lmem/llm/client.py", "src/lmem/memory/grounding.py",
                      "src/lmem/memory/schema.py", "src/lmem/memory/sources.py", "src/lmem/memory/store.py",
                      "systems/interactive.py", "systems/prompts.py", "systems/update_review.py", "systems/write.py",
                      "scripts/benchmark_semantic_updates.py")
    result = {"method": "real loopback models; synthetic source text; preseeded records; warmed vector index",
              "models": {"llm": args.llm_model, "embedding": args.embed_model},
              "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                                for name in measured_files if (ROOT / name).is_file()},
              "config": {"request_timeout": args.request_timeout, "operation_timeout": args.operation_timeout,
                         "disable_adjudication": args.disable_adjudication},
              "arms": {arm: [] for arm in arms}}
    for i, case in enumerate(cases):
        # Rotate policy order to spread warm-cache effects across the alternatives.
        offset = i % len(arms)
        for arm in arms[offset:] + arms[:offset]:
            outcome = evaluate(case, arm, args)
            print(f"{case.name:24} {arm:16} {outcome['correct']!s:5} {outcome['seconds']:6.2f}s"
                  f"  {outcome['extract_status']}  {outcome['current']}", flush=True)
            result["arms"][arm].append(outcome)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    result["summary"] = {arm: summarize(rows) for arm, rows in result["arms"].items()}
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
