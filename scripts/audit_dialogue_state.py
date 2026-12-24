"""Offline diagnostics for dialogue state. Reports counts, never dialogue content.

The two input formats are intentionally separate. The frozen write directories
contain card projections. CrossWOZ contains human labels, and is used only
for measuring properties of the data, never as an input to the writer.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys
import unicodedata
from zipfile import ZipFile

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lmem.memory.schema import UPDATE_PREDICATES, canonical_predicate

CROSSWOZ_ARCHIVES = {
    "b2b717990f6f0a1c98daaf5dc465e61d42f7de69c0d31e88e674275b1f34c94c": "val.json",
    "e57703894995211bba8638f130dc7df81e8992b71f3c05c10022ad23d6ca5310": "test.json",
}


def _normalize(value):
    return "".join(unicodedata.normalize("NFKC", value).casefold().split())


def _constraints(state):
    return {(domain, slot): _normalize(value) for domain, slots in state.items()
            for slot, value in slots.items() if slot != "selectedResults" and _normalize(value)}


def audit_crosswoz(dialogues):
    """Descriptive only. DB queries can depend on the operator's own choices."""
    count = Counter()
    for dialogue in dialogues:
        messages = dialogue["messages"]
        if len(messages) % 2:
            raise ValueError("Unpaired turns")
        before = {}
        history = {"usr": [], "sys": []}
        drops = False
        different = False
        for user, peer in zip(messages[::2], messages[1::2], strict=True):
            if (user["role"], peer["role"]) != ("usr", "sys"):
                raise ValueError("Invalid pair")
            initial = _constraints(peer["sys_state_init"])
            final = _constraints(peer["sys_state"])
            changed = {k: v for k, v in initial.items() if before.get(k) != v}
            count["pairs"] += 1
            count["slots"] += len(initial)
            count["introduced_or_replaced"] += len(changed)
            count["retained"] += len(initial) - len(changed)
            count["replaced"] += len(before.keys() & changed.keys())
            count["cleared"] += len(before.keys() - initial.keys())
            count["no_change"] += before == initial
            count["multiple_domains"] += len({key[0] for key in initial}) > 1
            count["query_differs"] += initial != final
            removed = any(key not in final for key in initial)
            count["query_drops_constraint"] += removed
            drops |= removed
            different |= initial != final
            text = _normalize(user["content"])
            for v in changed.values():
                if v in text:
                    count["current_user_literal"] += 1
                elif any(v in m for m in history["usr"]):
                    count["previous_user"] += 1
                elif any(v in m for m in history["sys"]):
                    count["previous_system_only"] += 1
                else:
                    count["unmatched"] += 1
            history["usr"].append(text)
            history["sys"].append(_normalize(peer["content"]))
            before = initial
        count["dialogues"] += 1
        count["dialogues_with_query_drop"] += drops
        count["dialogues_with_query_delta"] += different
    return dict(count)


def _remember_names(names, acts):
    """A tied last mention blocks older choices. Do not choose by list order."""
    batch = {}
    for act, domain, slot, value in acts:
        if act in {"Inform", "Recommend"} and slot == "名称" and _normalize(value):
            batch.setdefault(domain, set()).add(_normalize(value))
    for domain, values in batch.items():
        names[domain] = next(iter(values)) if len(values) == 1 else None


def select_probe(dialogues):
    """CrossWOZ Select supplies the two domains, never the location's name.

    Input is an oracle sequence of dialogue acts, not model extraction.
    Store only names from *completed* turns. Score against the next initial
    query, never the operator's relaxed query or its selected results.
    """
    counts = Counter()
    transitions = Counter()
    for dialogue in dialogues:
        user_only, either = {}, {}
        messages = dialogue["messages"]
        for user, peer in zip(messages[::2], messages[1::2], strict=True):
            if (user["role"], peer["role"]) != ("usr", "sys"):
                raise ValueError("Invalid pair")
            for act, domain, slot, source in user["dialog_act"]:
                if act != "Select":
                    continue
                if slot != "源领域":
                    raise ValueError("Unknown Select format")
                pair = (user_only.get(source), either.get(source))
                counts["select"] += 1
                target = _normalize(peer["sys_state_init"].get(domain, {}).get("周边" + source, ""))
                if not target:
                    counts["no_target"] += 1
                    continue
                counts["labeled"] += 1
                outcomes = ["absent" if not x else "match" if x == target else "different" for x in pair]
                transitions["/".join(outcomes)] += 1
            _remember_names(user_only, user["dialog_act"])
            _remember_names(either, user["dialog_act"])
            _remember_names(either, peer["dialog_act"])
    return {**counts, "user_to_both": dict(transitions)}


def crosswoz(path):
    raw = path.read_bytes()
    member = CROSSWOZ_ARCHIVES.get(hashlib.sha256(raw).hexdigest())
    if not member:
        raise ValueError("Unrecognized CrossWOZ archive")
    with ZipFile(BytesIO(raw)) as source:
        dialogues = json.loads(source.read(member)).values()
        return {"split": member, **audit_crosswoz(dialogues), "selection": select_probe(dialogues)}


def _snapshots(folder):
    pins = json.loads((folder / "complete.json").read_bytes())
    if not isinstance(pins, list) or not pins:
        raise ValueError("Expected a nonempty list of snapshot checksums")
    for index, expected in enumerate(pins, 1):
        raw = (folder / f"{index}.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch at session {index}")
        packet = json.loads(raw)
        cards = packet["cards"]
        if not isinstance(cards, list) or len({row["id"] for row in cards}) != len(cards):
            raise ValueError("Invalid card list or duplicate identifier")
        yield cards


def _in_scope(card):
    # A necessary filter for load_prior_states. It does not guarantee a
    # unique active value, a surviving quotation, or an actual update.
    return (card["subject"] == "user" and card["scope"] == "personal"
            and card["assertion_type"] == "fact" and not card["condition"]
            and bool(card["value"]) and canonical_predicate(card["predicate"]) in UPDATE_PREDICATES)


def audit_snapshots(sessions: Path):
    """Count final cards per dialogue and distinct links at *all* session ends."""
    counts = Counter()
    for folder in sorted(sessions.iterdir()):
        if not folder.is_dir():
            continue
        cards = []
        links = set()
        seen = set()
        for cards in _snapshots(folder):
            counts["sessions"] += 1
            for card in cards:
                seen.add(card["id"])
                for key in ("superseded_by", "corrected_by", "valid_to"):
                    if card[key]:
                        links.add((card["id"], key, card[key]))
        counts["dialogues"] += 1
        counts["distinct_cards"] += len(seen)
        counts["final_cards"] += len(cards)
        counts["final_in_scope"] += sum(_in_scope(c) for c in cards)
        counts["final_frames"] += sum(bool(c["event"]) for c in cards)
        counts["final_frames_with_arguments"] += sum(
            bool(c["event"] and c["event"]["arguments"]) for c in cards)
        for key in ("superseded_by", "corrected_by", "valid_to"):
            counts[key] += sum(field == key for _, field, _ in links)
    if not counts["dialogues"]:
        raise ValueError("No completed dialogues")
    return dict(counts)


def _check_empty_sources(memory):
    conn = memory.store.conn
    if (conn.execute("SELECT 1 FROM source_messages WHERE content<>''").fetchone()
            or conn.execute("SELECT 1 FROM pending_inputs WHERE quote<>''").fetchone()):
        raise ValueError("Unexpected original text")


def control(scenario, retention):
    """Run a scripted two-session update through the product, with no model traffic."""
    from lmem.llm.client import Completion, MockBackend
    from lmem.memory.grounding import contextual_episodes
    from lmem.memory.schema import Session, Turn
    from lmem.runtime import FallbackConfig
    from systems.interactive import EmbedChoice, InteractiveMemory, LLMChoice
    from systems.prompts import evidence_lines
    from systems.update_review import load_prior_states

    project = scenario.startswith("project_")
    predicate, old, new = ("project_time", "八点", "十点") if project else ("job", "园艺师", "测绘师")
    initial = "晨光计划例会定在八点。" if project else "我目前的职业是园艺师。"
    update, intent, named = SCENARIOS[scenario]
    first = Session("old", "2026-02-04", [Turn("user", initial)], "first")
    second = Session("new", "2026-02-11", [Turn("user", update)], "first" if project else "second")
    tasks = []

    class Replay(MockBackend):
        def complete(self, *, task, schema, user="", **kwargs):
            tasks.append(task)
            if task == "extract":
                starting = update not in user
                text = initial if starting else update
                atom = dict(kind="event" if project else "profile", predicate=predicate,
                            object=old if starting else new, scope="project:晨光" if project else "personal",
                            subject="user", quote=text, date="", importance=0.8, intent_quote=text,
                            update_intent="statement" if starting else intent,
                            previous_value=old if named and not starting else "")
                # Supply old evidence only if it really appeared in the repeat request.
                if not starting and scenario == "implicit" and initial in user:
                    sid = contextual_episodes(first)[0].spans[0].source_id
                    atom.update(previous_source_id=sid,
                                supporting_quotes=[dict(source_id=sid, quote=initial)])
                data = {"atoms": [] if not starting and scenario == "missed" else [atom]}
            elif task == "adjudicate_update":
                event = "life_change" if intent == "change" else "report_error"
                data = {"decisions": [dict(field=1, turn=1, value_now=new, event=event, evidence=update)]}
            elif task == "read_update_timeline":
                data = dict(past_answer="", today_answer=new, past_evidence="")
            else:
                raise ValueError("Unexpected backend task")
            return Completion(data=schema.model_validate(data))

    # The product disables its semantic update path for protocol="mock".
    # Inject a local scripted backend at the ordinary protocol boundary.
    choice = LLMChoice("openai", "replay", "http://127.0.0.1:1/v1", "dummy")
    with InteractiveMemory(choice, EmbedChoice("none"), ":memory:", backend=Replay(),
                           source_retention_minutes=retention, source_recall=False,
                           source_excerpts=False, fallback=FallbackConfig(enabled=False)) as memory:
        def ingest(session):
            result = memory.ingest_session(session)
            if result["extract_status"] not in ("ok", "valid_empty"):
                raise ValueError("The scripted extraction failed")
            if retention == 0:
                _check_empty_sources(memory)

        ingest(first)
        priors = load_prior_states(memory.store, memory.sources, second)
        ingest(second)
        current = {c.value for c in memory.store.active_at(second.date)}
        cards = memory.store.all_cards()
        # Two histories can share the same active values and still convey
        # different evidence. Compare the reader's lines, excluding raw text.
        lines = evidence_lines(cards, mark_superseded=True)
        lines = [("[旧报告已被更正] " if c.corrected_by else "") + line
                 for c, line in zip(cards, lines, strict=True)]
        digest = hashlib.sha256(json.dumps(lines, ensure_ascii=False).encode()).hexdigest()
        pending = memory.store.conn.execute(
            "SELECT COUNT(*) FROM pending_inputs WHERE status='pending'").fetchone()[0]
        return {"priors": len(priors), "calls": len(tasks), "pending": pending,
                "evidence_lines": len(lines), "evidence_sha256": digest,
                "old_active": old in current, "new_active": new in current,
                "corrected": sum(bool(c.corrected_by) for c in cards),
                "superseded": sum(bool(c.superseded_by) for c in cards)}


def reply_control():
    """Check what the copy filter actually discards, using an offline writer."""
    from lmem.llm.client import Completion, MockBackend
    from lmem.memory.schema import Session, Turn
    from lmem.runtime import FallbackConfig
    from systems.interactive import EmbedChoice, InteractiveMemory, LLMChoice

    session = Session("room", "2026-03-08", [
        Turn("user", "请比较两个活动厅的容量。"),
        Turn("assistant", "山茶厅最多坐四十人，木兰厅最多坐八十人。"),
    ], "workshop")

    class Answer(MockBackend):
        def __init__(self, items):
            super().__init__()
            self.items = items

        def complete(self, *, task, schema, **kwargs):
            if task != "extract":
                raise ValueError("Unexpected model task")
            row = dict(turn=1, topic="活动厅容量", items=self.items, quote="山茶厅")
            return Completion(data=schema.model_validate({"atoms": [], "replies": [row]}))

    result = {}
    choice = LLMChoice("openai", "replay", "http://127.0.0.1:1/v1", "dummy")
    for tag, items in [
        ("near_copy", ["山茶厅 — 最多坐四十人", "木兰厅 — 最多坐八十人"]),
        ("fields", ["山茶厅 — 上限四十人", "木兰厅 — 上限八十人"]),
    ]:
        with InteractiveMemory(choice, EmbedChoice("none"), ":memory:", backend=Answer(items),
                               source_retention_minutes=0, source_recall=False, source_excerpts=False,
                               fallback=FallbackConfig(enabled=False)) as memory:
            status = memory.ingest_session(session)
            if status["extract_status"] != "ok":
                raise ValueError("Invalid extraction")
            _check_empty_sources(memory)
            result[tag] = {k: status[k] for k in (
                "atoms_extracted", "atoms_skipped_source_copy", "cards_added")}
    return result


SCENARIOS = {
    "implicit": ("之前把职业说错了，我一直都是测绘师。", "correction", False),
    "explicit": ("职业不是园艺师，上次说错了，其实一直是测绘师。", "correction", True),
    "change": ("我正式转行了，现在是测绘师。", "change", False),
    "missed": ("之前把职业说错了，我一直都是测绘师。", "statement", False),
    "project_change": ("晨光计划例会从八点改到十点。", "change", True),
    "project_correction": ("上次晨光计划例会说成八点，实际是十点。", "correction", True),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--crosswoz", type=Path, help="Pinned CrossWOZ val.json.zip or test.json.zip")
    source.add_argument("--sessions", type=Path, help="A frozen write/sessions directory")
    source.add_argument("--control", action="store_true", help="Replay scripted extractions offline")
    args = parser.parse_args()
    if args.control:
        result = {case: {minutes: control(case, minutes) for minutes in (0, 30)} for case in SCENARIOS}
        result["assistant_copy"] = reply_control()
    else:
        result = crosswoz(args.crosswoz) if args.crosswoz else audit_snapshots(args.sessions)
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
