"""Read the legacy Oracle reader's selected evidence packets.

The original packet is for sensitivity analysis only. Its briefs did not store
value, so unstructured rule cards and clipped fragments retain the empty default.
Only exactly recoverable, grounded model facts enter the second packet.
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections.abc import Iterator
from dataclasses import fields, replace
from pathlib import Path

from lmem.evals.longmemeval import _to_sessions, load_questions
from lmem.memory.facts import fact_text
from lmem.memory.schema import MemoryCard
from lmem.memory.source_copy import SourceCopyGuard
from scripts.benchmark_product_oracle import session_alias

_CARD_FIELDS = {field.name for field in fields(MemoryCard)}


def shared_sessions(rows):
    """Cluster transitively by original session ID or normalized transcript."""
    parent = list(range(len(rows)))
    seen = {}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, row in enumerate(rows):
        histories = row["haystack_sessions"]
        ids = row.get("haystack_session_ids")
        if ids is not None and len(ids) != len(histories):
            raise ValueError("Inconsistent session metadata")
        for j, turns in enumerate(histories):
            text = " ".join(t["role"] + " " + t["content"] for t in turns)
            normalized = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
            keys = [("content", hashlib.sha256(normalized.encode()).hexdigest())] if normalized else []
            if ids is not None and ids[j]:
                keys.append(("id", ids[j]))
            for key in keys:
                parent[find(i)] = find(seen.setdefault(key, i))
    return [find(i) for i in range(len(rows))]


def _decode(card):
    """Invert legacy atom_text without consuming a second boundary inside a quote."""
    if card.kind not in {"atom", "profile"} or not card.predicate:
        return None
    rendered, separator, tail = card.content.partition(' — "')
    if not separator or separator in tail or not tail.endswith('"') or not tail[:-1].strip():
        return None
    atom = dict(predicate=card.predicate, object="", subject=card.subject, scope=card.scope,
                assertion_type=card.assertion_type, condition=card.condition,
                date=card.event_time, time_precision=card.time_precision)
    prefix = card.predicate + ": "
    suffix = fact_text(atom).removeprefix(prefix)
    value = rendered.removeprefix(prefix).removesuffix(suffix)
    atom["object"] = value
    if not value.strip() or fact_text(atom) != rendered or (card.value and card.value != value):
        return None
    return atom, tail[:-1]


def _unique_quote(turns, quote):
    found = False
    for turn in turns:
        pos = turn.content.find(quote)
        if pos >= 0:
            if found or turn.content.find(quote, pos + 1) >= 0:
                return False
            found = True
    return found


def _packet(row, path):
    packet = json.loads(path.read_bytes())
    if (not isinstance(packet, dict) or not isinstance(packet.get("cards"), list)
            or packet.get("question_id", row["question_id"]) != row["question_id"]):
        raise ValueError(f"Missing or mismatched evidence packet in {path}")
    if not isinstance(row.get("haystack_session_ids"), list) or "haystack_sessions" not in row:
        raise ValueError(f"Missing source sessions for {path}")
    sessions = _to_sessions(row)
    sources = {s.session_id: s for s in sessions}
    if len(sources) != len(sessions) or not all(sources):
        raise ValueError(f"Missing or ambiguous session IDs for {path}")
    guards = [SourceCopyGuard(session) for session in sessions]
    original, facts, ids = [], [], set()
    for i, brief in enumerate(packet["cards"], 1):
        if not isinstance(brief, dict) or not brief.get("kind") or not isinstance(brief.get("content"), str):
            raise ValueError(f"Invalid evidence in {path}, card {i}")
        session = sources.get(brief.get("session_id"))
        start, end = brief.get("turn_start"), brief.get("turn_end")
        if (not session or type(start) is not int or type(end) is not int
                or not 0 <= start <= end < len(session.turns)):
            raise ValueError(f"Invalid source range in {path}, card {i}")
        if not brief.get("id") or brief["id"] in ids or brief.get("cite", i) != i:
            raise ValueError(f"Missing, duplicate or misordered card in {path}, card {i}")
        ids.add(brief["id"])
        card = MemoryCard(**{k: v for k, v in brief.items() if k in _CARD_FIELDS})
        card.session_id = session_alias(session.session_id)
        card.observed_at = session.date
        original.append(card)
        decoded = _decode(card)
        if decoded:
            atom, quote = decoded
            card.value = atom["object"]
            if (_unique_quote(session.turns[start:end + 1], quote)
                    and not any(guard.matches(atom) for guard in guards)):
                facts.append(replace(card, content=fact_text(atom)))
    return original, facts


def load_packets(data: Path, run: Path) -> Iterator[tuple[dict, list[MemoryCard], list[MemoryCard]]]:
    """Yield each unchanged dataset row and two evidence lists in citation order."""
    rows = load_questions(data)
    manifest = run / "answer-manifest.json"
    if manifest.is_file():
        meta = json.loads(manifest.read_bytes())
        if meta.get("n") != len(rows) or meta.get("data_sha256") != hashlib.sha256(data.read_bytes()).hexdigest():
            raise ValueError("Dataset does not match the frozen run manifest")
    seen = set()
    for row in rows:
        qid = row.get("question_id")
        if not isinstance(qid, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", qid) or qid in seen:
            raise ValueError("Missing, invalid or duplicate question ID")
        seen.add(qid)
        path = run / "questions" / qid / "answer-evidence.json"
        original, facts = _packet(row, path)
        yield row, original, facts
