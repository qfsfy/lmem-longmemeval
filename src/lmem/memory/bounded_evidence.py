"""Query-ranked quotations with dated provenance and optional quote-grounded semantic annotations."""

from __future__ import annotations
from collections import Counter, defaultdict
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
import math
import re
import unicodedata

from .excerpts import _ranges, _STOP as STOP
from .input_pipeline import estimate_tokens
from .schema import Session
from .store import _BM25
from .timebase import normalize_day_strict

EXTRA_STOP = set(
    "previous conversation information mentioned remind tell please would could wanted back know remember going follow about some any actually earlier based regarding specifically provide wondering thing things before should using did made said just current finally every recent recently".split()
)
QUANTITY = re.compile(
    r"\b(how (many|much|long|often|far)|total|number|count|cost|price|paid|spend|spent|duration|days|minutes|age|difference)\b|多少|多久|几天|总共",
    re.I,
)
COMBINE = re.compile(
    r"\b(total|across|both|combined|previously|first|before|between|different|initially|change|each)\b|how (?:many|much|long)|一共|以前|分别|变化|最初",
    re.I,
)
ASSISTANT = re.compile(
    r"\b(your (?:suggest|advice|recommend)|you (?:recommend|suggest|mention|offer|give|list|previously|tell|told|provided)|the (?:resource|list|company|store|website|objective)s? (?:you|we))|你.*(?:推荐|建议|告诉|列过)",
    re.I,
)
NUM = re.compile(
    r"\d|\b(one|two|three|four|five|six|seven|eight|nine|ten|half|dozen|hundred)\b",
    re.I,
)
WORDS = re.compile(r"[a-zA-Z]+|\d+(?:\.\d+)?|[^\W\d_][^\x00-\x7f]?", re.U)


def _canonical(value):
    return "".join(
        ch for ch in unicodedata.normalize("NFKC", value).casefold() if ch.isalnum()
    )


def _terms(value):
    result = []
    for word in WORDS.findall(value.casefold()):
        if word in STOP or word in EXTRA_STOP:
            continue
        result.append(word)
        if len(word) > 5:
            for suffix in ("ing", "ies", "ed", "es", "s"):
                if word.endswith(suffix):
                    stem = word[: -len(suffix)] + ("y" if suffix == "ies" else "")
                    result.append(stem)
                    if suffix in ("ed", "ing"):
                        result.append(stem + "e")
                    break
    return " ".join(result)


@dataclass
class Passage:
    session: int
    turn: int
    role: str
    day: str
    start: int
    end: int
    quote: str
    atom: dict | None = None
    learned_terms: list = field(default_factory=list)

    def view(self, index):
        atom = (self.atom or {}).get("display", "")
        text = f"{atom} | {self.quote}" if atom else self.quote
        return f"[{index}] {self.day} S{self.session + 1} {self.role}: {text}"


def _build_documents(history, cached):
    documents = []
    if len(cached) != len(history):
        raise ValueError("Cached session count mismatch")
    counts = Counter()
    for sid, ((day, turns), atoms) in enumerate(zip(history, cached, strict=True)):
        by_turn = defaultdict(list)
        for turn, (role, text) in enumerate(turns):
            for start, end in _ranges(text):
                candidate = Passage(sid, turn, role, day, start, end, text[start:end])
                documents.append(candidate)
                by_turn[turn].append(candidate)
        for n, raw in enumerate(atoms):
            counts["cache_atoms"] += 1
            quote = str(raw.get("quote", "")).strip().strip("“”").strip()
            pred, obj = (
                str(raw.get("predicate", "")).strip(),
                str(raw.get("object", "")).strip(),
            )
            if not (6 <= len(quote) <= 400 and pred and obj):
                continue
            matches = [
                (t, text.lower().find(quote.lower()))
                for t, (_, text) in enumerate(turns)
                if quote.lower() in text.lower()
            ]
            if len(matches) != 1:
                continue
            t, start = matches[0]
            role, text = turns[t]
            if start < 0 or text[start : start + len(quote)].lower() != quote.lower():
                continue
            loc = text[start : start + len(quote)]
            counts["exact_unique_turn_atoms"] += 1
            # Only print a relation label with a literal value supported inside this exact quote.
            # Paraphrased values and ungrounded model event dates are never presented as independent facts.
            display = ""
            if (
                2 <= len(obj) <= 100
                and obj.casefold() in loc.casefold()
                and re.fullmatch(r"[\w -]{1,50}", pred)
                and len(pred.split()) <= 5
            ):
                display = f"{pred.replace('_', ' ')}: {obj}"
            searchable = pred.replace("_", " ") + " " + obj[:180]
            for window in by_turn[t]:
                if max(start, window.start) < min(start + len(loc), window.end):
                    window.learned_terms.append(searchable)
            # Keep the full sentence containing the quote when it fits, preserving subject and qualifiers.
            left = max(text.rfind(x, 0, start) for x in (". ", "! ", "? ", "\n"))
            left = (
                left + (1 if left >= 0 and text[left] == "\n" else 2)
                if left >= 0
                else 0
            )
            rights = [
                p
                for p in (
                    text.find(x, start + len(loc)) for x in (". ", "! ", "? ", "\n")
                )
                if p >= 0
            ]
            right = min(rights) + 1 if rights else len(text)
            if right - left > 395:
                left, right = start, start + len(loc)
            candidate = Passage(
                sid,
                t,
                role,
                day,
                left,
                right,
                text[left:right],
                {
                    "index": n,
                    "ground_start": start,
                    "ground_end": start + len(loc),
                    "display": display,
                },
                [searchable],
            )
            documents.append(candidate)
    return documents, counts


def normalized_probes(query: str, variants: Sequence[str]) -> list[str]:
    """Keep up to three unique, short lexical probes for retrieval only."""
    if isinstance(variants, str):
        raise TypeError("Pass a sequence of strings for query_variants")
    seen = {_terms(query)}
    probes = []
    for value in variants:
        if not isinstance(value, str):
            continue
        text = " ".join(value.split())[:240]
        terms = _terms(text)
        if terms and terms not in seen:
            probes.append(text)
            seen.add(terms)
        if len(probes) == 3:
            break
    return probes


def _rank(documents, query, probes):
    index = _BM25()
    index.rebuild(
        [
            (str(i), _terms(p.quote + " " + " ".join(p.learned_terms)))
            for i, p in enumerate(documents)
        ]
    )
    lexical = index.search(_terms(query), len(documents))
    scale = lexical[0][1] if lexical else 1.0
    direct = {int(i): s / scale for i, s in lexical}
    if probes:
        probe_hits = [index.search(_terms(probe), len(documents)) for probe in probes]
        active = [hits for hits in probe_hits if hits]
        if active:
            # Each rank list has a normalized top score of one, with steep decay in the tail.
            # 45% original BM25 + 25% original reciprocal rank leaves 30% shared by all probes.
            fused = defaultdict(float, {i: 0.45 * score for i, score in direct.items()})
            for position, (key, _) in enumerate(lexical, 1):
                fused[int(key)] += 0.25 * 17 / (16 + position)
            for hits in active:
                for position, (key, _) in enumerate(hits, 1):
                    fused[int(key)] += 0.30 * 17 / ((16 + position) * len(active))
            direct = dict(fused)
    turn_best = defaultdict(float)
    for i, score in direct.items():
        p = documents[i]
        key = (p.session, p.turn)
        turn_best[key] = max(turn_best[key], score)
    assistant, quantity, aggregate = (
        bool(ASSISTANT.search(query)),
        bool(QUANTITY.search(query)),
        bool(COMBINE.search(query)),
    )
    prefer = "assistant" if assistant else "user"
    scored = []
    for i, p in enumerate(documents):
        own = direct.get(i, 0)
        close = max(turn_best[p.session, p.turn - 1], turn_best[p.session, p.turn + 1])
        related = turn_best[p.session, p.turn]
        score = max(
            own, 0.39 * close * (0.72 if p.start else 1), 0.28 * related
        ) + 0.13 * min(own, close)
        if not score:
            if direct:
                continue
            # Cold lexical query: keep a small diverse set of salient retained facts, without label-dependent selection.
            score = 0.10 if p.atom else 0.065
        score *= 1.49 if p.role == prefer else 1.0
        score *= 1.16 if quantity and NUM.search(p.quote) else 1.0
        score *= 1.09 if p.atom and own else 1.0
        scored.append((score, i))
    return sorted(scored, reverse=True)[: (len(scored) if direct else 30)], aggregate


def _format_packet(picks, question_day):
    if not picks:
        return ""
    ordered = sorted(picks, key=lambda p: (p.day, p.session, p.turn, p.start, p.end))
    timeline = []
    for day in sorted({p.day for p in ordered}):
        delta = (date.fromisoformat(question_day) - date.fromisoformat(day)).days
        timeline.append(f"{day} ({delta} days before question)")
    return (
        "Recorded dates: "
        + "; ".join(timeline)
        + "\n"
        + "\n".join(p.view(i) for i, p in enumerate(ordered, 1))
    )


def _choose(documents, query, question_day, history, budget, probes):
    ranked, aggregate = _rank(documents, query, probes)
    by_turn = defaultdict(list)
    per_turn = Counter()
    per_session = Counter()
    used = Counter()
    sizes = {s: sum(len(t) for _, t in turns) for s, (_, turns) in enumerate(history)}
    picks = []
    chars = 0
    while ranked and len(picks) < 32:
        pos = max(
            range(len(ranked)),
            key=lambda j: (
                ranked[j][0]
                / (
                    1
                    + (0.27 if aggregate else 0.12)
                    * per_session[documents[ranked[j][1]].session]
                    + 0.54
                    * per_turn[
                        documents[ranked[j][1]].session, documents[ranked[j][1]].turn
                    ]
                )
            ),
        )
        _, i = ranked.pop(pos)
        p = documents[i]
        key = (p.session, p.turn)
        if p.day > question_day or per_turn[key] >= 3 or not p.quote.strip():
            continue
        if any(
            max(0, min(b, p.end) - max(a, p.start)) > 0.35 * min(b - a, p.end - p.start)
            for a, b in by_turn[key]
        ):
            continue
        # This also bounds raw exposure when a question's Oracle history has only one or two short turns.
        if used[p.session] + len(p.quote) > math.floor(0.68 * sizes[p.session]):
            continue
        line_cost = estimate_tokens(p.view(len(picks) + 1) + "\n")
        if chars + line_cost > budget:
            continue
        picks.append(p)
        chars += line_cost
        per_turn[key] += 1
        per_session[p.session] += 1
        used[p.session] += len(p.quote)
        by_turn[key].append((p.start, p.end))
    while picks:
        rendered = _format_packet(picks, question_day)
        normalized = _canonical(query + "\n" + question_day + "\n" + rendered)
        full = [
            s
            for s, (_, turns) in enumerate(history)
            if any(_canonical(t) for _, t in turns)
            and all(_canonical(t) in normalized for _, t in turns if _canonical(t))
        ]
        if not full and estimate_tokens(rendered) <= budget:
            break
        if full:
            # Remove the lowest-ranked quotation for the reconstructed session, even across different rows.
            idx = next(
                (j for j in reversed(range(len(picks))) if picks[j].session in full),
                len(picks) - 1,
            )
        else:
            idx = len(picks) - 1
        picks.pop(idx)
    return sorted(picks, key=lambda p: (p.day, p.session, p.turn, p.start, p.end))


@dataclass
class BoundedEvidence:
    evidence: str
    estimated_tokens: int
    entries: list[Passage]
    atom_stats: dict[str, int]


def build_bounded_evidence(
    sources: Sequence[Session],
    question: str,
    as_of: str,
    *,
    grounded_atoms: Mapping[str, Sequence[dict]] | None = None,
    excluded_session_ids: Collection[str] = (),
    budget: int = 3600,
    query_variants: Sequence[str] = (),
) -> BoundedEvidence:
    """Rank an authorized snapshot of source sessions; return source-index/turn/offset provenance.

    Pass the currently readable source revisions. A caller may also pass revoked session IDs.
    Future and excluded source text is removed before building the ranking index. Optional
    per-session atom records use predicate/object/quote; their quotes must match an actual
    turn to contribute, and an object can be displayed only if present in that exact quote.
    No session IDs are rendered. Numeric S aliases in the evidence refer to input positions.
    Optional query variants affect lexical ranking only. All role, quantity and time intent
    and the whole-session guard use the original question. Probe text is never evidence.
    """
    day = normalize_day_strict(as_of)
    if (
        not day
        or not isinstance(question, str)
        or not question.strip()
        or not isinstance(budget, int)
        or budget < 1
    ):
        raise ValueError(
            "A question, valid as-of day and positive token budget are required"
        )
    seen = set()
    excluded = set(excluded_session_ids)
    history, atoms = [], []
    for source in sources:
        if source.session_id in seen:
            raise ValueError("Supply one authorized current revision per session ID")
        seen.add(source.session_id)
        recorded = normalize_day_strict(source.date)
        if not recorded:
            raise ValueError("Each source needs a valid observation day")
        visible = source.session_id not in excluded and recorded <= day
        turns = (
            [
                (t.role, t.content if t.role in ("user", "assistant") else "")
                for t in source.turns
            ]
            if visible
            else []
        )
        history.append((recorded, turns))
        atoms.append(
            (grounded_atoms or {}).get(source.session_id, ()) if visible else []
        )
    documents, stats = _build_documents(history, atoms)
    picks = _choose(
        documents,
        question,
        day,
        history,
        budget,
        normalized_probes(question, query_variants),
    )
    rendered = _format_packet(picks, day)
    return BoundedEvidence(rendered, estimate_tokens(rendered), picks, dict(stats))
