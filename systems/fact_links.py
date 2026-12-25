"""Optional, read-only evidence paths over a single visibility projection.

A session is a container, not a relation. Only an explicit reference to an
earlier discussion licenses that join. A field join requires a named role
in the question and an unambiguous edge to another event's focus.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
import re
import unicodedata

from lmem.memory.schema import MemoryCard
from lmem.memory.zh_spans import identifier_cuts


@dataclass
class LinkedCard(MemoryCard):
    """Prompt-only session number. IDs, stored rows and citation briefs stay intact."""
    dialogue: int = 0


@dataclass
class Selection:
    kind: str
    cards: list[MemoryCard]


def _selection(kind, ordered, limit):
    if len(ordered) > limit:
        return None
    groups = {}
    views = []
    for card in ordered:
        number = groups.setdefault(card.session_id, len(groups) + 1)
        data = {f.name: getattr(card, f.name) for f in fields(MemoryCard)}
        views.append(LinkedCard(**data, dialogue=number))
    return Selection(kind, views)


_HAN = re.compile(r"[\u3400-\u9fff]")
_WORD = re.compile(r"[a-z0-9]+(?:[-._][a-z0-9]+)*|[\u3400-\u9fff]+")
_QUESTION_EN = re.compile(r"^(?:what|who|how|where|when|which|why|has|have|is|are|was|were|did|do|does|"
                          r"can|could|would|should|please|tell|show|give|list|recall)\b", re.ASCII)
# The edge must end at a word boundary in the question, not inside another
# object ("河湾" in "河湾东站") or an identifier ("AB" in "AB-12").
_LEFT = re.compile(r"(?:^|[^\w]|关于|有关|说到|说起|提及|谈及|聊起|聊到|谈到|提到|提起|"
                   r"说过|谈过|提过|聊过|讲过|讲到|介绍|讨论|咨询|推荐|分享|"
                   r"和|跟|与|以及|在|把|的|问|对|查|想起)$")
_RIGHT = re.compile(r"^(?:$|[^\w]|的|时|那|这|和|同|与|以及|一起|当时|之前|之后|期间|还有)")
_SPEECH = re.compile(r"聊|谈|讨论|咨询|说|提到|提过|提起|提及|讲|介绍|交流|对话|分享|问过|推荐")
_CONTEXT = re.compile(
    r"(?:那|这|同)[几一两二三\d]?(?:次|回|场|段|天)|一起|一并|当时|顺便|同时|"
    r"时(?=[，,。 ]|还|又|我|你)|期间"
)
_PLURAL = re.compile(r"[两二三几2-9](?:次|场|段|回)|各次|分别|不同(?:的)?对话")
_DISCOURSE = frozenset("对话 交流 当时 那时 那天 提到 提过 讲过 说过 建议 告诉 "
                       "这次 一起 那次 是什 什么 分别 我的 你的 之前".split())
_QUESTION = re.compile(r"询问|追问|打听|问及|是否|[?？]|^(?:asks?|requests?|inquires?|seeks?)_", re.I)
_UNSAFE = re.compile(r"假如|假设|如果|要是|并非|不是|不再|未曾|没有|从未|更正|原先|此前|曾任")
# Neither a numeric value nor a relative time is an entity identifier.
_NON_NAME = re.compile(
    r"(?:[\d.]+(?:分钟|小时|天|年|月|日|元|米|岁|个|分|美元|公斤|次|kg|gb|usd|%|万|亿)?"
    r"|[昨今明前后]天|[上这下本]周.|未知|无|暂定|计划|待定|其他|自己|我们|他们|你们)"
)


def _norm(text):
    return unicodedata.normalize("NFKC", text).casefold().strip()


def chinese_request(question):
    """Do not switch an English question merely because it names a Chinese entity."""
    if not question.strip() or len(question) > 512:
        return False
    clause = _norm(question.strip().splitlines()[-1]).lstrip("\"'“‘")
    return (not _QUESTION_EN.match(clause) and len(_HAN.findall(clause)) >= 3
            and len(_HAN.findall(clause)) > len(re.findall("[a-z]+", clause)))


def _name(text):
    word = _norm(text)
    if (2 <= len(word) <= 48 and any(ch.isalpha() for ch in word)
            and not _NON_NAME.fullmatch(word) and not _UNSAFE.search(word)
            and re.fullmatch(r"[\w·&(). ‐‑-]+", word)):
        return word
    return ""


def _position(word, text, cuts):
    if not word:
        return None
    start = text.find(word)
    while start >= 0:
        end = start + len(word)
        if (start not in cuts and end not in cuts
                and _LEFT.search(text[:start]) and _RIGHT.match(text[end:])):
            return start
        start = text.find(word, start + 1)
    return None


def _visible(card):
    # Only already-rendered structured facts. No ambient text, archived
    # sentences, supplementary detail cards or stale pre-projection fields.
    if (not card.session_id or card.kind not in {"note", "fact", "atom"}
            or card.forgotten or card.forgotten_at or card.valid_to
            or card.superseded_by or card.corrected_by
            or card.is_reply_detail or not card.value or card.value not in card.content
            or card.assertion_type not in {"fact", "assistant_statement"}):
        return False
    if card.event:
        return card.event.render() == card.value
    # Preferences and opinions frequently carry the user's later confirmation.
    # They can supply context, but are never parsed as events or used as edges.
    return ((card.kind in {"fact", "atom"} and card.atom_kind and card.predicate
             and card.content.startswith(f"{card.predicate}: {card.value}"))
            or (card.predicate == "assistant_detail" and card.is_assistant_statement))


def _names(card):
    frame = card.event
    if frame:
        yield frame.focus
        for arg in frame.arguments:
            yield arg.value
        for item in frame.items:
            if item:
                yield item.partition(" — ")[0].partition(" / ")[0]


def _terms(text):
    """Consecutive Han pairs and complete Latin identifiers, not fragments."""
    terms = set()
    for part in _WORD.findall(_norm(text)):
        if _HAN.match(part):
            terms.update(part[i:i+2] for i in range(len(part) - 1))
        elif len(part) > 1 and not part.isdigit():
            terms.add(part)
    return terms


def _role_terms(card):
    frame = card.event
    if not frame:
        return _terms(card.value.partition(" · ")[0])
    return _terms(" ".join([frame.focus, *(a.role for a in frame.arguments)]))


def _speaker(text):
    # A tie-break, never a licence to turn a request into an answer.
    match = re.search(r"(?<![和跟与])(你|我)(?:之前|当时|曾经|还|分别)?(?:建议|说|讲|提|推荐|给|聊|介绍|告诉|答|选)", text)
    if match:
        return match[1] == "你"
    return None


def _anchors(prefix, ranked, pool, speaker):
    """Seed from retrieved titles. Check uniqueness outside the RRF window too."""
    cuts = identifier_cuts(prefix)
    found = {}
    for card in sorted(ranked, key=lambda c: (c.is_assistant_statement != speaker, c.turn_start)):
        for raw in _names(card):
            name = _name(raw)
            pos = _position(name, prefix, cuts)
            if pos is not None:
                found.setdefault((pos, name), card)
    if not found or len(found) > 2:
        return []
    matches = sorted(found.items())
    if len(matches) == 2 and matches[0][0][0] + len(matches[0][0][1]) > matches[1][0][0]:
        return []
    if len(matches) == 1 and _PLURAL.search(prefix[matches[0][0][0]:]):
        return []
    if len(matches) != len({card.session_id for _, card in matches}):
        return []
    for (_, name), card in matches:
        if any(other.session_id != card.session_id and name in _norm(other.value)
               for other in pool):
            return []
    return [card for _, card in matches]


def _companions(root, pool, target, ranks, speaker):
    """Fetch target-bearing facts in the same exchange, including RRF misses."""
    same = [c for c in pool if c.session_id == root.session_id and c.id != root.id]

    # Cover different parts of the request before repeating one. A question
    # mentioning a slot is weaker than a fact with that slot filled.
    hits = {}
    for c in same:
        terms = target & _terms(c.value)
        if not terms:
            continue
        weight = len(terms) + len(terms & _role_terms(c))
        weight += 2 * int(c.is_assistant_statement == speaker)
        weight -= 3 * int(bool(_QUESTION.search(c.predicate) or _QUESTION.search(c.value)))
        hits[c.id] = (terms, weight, -ranks.get(c.id, len(ranks)), c)
    ranked = []
    covered = set()
    while hits and len(ranked) < 5:
        terms, _, _, chosen = max(hits.values(), key=lambda x: (len(x[0] - covered), x[1], x[2]))
        ranked.append(chosen)
        covered.update(terms)
        del hits[chosen.id]
    if not ranked:
        return []
    # A question may carry the category and the next reply only its value.
    # Include the other side of that exchange, never arbitrary adjacent turns.
    near = [c for c in same if any(
        (c.turn_start == hit.turn_end + 1 and c.is_assistant_statement
         and not hit.is_assistant_statement)
        or (hit.turn_start == c.turn_end + 1 and not c.is_assistant_statement
            and hit.is_assistant_statement)
        for hit in ranked[:2])]
    unique = {c.id: c for c in [*ranked[:3], *near, *ranked[3:]]}
    return list(unique.values())


def _episode(text, ranked, pool, limit):
    if not _SPEECH.search(text):
        return None
    for cue in _CONTEXT.finditer(text):
        prefix = text[:cue.end()]
        after = text[cue.end():]
        anchor_role = _speaker(prefix)
        roots = _anchors(prefix, ranked, pool, anchor_role)
        if not roots:
            continue
        speaker = _speaker(after)
        if speaker is None:
            speaker = anchor_role
        target = _terms(after) - _DISCOURSE
        ranks = {c.id: i for i, c in enumerate(ranked)}
        width = min(6, limit // len(roots), 8 // len(roots))
        if not target or width < 2:
            return None
        cards = []
        for root in roots:
            support = _companions(root, pool, target, ranks, speaker)
            if not support:
                return None
            cards.extend([root, *support[:width - 1]])
        return _selection("episode", cards, limit)
    return None


def _report(card):
    return (card.event and card.event.arguments and not card.is_assistant_statement
            and card.assertion_type == "fact" and card.subject != "assistant"
            and not card.condition and not _UNSAFE.search(card.value))


def _relation(text, ranked, pool, limit):
    """A --requested role--> B --requested attribute--> ?. Never infer identity
    from co-occurrence, substrings of argument values, or embedding similarity.
    """
    reports = [card for card in pool if _report(card)]
    seeds = {card.id for card in ranked}
    cuts = identifier_cuts(text)
    edges = []
    for root in reports:
        name = _name(root.event.focus)
        pos = _position(name, text, cuts)
        if pos is None:
            continue
        after = text[pos + len(name):].lstrip("的 ")
        for arg in root.event.arguments:
            role = _norm(arg.role)
            if len(role) > 1 and after.startswith(role):
                edges.append((root, _name(arg.value), after[len(role):]))
    if len(edges) != 1:
        return None
    root, key, remainder = edges[0]
    if root.id not in seeds or not key or key == _norm(root.event.focus):
        return None
    target = _terms(remainder)
    matches = [card for card in reports if _norm(card.event.focus) == key
               and any(target & _terms(arg.role) for arg in card.event.arguments)]
    if len(matches) != 1:
        return None
    other = matches[0]
    if other.scope != root.scope or other.subject != root.subject:
        return None
    return _selection("relation", [root, other], limit)


def select_linked(question, ranked, pool, *, limit):
    """Return a bounded plan or leave ordinary retrieval completely untouched."""
    if limit < 2 or not ranked or not chinese_request(question):
        return None
    text = _norm(question)
    if _UNSAFE.search(text):
        return None
    visible = {c.id: c for c in pool if _visible(c)}
    seeds = [visible[c.id] for c in ranked if c.id in visible]
    if not seeds:
        return None
    cards = list(visible.values())
    return _episode(text, seeds, cards, limit) or _relation(text, seeds, cards, limit)
