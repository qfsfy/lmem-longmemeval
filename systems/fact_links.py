"""Optional, read-only evidence paths over a single visibility projection.

A session is a container, not a relation. Only an explicit reference to an
earlier discussion licenses that join. A field join requires a named role
in the question and an unambiguous edge to another event's focus.
"""
from __future__ import annotations

from dataclasses import dataclass, fields, replace
import re
import unicodedata

from lmem.memory.events import EventFrame
from lmem.memory.facts import fact_text
from lmem.memory.schema import MemoryCard, UPDATE_PREDICATES, canonical_predicate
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
_QUESTION_EN = re.compile(
    r"(?:what|who|whom|whose|how|where|when|which|why|please|tell|show|give|list|recall|remind|"
    r"(?:has|have|had|am|is|are|was|were|did|do|does|can|could|would|should|will|shall|may|might|must)"
    r"(?:n['’]t)?|(?:won|can|shan)['’]t)\b", re.ASCII)
_CHINESE_END = re.compile(r"(?:吗|呢|何时|什么|哪[个一年天里儿次位家]|几|谁|多少|怎么|如何|为何|是否)[^a-z]*$")
_ENGLISH_TAIL = re.compile(
    r"(?:^|[\s,;:!?。“”‘’()—–])" + _QUESTION_EN.pattern + r"(?:['’](?:s|d|re|ll|ve))?\s+[a-z]", re.ASCII)
# The edge must end at a word boundary in the question, not inside another
# object ("河湾" in "河湾东站") or an identifier ("AB" in "AB-12").
_LEFT = re.compile(r"(?:^|[^\w]|关于|有关|说到|说起|提及|谈及|聊起|聊到|谈到|提到|提起|"
                   r"说过|谈过|提过|聊过|讲过|讲到|谈起|谈论|介绍|讨论|咨询|推荐|分享|"
                   r"和|跟|与|以及|在|把|的|问|对|查|想起)$")
_RIGHT = re.compile(r"^(?:$|[^\w]|的|时|那|这|和|同|与|跟|以及|一起|当时|之前|之后|期间|还有)")
_SPEECH = re.compile(r"聊|谈|讨论|咨询|说|提到|提过|提起|提及|讲|介绍|交流|对话|分享|问过|推荐")
_CONTEXT = re.compile(
    r"(?:那|这|同)[几一两二三\d]?(?:次|回|场|段|天)|"
    r"一起(?=聊|谈|说|讲|讨论|提|介绍)|一并|当时|顺便|同时|"
    r"(?<!么)(?<!啥)时候|(?<!何)(?<!几)时(?=[，,。 ]|还|又|我|你|的)|期间"
)
_EARLIER = re.compile(r"(?:上|那|这|同)一?(?:次|回|段|场)")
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
    lead = _QUESTION_EN.match(clause)
    # Some auxiliaries double as names or model prefixes (Will, May, IS-12).
    if lead and lead.end() not in identifier_cuts(clause):
        if lead.group() not in {"will", "may"} or not _CHINESE_END.search(clause):
            return False
    characters = list(_HAN.finditer(clause))
    # A long proper noun can outweigh all the words in an English question.
    # Look after the final Han character so an English title inside a Chinese
    # request cannot mask a later Chinese question.
    return (len(characters) >= 3 and len(characters) > len(re.findall("[a-z]+", clause))
            and not _ENGLISH_TAIL.search(clause[characters[-1].end():]))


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
                and _LEFT.search(text[:start].removesuffix("了")) and _RIGHT.match(text[end:])):
            return start
        start = text.find(word, start + 1)
    return None


def _visible(card, *, include_ended=False):
    # Only already-rendered structured facts. No ambient text, archived
    # sentences, supplementary detail cards or stale pre-projection fields.
    if (not card.session_id or card.kind not in {"note", "fact", "atom"}
            or card.forgotten or card.forgotten_at or card.corrected_by
            or (not include_ended and (card.valid_to or card.superseded_by))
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


_CONJUNCTION = re.compile(r"以及|或者|和|与|跟|及|、|或|[&/+]|(?<![a-z0-9_])(?:and|or)(?![a-z0-9_])")
_LEFT_PAIR = re.compile(rf"""[\w)\]】」』》'"”’]\s*(?:{_CONJUNCTION.pattern})[\s(\[【「『《'"“‘]*$""")
_RIGHT_PAIR = re.compile(rf"""^[\s)\]】」』》'"”’]*(?:{_CONJUNCTION.pattern})""")


def _incomplete_left(before):
    """A leading conjunction with another referent must not be dropped."""
    return bool(_LEFT_PAIR.search(before))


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
    first, word = matches[0][0]
    last, tail = matches[-1][0]
    if _incomplete_left(prefix[:first]) or _RIGHT_PAIR.match(prefix[last + len(tail):]):
        return []
    if len(matches) == 1 and _PLURAL.search(prefix[first:]):
        return []
    if len(matches) == 2 and len(_CONJUNCTION.findall(prefix[first + len(word):last])) > 1:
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
    boundaries = {cue.end() for cue in _CONTEXT.finditer(text)}
    # A leading time reference may place the topic at the end of the clause.
    clause = re.split("[,，;；]", text, maxsplit=1)
    if len(clause) == 2 and _EARLIER.search(clause[0]) and _SPEECH.search(clause[0]):
        boundaries.add(len(clause[0]))
    if len(boundaries) > 4:
        return None
    for cut in sorted(boundaries):
        prefix, after = text[:cut], text[cut:]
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


_UNCERTAIN = re.compile(r"大概|好像|可能|待定|待核|尚未|暂未|暂定|未定|未确认|不清楚|不详|未知|疑似|"
                        r"不在|已离|候选|或者|也许|尚不|待确认|[?？]")
_QUALIFIED = re.compile(r"时间|日期|条件|前提|例外|状态|备注|有效期|限制|when|condition|status|limit|note", re.I)
_UNBOUND = re.compile(r"^(?:我|你|他|她|它|某|这个|那个|那位|这位|好几|约|每)|[或与和]|等$|"
                     r"^[\u3400-\u9fff]{2,}人$")
_ASK = re.compile(r"^(?:现在|目前)?(?:的|在|是|有|为|叫|哪一?个|什么|多少)+"
                  r"|(?:在哪[里儿]|是什么|叫什么|是哪个|(?:是|为)?多少|几|呢|吗|啊|呀|[?？。 ])+$")
_WHERE = re.compile(r"(?:在|位于)哪(?:里|儿|个地方)?[呢啊呀?？。 ]*$")
_TIME_BOUND = re.compile(r"以前|原来|当年|曾经|过去|之前|[去明前后那]年|"
                         r"[\d零〇一二三四五六七八九]{4}\s*年|\d{4}[-/.]\d{1,2}[-/.]\d{1,2}")
# Only general geographic fields can answer an implicit location question.
# A mailing address or a qualified address may refer to a different place.
_PLACE = re.compile(r"(?:详细|具体)?(?:位置|地址|地点)|地理位置|所在(?:地|地区|位置|城市|区域)")


def _identity(value):
    """An exact, single entity. Measurements, pronouns and alternatives make poor joins."""
    key = _name(value)
    if key in {"he", "she", "it", "they", "we", "someone", "unknown", "none", "tbd"}:
        return ""
    if _HAN.search(key):
        return key if re.fullmatch(r"[\u3400-\u9fff·]+", key) and not _UNBOUND.search(key) else ""
    return key if re.fullmatch(r"[a-z][a-z0-9]*(?:[ ._-][a-z0-9]+)*", key) else ""


def _attribute(role, request):
    """Match the whole attribute, allowing compound inversion (办公城区 / 城区办公)."""
    role = _norm(role)
    if len(role) < 2 or len(request) != len(role):
        return False
    if request == role:
        return True
    return bool(re.fullmatch(r"[\u3400-\u9fff]{4}", role) and role[2:] + role[:2] == request)


_PROVISIONAL = re.compile(
    r"不确定|临时|并未|否认|待定|尚未|据说|听说|拟定|预计|传言|撤回|撤销|取消|过期|有待|"
    r"(?:未|待)(?:最终|正式|进一步)?(?:确认|核实|核准|查证|审批)|"
    r"\b(?:proposed|unconfirmed|former|pending|maybe|if|not|never|unknown|unverified|withdrawn|"
    r"retracted|cancelled|canceled)\b", re.I)


def _report(card):
    """Judge qualifications after counting matches, regardless of storage format."""
    if (not card.event or not card.event.arguments or card.event.has_time_field or card.event_time
            or card.is_assistant_statement
            or card.assertion_type != "fact" or _norm(card.subject or "") in {"", "assistant"}
            or card.atom_kind in {"opinion", "preference"} or card.condition
            or _QUESTION.search(card.predicate) or _QUESTION.search(card.value)
            or _UNSAFE.search(card.value) or _UNCERTAIN.search(card.value)
            or _PROVISIONAL.search(card.value)):
        return False
    scope = card.scope or ""
    if scope != "personal" and not (scope.startswith("project:") and scope.removeprefix("project:").strip()):
        return False
    roles = set()
    for arg in card.event.arguments:
        name = _norm(arg.role)
        if (not name or name in roles or name == "说明" or _QUALIFIED.search(name)
                or re.search(r"[|=\r\n]", arg.value)):
            return False
        roles.add(name)
    return True


def _same_report(root, card):
    return _report(card) and (card.scope, card.subject) == (root.scope, root.subject)


def _compact_report(card):
    """Read explicitly labeled fields from a current, grounded 'other' atom.

    This view is only for matching. Never reinterpret legacy notes, upgrade a
    stored row, or give a compact record event semantics in a citation.
    """
    if (card.kind != "atom" or card.atom_kind != "other" or card.subject != "user"
            or card.assertion_type != "fact" or " | " not in card.value
            or not (card.scope == "personal" or (card.scope or "").startswith("project:"))):
        return None
    pred = canonical_predicate(card.predicate)
    if not pred or pred in UPDATE_PREDICATES or pred in {"name", "birthday", "assistant_reply"}:
        return None
    data = dict(predicate=card.predicate, object=card.value, scope=card.scope, condition=card.condition,
                date=card.event_time)
    if card.content not in (fact_text(data), fact_text(dict(data, time_precision=card.time_precision))):
        return None
    frame = EventFrame.from_compact(card.value)
    if not frame or not frame.arguments or frame.render() != card.value or not _name(frame.focus):
        return None
    return replace(card, event=frame)


def _place_role(role):
    # An explicit property like 卸货地址 stands on its own. It cannot be
    # substituted for a general location when the speaker didn't name it.
    return role.endswith(("地点", "位置", "地址", "所在地", "城区", "城市", "地区", "区域", "坐标"))


def _continuation(reports, root, key, request, where):
    """Require the final property, even if an intermediate name is an exact match."""
    # None ends the path. An empty request continues to an implicit geographic
    # property. A named request is the question's explicit third field.
    choices = []
    for card in reports:
        if _norm(card.event.focus) != key:
            continue
        for arg in card.event.arguments:
            role = _norm(arg.role)
            if _attribute(role, request):
                if not where or _place_role(role):
                    choices.append((card, arg, None))
                else:
                    choices.append((card, arg, ""))
            elif len(role) > 1 and request.startswith(role + "的"):
                tail = request[len(role) + 1:]
                if tail and (not where or _place_role(tail)):
                    choices.append((card, arg, tail))
    if len(choices) != 1:
        return None
    middle, bridge, target = choices[0]
    if not _same_report(root, middle):
        return None
    if target is None:
        return [middle], (_norm(bridge.role),)
    name = _identity(bridge.value)
    if not name or name in {key, _norm(root.event.focus)}:
        return None
    # Bound the path at one more explicit property or one neutral location.
    # Count competing reports before applying safety filters.
    matches = []
    for card in reports:
        if _norm(card.event.focus) == name:
            for arg in card.event.arguments:
                role = _norm(arg.role)
                if (target and role == target) or (not target and _PLACE.fullmatch(role)):
                    matches.append((card, role))
    if len(matches) != 1 or not _same_report(root, matches[0][0]):
        return None
    end, final_role = matches[0]
    return [middle, end], (_norm(bridge.role), final_role)


def _relation(text, ranked, pool, limit):
    """Bind at most three edges per path. Never infer identity from co-occurrence,
    substrings of argument values, or embedding similarity.
    """
    originals = {c.id: c for c in pool}
    reports = []
    for original in pool:
        card = original if original.event else _compact_report(original)
        if card and card.event.arguments:
            reports.append(card)
    seeds = {card.id for card in ranked}
    cuts = identifier_cuts(text)
    objects = {}
    for card in reports:
        name = _name(card.event.focus)
        pos = _position(name, text, cuts)
        if pos is not None:
            objects.setdefault((pos, name), []).append(card)
    if not 1 <= len(objects) <= 2:
        return None
    ordered = sorted(objects)
    prefix = text[:ordered[0][0]]
    if _incomplete_left(prefix) or _TIME_BOUND.search(prefix):
        return None
    # Identify the common relation from the last named object. An earlier
    # object must use the same relation, whether stated twice or elided.
    pos, last = ordered[-1]
    after = text[pos + len(last):].lstrip("的 ")
    roles = {_norm(arg.role) for c in objects[ordered[-1]] for arg in c.event.arguments
             if len(arg.role) > 1 and after.startswith(_norm(arg.role))}
    if len(roles) != 1:
        return None
    role = roles.pop()
    tail = after[len(role):].strip()
    if len(ordered) == 2:
        start, first = ordered[0]
        between = text[start + len(first):pos].strip()
        if not re.fullmatch(rf"(?:的?{re.escape(role)})?(?:以及|和|与|跟|、)", between):
            return None
        tail = re.sub(r"分别|^(?:各自|都)", "", tail, count=1)
    where = _WHERE.search(tail)
    target = _ASK.sub("", tail[:where.start()] if where else tail)
    result = []
    path_roles = None
    for origin in ordered:
        edges = [(card, _identity(arg.value)) for card in objects[origin]
                 for arg in card.event.arguments if _norm(arg.role) == role]
        if len(edges) != 1:
            return None
        root, key = edges[0]
        if not _report(root) or root.id not in seeds or not key or key == origin[1]:
            return None
        continuation = _continuation(reports, root, key, target, bool(where))
        if continuation is None:
            return None
        rest, fields = continuation
        if path_roles is not None and fields != path_roles:
            return None
        path_roles = fields
        result.extend([root, *rest])
    if len({c.id for c in result}) != len(result):
        return None
    return _selection("relation", [originals[c.id] for c in result], limit)


def select_linked(question, ranked, pool, *, limit):
    """Return a bounded plan or leave ordinary retrieval completely untouched."""
    if limit < 2 or not ranked or not chinese_request(question):
        return None
    # Do not combine a context line that mentions an exchange with a
    # separate question about when an event happened.
    text = _norm(question.strip().splitlines()[-1])
    if _UNSAFE.search(text):
        return None
    # A later replacement does not negate a report at an earlier cutoff.
    # Include ended reports from this projection when checking uniqueness,
    # without making them eligible for a new unqualified association.
    visible = {c.id: c for c in pool if _visible(c, include_ended=True)}
    seeds = [visible[c.id] for c in ranked if c.id in visible and _visible(visible[c.id])]
    if not seeds:
        return None
    cards = list(visible.values())
    chosen = _episode(text, seeds, cards, limit) or _relation(text, seeds, cards, limit)
    if chosen and all(_visible(c) for c in chosen.cards):
        return chosen
    return None
