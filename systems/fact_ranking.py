"""Field-aware ordering for crowded hybrid searches.

The ordinary ranking remains a prior. Lexical matches against the question's
main clause, rather than repeated background text, may promote a visible
fact. Shared terms and adjacent turns influence order, never identity.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import math

from lmem.memory.facts import index_text
from systems.fact_links import _DISCOURSE, _HAN, _QUESTION, _WORD, _norm, _visible, chinese_request

_PARTICLES = frozenset("着我你他她它的这那有个什么了和以及吗是在到去把与中为时么否要过得给各当们哪就想还说多一对会也都怎么谁几些能请问")


def _features(text):
    result = set()
    for word in _WORD.findall(_norm(text)):
        if _HAN.match(word):
            for width in (1, 2, 3):
                result.update(word[i:i + width] for i in range(len(word) - width + 1))
        else:
            result.add(word)
    return result


def _focus(question):
    clause = _norm(question.strip().splitlines()[-1])
    return {term for term in _features(clause)
            if term not in _DISCOURSE and not _PARTICLES.intersection(term)}


def _matches(text, han, identifiers):
    """Compute the query intersection without expanding every card into grams.

    Query Han terms are already consecutive 1–3 character grams. Identifier
    fragments, in contrast, need the same token boundaries as the query.
    """
    if len(han) > 3 * len(text):
        # For a long question and short fact, scan the smaller vocabulary.
        return {term for term in _features(text) if term in han or term in identifiers}
    text = _norm(text)
    result = {term for term in han if term in text}
    if identifiers:
        result.update(identifiers.intersection(_WORD.findall(text)))
    return result


def _relevance(query, pool):
    counts = Counter()
    hits, texts = {}, {}
    han = {t for t in query if _HAN.match(t)}
    identifiers = query - han
    for card in pool:
        texts[card.id] = index_text(card.value, card.predicate)
        hits[card.id] = _matches(texts[card.id], han, identifiers)
        counts.update(hits[card.id])
    weights = {term: math.log((len(pool) + 1) / (n + 0.5)) * (0.5 if len(term) == 1 else 1)
               for term, n in counts.items()}
    scores = {}
    for card in pool:
        terms = hits[card.id]
        if not terms:
            continue
        event = card.event
        fields = (_matches(" ".join([event.focus, *(arg.role for arg in event.arguments)]), han, identifiers)
                  if event else set())
        score = math.fsum(weights[t] * (1.4 if t in fields else 1) for t in terms)
        if _QUESTION.search(card.predicate) or _QUESTION.search(card.value):
            score *= 0.75
        scores[card.id] = score
    return scores, hits, texts


def _neighbors(roots, pool, texts, query, prior):
    """One hop from the highest-scoring facts. Don't propagate a boost again."""
    # A term can influence a neighbor only if a root contains it. Defer
    # expansion until admission, and count every admitted occurrence.
    topics = {c.id: {t for t in _features(texts[c.id]) - query if len(t) >= 2 and t not in _DISCOURSE}
              for c in roots}
    shared = set().union(*topics.values())
    turns, occurrences = defaultdict(list), defaultdict(list)
    for c in pool:
        turns[c.session_id, c.turn_start].append(c.id)
        terms = topics[c.id] if c.id in topics else shared.intersection(_features(texts[c.id]))
        for term in terms:
            occurrences[term].append(c.id)
    boosts = defaultdict(float)
    for i, c in enumerate(roots):
        strength = prior(c) / (1 + i / 6)
        for step in (0, -1, 1):
            for cid in turns[c.session_id, c.turn_start + step]:
                if cid != c.id:
                    boosts[cid] = max(boosts[cid], strength * (0.58 if not step else 0.45))
        overlap = Counter()
        for term in topics[c.id]:
            others = occurrences[term]
            if 1 < len(others) <= max(3, len(pool) // 40):
                for cid in others:
                    if cid != c.id:
                        overlap[cid] += len(term) - 1
        for cid, count in overlap.items():
            boosts[cid] = max(boosts[cid], strength * min(0.38, 0.12 * count))
    return boosts


def focus_facts(question, ranked, pool, *, k):
    """Two retrieval channels can cover at most 2k facts before padding."""
    if k < 2 or len(pool) <= 2 * k or len(ranked) < k or not chinese_request(question):
        return None
    query = _focus(question)
    if not query:
        return None
    eligible = [c for c in pool if _visible(c)]
    scores, hits, texts = _relevance(query, eligible)
    peak = max(scores.values(), default=0)
    if not peak:
        return None
    ranks = {c.id: i for i, c in enumerate(ranked)}
    eligible = [c for c in eligible if c.id in ranks or len(hits[c.id]) >= 2
                or any(len(t) > 1 for t in hits[c.id])]

    # A neighboring turn by itself cannot admit an absent candidate.
    def prior(c):
        return scores.get(c.id, 0) / peak + (5 / (6 + ranks[c.id]) if c.id in ranks else 0)

    roots = sorted((c for c in eligible if c.id in ranks and c.id in scores),
                   key=prior, reverse=True)[:8]
    if not roots:
        return None
    boosts = _neighbors(roots, eligible, texts, query, prior)
    missing = [c for c in eligible if c.id not in ranks]

    def score(c):
        return prior(c) + boosts.get(c.id, 0)

    # Only fill unused places in the two-channel window.
    space = min(k // 4, max(0, 2 * k - len(ranked)))
    reserve = sorted(missing, key=score, reverse=True)[:space]
    return sorted([*ranked, *reserve], key=score, reverse=True)
