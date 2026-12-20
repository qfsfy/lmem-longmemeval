"""Transient source-copy checks for all facts, independent of archive policy."""

import re
import unicodedata
from collections import defaultdict


_CJK = re.compile(r"[\u3400-\u9fff\uf900-\ufaff]")
_WORDS = re.compile(r"\w+")
_CLAUSE = re.compile(
    r"^(?:i|we|you|she|he|they|my|our|your|let's)\s+\w+\s+"
    r"|^(?:我|你|他|她)(?:们)?(?:现在|目前|平时|正在|已经)?(?:住在|搬到|喜欢|工作|觉得|叫|是|有|计划|打算|准备|去了|买了|的)"
    r"|^(?:建议|推荐|请记住|记住|用户说|助手说|try |please |remember )")
_WINDOW = 16
_CHAR_WINDOW = 96


def _normal(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _tokens(text):
    return tuple(_WORDS.findall(_CJK.sub(r" \g<0> ", text)))


class SourceCopyGuard:
    """Recognize a complete substantive turn or a long verbatim passage in any published field."""

    def __init__(self, session):
        texts = [_normal(turn.content) for s in [*session.context, session] for turn in s.turns]
        texts.extend(_normal(span.text) for span in session.context_spans)
        self.source = "\0".join(texts)
        self.turns = defaultdict(set)
        # Do not build an O(message length) set of 16-token tuples. Most
        # candidates are short values and never need the passage comparison.
        self.token_source = None
        for source in texts:
            # Also catch one sentence echoed from the middle of a long message.
            # A standalone short fact value such as a name or address is legitimate.
            for clause in re.split(r"[。！？；;\n]|(?<=[.!?])\s+", source):
                clause = clause.strip()
                if len(clause) > 2048:
                    continue
                words = _tokens(clause)
                if words and len(words) < _WINDOW and (
                        len(words) >= (12 if _CJK.search(clause) else 7) or _CLAUSE.match(clause)):
                    self.turns[len(words)].add(words)

    @staticmethod
    def _published_values(atom):
        for field in ("predicate", "object", "subject", "scope", "condition", "date", "assertion_type", "time_precision"):
            yield atom.get(field) or ""
        # Also check short self-contained clauses after a field label. The
        # assembled value alone can hide the beginning of a quoted sentence.
        frame = atom.get("_event")
        if frame:
            yield frame["focus"]
            values = [frame["focus"]]
            for arg in frame["arguments"]:
                yield arg["role"]
                yield arg["value"]
                values.append(arg["value"])
            yield from (v for v in frame["items"] if v is not None)
            if frame.get("group"):
                from .events import ReplyOption
                for item in frame["items"]:
                    if item:
                        option = ReplyOption.parse(item)
                        yield option.name
                        values.append(option.name)
                        for arg in option.fields:
                            yield arg.value
                            values.append(arg.value)
            elif None in frame["items"]:
                values.extend(v for v in frame["items"] if v is not None)
            # Labels and omission markers must not let a sentence survive
            # across several fields. A plain list already has the same tokens
            # as the original projection because punctuation is ignored.
            if len(values) > 1:
                yield " ".join(values)

    def matches(self, atom):
        for part in self._published_values(atom):
            value = _normal(part)
            words = _tokens(value)
            if _CLAUSE.match(value) and value.rstrip("。.!?！？") in self.source:
                return True
            for size, turns in self.turns.items():
                if any(words[i:i + size] in turns for i in range(len(words) - size + 1)):
                    return True
            if len(words) >= _WINDOW:
                if self.token_source is None:
                    self.token_source = "\0".join(
                        " " + " ".join(_tokens(part)) + " " for part in self.source.split("\0"))
                if any(" " + " ".join(words[i:i + _WINDOW]) + " " in self.token_source
                       for i in range(len(words) - _WINDOW + 1)):
                    return True
            # Identifiers, code or scripts without spaces can be one long token.
            if any(value[i:i + _CHAR_WINDOW] in self.source for i in range(len(value) - _CHAR_WINDOW + 1)):
                return True
        return False

    def admissible_reply(self, atom):
        """Salvage only independent list items still supported by the original anchor.

        A qualifier on an event is never optional. Neither a blocked topic nor
        a passage copied across several fields can be repaired by splitting it.
        """
        from .events import EventFrame

        data = atom.get("_event")
        if (atom.get("assertion_type") != "assistant_statement" or not data
                or len(data["items"]) < 2 or not atom.get("quote")):
            return None
        frame = EventFrame.restore(data, atom["object"])
        kept = tuple(v if v and not self.matches({"object": v}) else None for v in frame.items)
        if not any(kept) or kept == frame.items:
            return None
        anchor = _normal(atom["quote"])
        if not any(anchor in _normal(v) for v in (frame.focus, *kept) if v):
            return None
        safe = frame.with_items(kept)
        candidate = dict(atom, object=safe.render(), _event=safe.as_dict())
        if self.matches(candidate):
            return None
        return candidate
