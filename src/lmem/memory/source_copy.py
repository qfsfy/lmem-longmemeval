"""Transient source-copy check for spaces that only persist derived facts."""

import re
import unicodedata
from collections import defaultdict


_CJK = re.compile(r"[\u3400-\u9fff\uf900-\ufaff]")
_WORDS = re.compile(r"\w+")
_CLAUSE = re.compile(
    r"^(?:i|we|you|she|he|they)\s+(?:am|are|is|have|has|live|work|prefer|like|love|moved)\b"
    r"|^(?:我|你|他|她)(?:们)?(?:现在|目前|平时)?(?:住在|搬到|喜欢|工作|觉得|叫|是|有)")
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
        self.windows = set()
        for source in texts:
            words = _tokens(source)
            # A standalone short fact value such as a name or address is legitimate.
            if len(words) >= (16 if _CJK.search(source) else 8) or _CLAUSE.match(source):
                self.turns[len(words)].add(words)
            for i in range(len(words) - _WINDOW + 1):
                self.windows.add(words[i:i + _WINDOW])

    def matches(self, atom):
        for field in ("predicate", "object", "subject", "scope", "condition", "date", "assertion_type", "time_precision"):
            value = _normal(atom.get(field) or "")
            words = _tokens(value)
            for size, turns in self.turns.items():
                if any(words[i:i + size] in turns for i in range(len(words) - size + 1)):
                    return True
            if any(words[i:i + _WINDOW] in self.windows for i in range(len(words) - _WINDOW + 1)):
                return True
            # Identifiers, code or scripts without spaces can be one long token.
            if any(value[i:i + _CHAR_WINDOW] in self.source for i in range(len(value) - _CHAR_WINDOW + 1)):
                return True
        return False
