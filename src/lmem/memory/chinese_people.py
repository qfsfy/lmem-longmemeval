"""Explicit self-relative actor labels. Never use a title to select an actor."""

import re

_RELATION = (
    r"父亲|母亲|爸(?:爸)?|妈(?:妈)?|爱人|丈夫|妻子|老公|老婆|儿子|女儿|孩子|"
    r"哥哥|姐姐|弟弟|妹妹|[堂表]?[哥姐弟妹]|爷爷|奶奶|外公|外婆|舅舅|叔叔|姑姑|阿姨|"
    r"朋友|好友|同学|同事|室友|同桌|邻居|搭档|老师|学生|同伴|队友|导师"
)
_BOUNDARY = re.compile(
    r"(?:$|[\s,，。！!、]|刚刚?|已经|昨天|昨儿|今天|前天|上周|上个月|去年|"
    r"在|去了|参加|负责|收到|给我|借了|买了|搬到|开始|报名|报了|完成|申请|加入)")
_CAUTION = re.compile(r'[？?"“”‘’「」《》]|如果|假如|假设|可能|也许|据说|不是|没|并非|并不')
_RETRACTION = re.compile(r"说错|记错|搞错|叫错|打错|更正|改口|不对|并非|不是")
_END = re.compile(r"[。！？!?\r\n]")
_NON_ACTOR = re.compile(
    r"的|[你我他她它您咱]|大家|某人|对方|本人|自己|用户|助手|"
    r"今天|昨天|明天|上周|最近|去年|刚刚|已经|一起|\b(?:user|assistant)\b", re.I)


def actor_relationship(actor: str, text: str, quote: str) -> str:
    """Only the identified actor inside the user's own opening phrase can qualify."""
    text = text.lstrip()
    if (not quote.startswith("我") or not text.startswith(quote)
            or not re.fullmatch(r"[\u3400-\u9fff]{2,4}|[A-Z][a-zA-Z-]{0,30}[a-zA-Z]", actor)
            or _NON_ACTOR.search(actor) or quote.count(actor) != 1):
        return ""
    # A question or negation in the next sentence can concern someone else.
    # Keep the entire first sentence, even when the model clips its punctuation.
    end = _END.search(text)
    first = text[:end.end()] if end else text
    if len(quote) > len(first) or _CAUTION.search(first) or _RETRACTION.search(text):
        return ""
    # Confirm the end in the actual turn as well. A quote clipped at 王海
    # must not validate the actor 王海 if the complete name is 王海宁.
    match = re.match(rf"我的?({_RELATION})\s*{re.escape(actor)}", quote)
    if match and _BOUNDARY.match(text, match.end()):
        return match[1]
    return ""
