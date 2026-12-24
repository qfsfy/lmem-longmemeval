"""Restore a missing modifier on a single unambiguously stated Chinese measure."""
from dataclasses import replace
import re
import unicodedata

from .event_dates import calendar_number


# Unqualified numbers are not interchangeable. Match one complete measure,
# including its unit, in one local statement and one typed attribute.
_UNITS = {
    "money": ("元", "块钱", "美元", "港元", "欧元", "日元"),
    "duration": ("分钟", "小时", "秒钟", "刻钟", "天", "周", "个月", "年"),
    "size": ("公斤", "千克", "公里", "千米", "厘米", "米", "毫升", "升", "克", "斤"),
    "rate": ("%",),
    "count": tuple("个件份套张本人箱辆台次颗枚位间户包只条支双组把瓶"),
}
_KIND = {unit: kind for kind, choices in _UNITS.items() for unit in choices}
_ROLES = {
    "money": r".{0,10}(?:费|金额|费用|开销|开支|花费|预算|价格|价|钱|款|成本)|price|cost|amount",
    "duration": r".{0,10}(?:时长|耗时|用时|持续时间|工时|时限|天数)|duration",
    "size": r".{0,10}(?:距离|长度|里程|路程|重量|体重|容量|尺寸|高度|宽度)|distance|weight|size",
    "rate": r".{0,10}(?:比|率|比例|占比)|rate|percentage",
    "count": r".{0,10}(?:数|数量|总量|名额|人数)|count|quantity",
}
_NUMBER = r"\d{1,9}(?:\.\d{1,5})?|[一二两三四五六七八九十]{1,3}"
_UNIT = "|".join(sorted(_KIND, key=len, reverse=True))
_PLAIN = re.compile(rf"({_NUMBER})\s*({_UNIT})")
_MEASURE = re.compile(
    r"(大约|大概|差不多|至少|最少|至多|最多|不到|不足|不超过|不少于|低于|高于|超过|将近|接近|约)?"
    rf"\s*({_NUMBER})(多|余|来)?\s*({_UNIT})(左右|上下)?")
_UNSAFE = re.compile(
    r'[，,。！?？、;；“”‘’「」《》"~—至或不没否未非]|如果|假如|比如|例如|另外|而是|说|大概|之前|之后'
    r"|最高|最低|上限|下限|大约|约(?=\s*(?:$|[一二两三四五六七八九十百千万亿\d]))|大致"
    r"|[一二两三四五六七八九十百千万亿\d](?:元)?到"
    r"|[\d一二两三四五六七八九十百千万亿元.%+\-]\s*$")
_APPROX_INTRO = re.compile(r"(?:[了共为是有需占]|合计|总计)$")


def _key(number, unit):
    if not number.isascii():
        if "两" in number and number != "两":
            return None
        try:
            number = str(calendar_number(number.replace("两", "二")))
        except ValueError:
            return None
    return number, ("元" if unit == "块钱" else unit)


def restore_measure(frame, clause: str, quote: str, *, max_chars: int):
    """Do not infer the amount or the actor. Refine only a supported scalar."""
    if not frame.arguments or not quote or not re.search(r"[\u3400-\u9fff]", clause):
        return frame
    text = unicodedata.normalize("NFKC", clause)
    quote = unicodedata.normalize("NFKC", quote)
    matches = list(_MEASURE.finditer(text))
    if len(matches) != 1 or text.count(quote) != 1:
        return frame
    match, = matches
    prefix, number, middle, unit, suffix = match.groups("")
    before = text[:match.start()]
    # A standalone 约 may also be the last character of a name or noun.
    # In continuous prose require a quantity label or grammatical cue.
    if (prefix == "约" and before and before[-1].isalpha()
            and not _APPROX_INTRO.search(before)
            and not re.search(rf"(?:{_ROLES[_KIND[unit]]})$", before, re.I)):
        return frame
    if (sum(map(bool, (prefix, middle, suffix))) != 1
            or _UNSAFE.search(before.strip())
            or text[match.end():].strip(" 。.!！")
            or text.index(quote) > match.start(2)
            or text.index(quote) + len(quote) < match.end(4)):
        return frame
    key = _key(number, unit)
    if not key:
        return frame
    # The same scalar may already belong to a different attribute or the
    # subject. An identical amount alone does not tell us which one it is.
    projected = unicodedata.normalize("NFKC", frame.render())
    if sum(_key(m[2], m[4]) == key for m in _MEASURE.finditer(projected)) != 1:
        return frame
    for field in frame.arguments:
        scalar = _PLAIN.fullmatch(unicodedata.normalize("NFKC", field.value))
        if (scalar and _key(*scalar.groups()) == key
                and re.fullmatch(_ROLES[_KIND[unit]], field.role.casefold())):
            new = replace(field, value=prefix + scalar[1] + middle + scalar[2] + suffix)
            result = replace(frame, arguments=tuple(new if arg is field else arg for arg in frame.arguments))
            return result if len(result.render()) <= max_chars else frame
    return frame
