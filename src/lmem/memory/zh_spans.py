"""Literal boundaries for Chinese measurements and mixed-script identifiers."""

import re

_NUMBER = r"[\d零〇一二两三四五六七八九十百千万亿]+"
_PERIOD = r"(?:凌晨|上午|中午|下午|傍晚|晚上|早上|夜里)"
_WEEK = r"(?:上上?|下下?|这|本)?(?:星期|礼拜|周)"
_LATIN = r"A-Za-zＡ-Ｚａ-ｚ"
_PART = rf"[{_LATIN}\d]+"
_IDENTIFIER = re.compile(rf"{_PART}(?:[-－‐‑_＿.．]{_PART})*")
_CURRENCY = (r"(?:人民币|新台币|美元|美金|欧元|英镑|日元|日圆|韩元|"
             r"港[元币]|台[元币]|澳[元币]|加[元币]|新加坡元|新元|泰铢|卢布|"
             rf"(?i:USD|EUR|GBP|CNY|RMB|JPY|KRW|HKD|TWD|CAD|AUD|SGD)(?![{_LATIN}]))")
_MAGNITUDE = (rf"(?:[正负+＋\-−¥￥$€£]|{_CURRENCY}[ \t]*|{_WEEK}|{_PERIOD})?"
              rf"{_NUMBER}(?:[.．,，:：/点]{_NUMBER})*")
# A Latin unit may abut Chinese text. Keep a following qualifier separate
# from the amount so that both can be checked against the original offsets.
_QUALIFIER = rf"(?<![{_LATIN}])(?i:per|for|before|after|including|excluding|plus|with|without)(?![{_LATIN}])"
_LATIN_UNIT = rf"(?!{_QUALIFIER})[{_LATIN}]+(?![{_LATIN}\d])"
# Longer units have to precede their prefixes, e.g. 分钟 before 分.
_UNIT = (rf"(?:{_CURRENCY}|个月|个半小时|小时|分钟|秒钟|人次|平方米|平方公里|立方米|摄氏度|"
         r"年|月|日|号|点|时|分|秒|元|角|块|折|成|倍|天|周|个|件|人|份|岁|张|次|场|位|"
         r"台|本|页|杯|瓶|套|辆|箱|只|包|罐|公里|千米|米|厘米|毫米|公斤|千克|克|斤|吨|"
         rf"升|毫升|℃|°[CF]|[%％]|{_LATIN_UNIT})")
_QUANTITY = rf"{_MAGNITUDE}(?:[年月日号时点分]{_MAGNITUDE})*(?:[ \t]*(?:多[百千万亿]?|余)?{_UNIT})?"
_MEASURE = re.compile(rf"{_QUANTITY}(?:\s*(?:至|到|[-~～—–])\s*{_QUANTITY})?"
                      rf"(?:[ \t]*[/／](?:{_NUMBER})?{_UNIT})?")
_COMPOUND = re.compile(
    rf"{_NUMBER}分之{_QUANTITY}|{_NUMBER}(?:个?小时|点|个月|年|天|斤|元)"
    rf"(?:半|{_NUMBER}(?:分钟|分|刻|两|角|天|个月))")


def identifier_cuts(text):
    """Positions strictly inside an identifier, excluding outer punctuation."""
    return {i for m in _IDENTIFIER.finditer(text) for i in range(m.start() + 1, m.end())}


def unsafe_boundaries(text):
    """Identify unsafe boundaries throughout a complete statement."""
    cuts = identifier_cuts(text)
    for pattern in (_MEASURE, _COMPOUND):
        for match in pattern.finditer(text):
            cuts.update(range(match.start() + 1, match.end()))
    return cuts
