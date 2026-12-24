"""Closed temporal expressions shared by the rule writer and event grounding."""

import re

# Map phrases, not individual characters in stored names or quoted evidence.
DAYS = {
    "大前天": -3, "前天": -2, "昨天": -1, "昨日": -1, "今天": 0, "今日": 0,
    "明天": 1, "明日": 1, "后天": 2, "大后天": 3,
}
for _prefix, _delta in (("大前", -3), ("前", -2), ("昨", -1), ("今", 0), ("明", 1)):
    for _suffix in ("儿", "儿个", "兒", "兒個"):
        DAYS[_prefix + _suffix] = _delta

MONTHS = {
    "上上个月": -2, "上上月": -2, "上个月": -1, "上月": -1,
    "本月": 0, "这个月": 0, "下个月": 1, "下月": 1, "下下个月": 2, "下下月": 2,
}


def _terms(values):
    return "(?:" + "|".join(sorted(values, key=len, reverse=True)) + ")"


DAY = _terms(DAYS)
# Preserve the entire expression. E.g. 月底 narrows a month but does not
# identify the last day, and 前些天 cannot safely become a number of days.
# Leave the complete clock (including its period) to the clock parser. A
# clipped hour could otherwise evade its range and nested-action checks.
DAY_PART = re.compile(
    rf"({DAY})(?:凌晨|清晨|一早|早上|上午|中午|下午|傍晚|晚上|夜里)"
    r"(?![ \t]*[\d零一二两兩三四五六七八九十])")
MONTH_PART = re.compile(rf"({_terms(MONTHS)})(?:初|底|末|上旬|中旬|下旬)")
VAGUE = re.compile(r"前(?:一?阵[子儿]|些天|几天|一?段时间|不久)")
DETAIL = re.compile(rf"{DAY_PART.pattern}|{MONTH_PART.pattern}|{VAGUE.pattern}")

# Only complete occurrence fields may be mistaken for the reporting day.
# A duration, start/end, or a date inside a relative clause is not a default.
_REPORT = re.compile(r"(?:(?:会话|对话|发言|报告)(?:日|日期|当日|当天)|今天|今日|当天|当日|session date)")
REFERENCE = re.compile(r"当[天日时晚]|同一天|同日|那天|这天|今[早晚晨夜]|刚才|刚刚|此刻")
GLOSS = re.compile(rf"({DAY})\s*\(相对(?:发言日|会话日)?\s*(\d{{4}}-\d\d-\d\d)(?:,即(\d{{4}}-\d\d-\d\d))?\)")


def report_label(label: str, reported: str) -> bool:
    if not reported or not label:
        return False
    if label == reported or _REPORT.fullmatch(label):
        return True
    for date in (reported, f"({reported})"):
        if label.endswith(date) and _REPORT.fullmatch(label.removesuffix(date).strip()):
            return True
        if label.startswith(date) and _REPORT.fullmatch(label.removeprefix(date).strip()):
            return True
    return False
