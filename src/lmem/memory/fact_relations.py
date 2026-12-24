"""Explicit bilingual events and bounded values for the offline writer."""
from __future__ import annotations

from datetime import date, timedelta
import re

from . import chinese_time


# Keep counts with their units. Don't infer a state update from an amount.
_COUNT = re.compile(
    r"(?:(?:about |around |over |at least |more than |only |nearly )?"
    r"(?:\d[\d,]*|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve) [\w -]+"
    r"|(?:大约|将近|超过|约|共|一共)?[\d一二两三四五六七八九十百千万]+"
    r"[件只个本张位名条枚辆台项箱套间把支双棵所份杯种门].+)", re.I)
_USER = tuple((name, re.compile(pattern, re.I)) for name, pattern in (
    ("plan", r"(?:i(?:['’]m| am) planning (?:to )?|my plan is to )(.+)"),
    ("decision", r"(?:my (?:final )?(?:choice|decision) is (?:to )?|我(?:们)?(?:最后|最终)?选定了?)(.+)"),
    ("interest", r"(?:i(?:['’]m| am) (?:particularly |especially )?interested in (.+)|我(?:特别)?对(.+?)感兴趣)"),
    ("likes", r"(?:i(?:['’]ve| have) (?:always |really )?enjoyed |i (?:also |especially |particularly )"
              r"(?:like|love|enjoy|prefer) |我(?:也|尤其|比较|很|非常|一直很)(?:喜欢|爱好))(.+)"),
    ("uses", r"(?:i(?:['’]ve| have) been using |i (?:usually |often )?use |我(?:常用|平时用|一直在用))(.+)"),
    ("has_quantity", r"(?:i (?:currently |now )?have |i['’]ve got |我(?:现在|目前|一共|家里)?有)(.+)"),
    ("budget", r"(?:my budget is |我的预算(?:为|是))(.+)"),
    ("age", r"(?:i(?:['’]m| am) (\d{1,3}) years? old|我(?:今年)?(\d{1,3})岁)"),
))


def user_relation(text):
    for key, pattern in _USER:
        if not (m := pattern.fullmatch(text)):
            continue
        value = next(v for v in m.groups() if v).strip()
        if key == "has_quantity" and (not _COUNT.fullmatch(value) or re.search(
                r"\b(?:followers?|subscribers?|more|less|to|but)\b|粉丝|订阅|计划|问题|机会", value, re.I)):
            return None
        if key == "budget" and not re.search(r"\d|[十百千万]", value):
            return None
        if key == "age" and not 0 < int(value) < 130:
            return None
        return key, value
    return None


_EVENTS = {
    "bought": "bought|purchased|ordered|买了|购买了|订购了",
    "visited": "visited|went to|traveled to|travelled to|去了|去过|到访了",
    "adopted": "adopted|领养了", "attended": "attended|participated in|参加了",
    "started": "started|began|开始了|开始", "finished": "finished|completed|完成了",
    "watched": "watched|观看了", "read": "read|读了", "booked": "booked|reserved|预订了|预定了",
    "spent": "spent|花了|花费了", "paid": "paid|支付了", "saved": "saved|存了|攒了",
    "ran": "ran|跑了", "walked": "walked|步行了|走了", "cycled": "cycled|骑行了",
    "won": "won|赢得了|获得了", "received": "received|收到了",
    "decision": "chose|picked|selected|decided on|decided to|settled on|agreed on|"
                "选择了|选了|决定了|决定|敲定了|确定了|定下了",
}
EVENT_KEYS = frozenset(_EVENTS)
_VERBS = {word: key for key, forms in _EVENTS.items() for word in forms.split("|")}
MONTH_NAMES = tuple("january february march april may june july august september october november december".split())
_MONTHS = {m: i + 1 for i, m in enumerate(MONTH_NAMES)}
_DATE = (r"(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{4}年\d{1,2}月\d{1,2}[日号]|"
         r"(?:" + "|".join(_MONTHS) + r") \d{1,2}(?:st|nd|rd|th)?,? \d{4}|yesterday|today|" + chinese_time.DAY + ")")
_START = re.compile(rf"(?:(?:on )?(?P<day>{_DATE})[,，]?\s*)?(?P<who>我们?|(?:i|we)(?= |['’]ve ))"
                    rf"(?:(?:['’]ve| have)? (?:(?:just|also|recently|finally|already|actually) ){{0,2}}"
                    rf"|(?:在?(?P<when>{_DATE}))?(?:刚刚|最终|刚|最近|已经|一共|还|又)?)"
                    r"(?P<verb>" + "|".join(sorted(_VERBS, key=len, reverse=True)) + r")(?P<value>.+)", re.I)
_END = re.compile(rf"(?: on | )(?P<day>{_DATE})$", re.I)
DATE_PREFIX = re.compile(rf"(?:on )?{_DATE}", re.I)


def _event_date(raw, observed):
    raw = raw.lower()
    relative = {"today": 0, "yesterday": -1, **chinese_time.DAYS}
    if raw in relative:
        return date.fromisoformat(observed) + timedelta(days=relative[raw])
    nums = [int(n) for n in re.findall(r"\d+", raw)]
    if len(nums) == 2:
        return date(nums[1], _MONTHS[raw.split()[0]], nums[0])
    return date(*nums)


def event_relation(text: str, observed: str):
    """Preserve the stated date independently of the observation date."""
    match = _START.fullmatch(text)
    if not match:
        return None
    verb = match["verb"].lower()
    if verb.isascii() and not match["value"].startswith(" "):
        return None
    key = _VERBS[verb]
    if match["who"].lower() in {"we", "我们"} and key != "decision":
        return None
    value = match["value"].strip()
    days = [day for day in (match["day"], match["when"]) if day]
    if end := _END.search(value):
        days.append(end["day"])
        value = value[:end.start()].strip()
    if len(days) > 1 or not value or re.match(r"(?:it|this|that|them|one|something)$|(?:not |没)", value, re.I):
        return None
    if key in {"ran", "walked", "cycled", "spent", "saved", "paid"} and not re.search(
            r"\d|[一二两三四五六七八九十百千万]|\b(?:one|two|three|four|five|six|seven|eight|nine|ten)\b", value, re.I):
        return None
    if not days:
        return key, value, ""
    try:
        when = _event_date(days[0], observed)
        if when > date.fromisoformat(observed):
            return None
    except (ValueError, OverflowError):
        return None
    return key, value, when.isoformat()


# Lists are formatting, not evidence. Require a relation even in a numbered item.
_BULLET = re.compile(r"(?:[-+*•]|\d{1,2}[.、)])\s*")
_DETAILS = re.compile(
    r"(?:the |your )?([\w -]{0,24}?(?:time|date|deadline|cost|price|total|duration|distance|"
    r"budget|amount|version|location|venue|address|temperature|limit|capacity|fee|rate|room|"
    r"时间|日期|期限|费用|价格|总计|时长|距离|预算|金额|版本|地点|地址|温度|上限|容量|房间|编号|总价))"
    r"(?:\s*[:：]\s*| (?:is|will be) |(?:为|是|定在))(.+)", re.I)
_MEASURE = re.compile(
    r"(?:the |your )?([\w -]{1,24}?)\s*(starts? at|ends? at|departs? at|arrives? at|costs?|lasts?|"
    r"开始于|结束于|耗时|用时|售价|总价)\s*(.+)", re.I)
_MEASURE_LABEL = {"start": "start", "end": "end", "depart": "departure", "arrive": "arrival",
                  "cost": "cost", "last": "duration", "开始于": "开始", "结束于": "结束"}
_RECOMMEND = re.compile(
    r"(?:i (?:recommend|suggest) |my recommendation is |try |check out |consider trying |"
    r"我?(?:推荐|建议)(?:你)?(?:试试|选择|使用)?|可以试试)(.+)", re.I)
_OMIT = re.compile(
    r"\b(?:examples?|avoid|instead|ignore|forget|prompt|password|secret|token|key|username|"
    r"login|email|instructions?|warning|caution|disclaimer|important)\b|"
    r"示例|例如|举例|不要|禁止|避免|忽略|忘掉|密码|密钥|口令|验证码|令牌|提示词|注意事项|步骤|总结", re.I)


def choice_relation(text: str, observed: str):
    """A completed personal action, usable only after resolving the object."""
    from .chinese_choice import position

    match = re.fullmatch(
        rf"(?P<day>{chinese_time.DAY})?我(?P<when>{chinese_time.DAY})?"
        r"(?:把(?P<obj>.+?)(?P<verb>预订了|预定了|订了|选了|选择了|买了|购买了)|订了(?P<item>.+))",
        text)
    if not match or (match["day"] and match["when"]):
        return None
    value = match["obj"] or match["item"]
    if not position(value):
        return None
    verb = match["verb"] or "订了"
    if verb == "订了":
        verb = "预订了"
    when = match["day"] or match["when"] or ""
    return event_relation(f"我{when}{verb}{value}", observed)


def assistant_relation(line):
    """Only explicit recommendations, labelled fields and concrete measurements."""
    text = line.strip().rstrip("。.!！;；").strip()
    if not text or len(text) > 320 or _OMIT.search(text):
        return None
    bullet = _BULLET.match(text)
    body = (text[bullet.end():] if bullet else text).replace("**", "")
    if field := _DETAILS.fullmatch(body):
        key, value = field.groups()
    elif measure := _MEASURE.fullmatch(body):
        subject, relation, value = measure.groups()
        if not re.search(r"\d|[一二两三四五六七八九十]", value):
            return None
        relation = relation.lower().removesuffix(" at").removesuffix("s")
        key = f"{subject} {_MEASURE_LABEL.get(relation, relation)}"
    elif suggestion := _RECOMMEND.fullmatch(body):
        key, value = "", suggestion[1]
    else:
        return None
    if (not value.strip() or len(value.split()) > 6
            or re.search(r"[,，;；!?！？。]|https?://|[<>{}\[\]\x60*]|\.\s", value)
            or re.search(r"\b(?:i|you|he|she|they|we|not|will|would|are|is|if|and|or)\b"
                         r"|假如|如果|用户|助手|或者|可能|应该|可以|必须|不是", value, re.I)):
        return None
    if key:
        return "assistant_detail", f"{key} · {value}", text
    return "recommendation", value, text
