"""An extracted scalar is exact only when the speaker made it exact."""
import pytest

from lmem.memory.events import EventFrame
from lmem.memory.grounding import contextual_episodes
from lmem.memory.schema import Session, Turn
from systems.write import _event_fields, _ground_event


def amount(text, value, *, quote=None, role="费用", other=(), kind="event", predicate="paid"):
    session = Session("s", "2029-07-03", [Turn("user", text)])
    episode, = contextual_episodes(session)
    raw = dict(kind=kind, predicate=predicate, object="物资运输", quote=quote or text,
               fields=[role + "=" + value, *other], date="", importance=.7)
    atom, reason = _ground_event(_event_fields(raw), episode)
    assert atom, reason
    assert atom["quote"] == raw["quote"]
    frame = EventFrame.restore(atom["_event"], atom["object"])
    assert frame.render() == atom["object"]
    return next(a.value for a in frame.arguments if a.role == role)


@pytest.mark.parametrize("text,field,value,target", [
    ("这批运费大约四十元。", "运费", "40元", "大约40元"),
    ("采购费不到三十块钱。", "费用", "30元", "不到30元"),
    ("物资一共七十多箱。", "数量", "70箱", "70多箱"),
    ("来回总共二十分钟左右。", "duration", "20分钟", "20分钟左右"),
    ("路程至少４．５公里。", "距离", "4.5公里", "至少4.5公里"),
    ("参会人不超过２８人。", "人数", "28人", "不超过28人"),
    ("物资运输用了两小时上下。", "时长", "2小时", "2小时上下"),
    ("运输时损耗最多3%。", "比例", "3%", "最多3%"),
    ("我搬了三十来件。", "数量", "30件", "30来件"),
    ("时长将近三刻钟。", "时长", "3刻钟", "将近3刻钟"),
    ("加急费超过十元。", "金额", "10元", "超过10元"),
    ("重量为八十余公斤。", "重量", "80公斤", "80余公斤"),
    ("我跑了约十二公里。", "路程", "十二公里", "约十二公里"),
])
def test_unique_qualified_quantity(text, field, value, target):
    assert amount(text, value, role=field) == target
    assert amount(text, target, role=field) == target


@pytest.mark.parametrize("text,value", [
    ("花了40元。", "40元"), ("花了约400元。", "40元"), ("花了约140元。", "40元"),
    ("花了不到40.2元。", "40元"), ("花了约4.40元。", "40元"),
    ("如果运费达到40元我就取消。", "40元"), ("总重约40公斤。", "40元"),
    ("运费不止约40元。", "40元"), ("并非至少40元。", "40元"),
    ("我没说约40元。", "40元"), ("他念的是《约40元》。", "40元"),
    ("昨天约40元、今天40元。", "40元"), ("花了约40元还是30元？", "40元"),
    ("定价约40元到55元区间。", "40元"), ("约40元以上。", "40元"),
    ("我买了约40元的书，运费另计。", "40元"), ("费用约四五十元。", "50元"),
    ("费用约一百二。", "120元"), ("费用约一百二十元。", "20元"),
    ("费用约两十元。", "20元"), ("约四十元到一百元。", "40元"),
    ("他告诉我说费用约40元。", "40元"), ("这笔费用最高约40元。", "40元"),
    ("我听说价格差不多40元。", "约40元"), ("约40元。", "40美元"),
    ("周转费约40元。", "每人40元"), ("约四十美元。", "40元"),
    ("The surcharge was roughly 40 yuan.", "40元"),
])
def test_ignore_ambiguous_or_mismatched_numbers(text, value):
    assert amount(text, value) == value


@pytest.mark.parametrize("prefix,expected", [
    ("Shipping to 纽约 ", "40美元"), ("寄到纽约", "40美元"), ("每份合约", "40美元"),
    ("费用约", "约40美元"), ("大约", "大约40美元"), ("寄到纽约运费大约", "大约40美元"),
    ("预计花费约 ", "约40美元"), ("Shipping: 约", "约40美元"),
])
def test_approximation_is_not_the_last_character_of_a_name_or_noun(prefix, expected):
    assert amount(prefix + "40美元.", "40美元", quote="40美元", role="cost") == expected


def test_cannot_import_a_qualifier_from_another_event_or_a_second_quantity():
    assert amount("甲跑了约40公里。乙跑了40公里。", "40公里", quote="乙跑了40公里", role="距离") == "40公里"
    assert amount("他出了约40元。", "40元", other=["总价=40元"]) == "40元"
    assert amount("他出了约40元。", "40元", other=["总价=约四十元"]) == "40元"
    assert amount("票价约40元。", "40元", role="编号") == "40元"
    assert amount("运费约40元。", "40元", quote="运费") == "40元"
    assert amount("运费约40元。", "40元", quote="40元") == "约40元"
    assert amount("约40元用于运费。", "40元", kind="other") == "40元"


def test_capacity_cannot_slice_the_qualified_value():
    from lmem.memory.chinese_quantity import restore_measure

    frame = EventFrame.from_fields("车程", ["时长=20分钟"])
    text = "车程大概二十分钟。"
    assert restore_measure(frame, text, text, max_chars=len(frame.render()) + 1) == frame
