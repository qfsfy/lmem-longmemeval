"""Offline Mandarin fact checks. Only generated examples and a local mock are used.

Run the same file from scripts/ in either checkout. The counters measure specific
contracts, not accuracy on natural dialogue or the ability of a remote model.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
from datetime import date, timedelta
from itertools import product
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from lmem.llm.client import Completion, MockBackend
from lmem.memory.events import EventFrame, reconcile_event
from lmem.memory.facts import rule_facts
from lmem.memory.grounding import contextual_episodes
from lmem.memory.schema import MemoryCard, Session, Turn
from systems.evidence import option_hint
from systems.interactive import EmbedChoice, InteractiveMemory, LLMChoice
from systems.prompts import build_prompt
from systems.write import _event_fields, _ground_event


def calendar():
    phrases = {
        -3: ("大前天", "大前儿", "大前儿个"),
        -2: ("前天", "前儿", "前儿个", "前兒個"),
        -1: ("昨天", "昨日", "昨儿", "昨儿个", "昨兒個"),
        0: ("今儿", "今儿个", "今兒個"),
    }
    other = (
        "我预订的是《{}》。", "我预订的是“{}”。", "我预订了{}的绘画班。", "我预订的不是{}。",
        "最迟{}预订。", "我在{}之前就预订了绘画班。", "我打算{}以后再预订。", "我预订的课从{}到明天。",
    )
    for day in ("2024-03-01", "2025-03-01", "2026-01-01", "2026-05-01"):
        for offset, words in phrases.items():
            expected = (date.fromisoformat(day) + timedelta(days=offset)).isoformat()
            for word in words:
                text = f"我{word}预订了绘画班。"
                records = rule_facts(Session("t", day, [Turn("user", text)]))
                yield "rule_day", [r.card.event_time for r in records] == [expected]
                for raw in (word, ""):
                    frame = EventFrame.from_fields("绘画班", [], raw)
                    _, actual = reconcile_event(frame, day, text, "预订", "", max_chars=160)
                    yield "resolved_day", actual == expected
                    for template in other:
                        _, actual = reconcile_event(frame, day, template.format(word), "预订", "", max_chars=160)
                        yield "unrelated_day", not actual


def reporting():
    for day, prev in (("2028-03-01", "2028-02-29"), ("2027-01-01", "2026-12-31"), ("2100-03-01", "2100-02-28")):
        labels = ("", day, "会话当天", "当日", "今天", f"会话当日（{day}）", f"{day} 当天", f"当日({day})")
        cases = (("", ""), ("昨儿个", prev), ("昨天", prev), ("前阵子", ""), ("今天", day), (day, day))
        for linked, label, (word, expected) in product((True, False), labels, cases):
            text = f"我{word}归还了那把小提琴。"
            frame = EventFrame.from_fields("小提琴", ["数量=2把", "预约截止=2029-02-01"], label)
            adjusted, actual = reconcile_event(frame, day, text, "归还", day, max_chars=210, linked=linked)
            correct = actual == expected and (expected == day or not adjusted.when or adjusted.when == word)
            yield "reported_with_cue" if word else "reported_undated", correct and adjusted.arguments[-2:] == frame.arguments[-2:]


def project(text, fields, *, actor="user", quote=""):
    episode, = contextual_episodes(Session("t", "2026-11-06", [Turn("user", text)]))
    candidate = _event_fields(dict(kind="event", predicate="handled", object="器材", subject=actor,
                                   quote=quote or text, fields=fields, date="", importance=.7))
    atom, _ = _ground_event(candidate, episode)
    if not atom or atom["quote"] != candidate["quote"]:
        return None
    return EventFrame.restore(atom["_event"], atom["object"])


def quantities():
    measures = (
        ("我为器材花了", "费用", "60元", "六十元"), ("我开车花了", "耗时", "20分钟", "二十分钟"),
        ("我跑了", "距离", "4.5公里", "４.５公里"), ("我买了", "数量", "11套", "十一套"),
    )
    forms = ("约{}", "大约{}", "至少{}", "不到{}", "不超过{}", "超过{}", "{}左右", "{}上下",
             "将近{}", "最多{}", "接近{}", "不足{}")
    controls = ("我没说约{}", "大约{}到{}", "我支付了{}，还有约{}", "《大约{}》", "我说“约{}”只是打比方",
                "本来大约{}，后来确实花了{}", "大约{}或{}", "接近{}还是{}", "并非至少{}", "不是不到{}",
                "约{}以上", "不少于{}也不超过{}", "我为另一份付了约{}，这份另算。")
    for start, role, value, spoken in measures:
        for form, number in product(forms, (value, spoken)):
            phrase = form.format(number)
            out = project(start + phrase + "。", [role + "=" + value])
            yield "qualified_scalar", bool(out and out.arguments[0].value in (form.format(value), phrase))
        for control in controls:
            out = project(control.format(value, value), [role + "=" + value])
            yield "unchanged_scalar", bool(out and out.arguments[0].value == value)


def people():
    for relation, name in product(("同事", "舅舅", "表弟", "老师"), ("岑斌", "蒋晓风", "梅新", "Neri")):
        quote = f"我{relation}{name}刚参加了培训"
        for text, belongs in ((quote + "。", True), (quote + "。谁还没来？", True),
                              (quote + "吗？", False), (quote + "。我记错了。", False),
                              ("有人对她说" + quote + "。", False)):
            out = project(text, [], actor=name, quote=quote)
            field = f"与用户关系={relation}"
            yield "explicit_person" if belongs else "unrelated_person", bool(out and (field in out.render()) == belongs)


TOPICS = (
    ("酒店", "家", "陶岸酒店 月桂客栈 远山公寓"), ("图书", "本", "春天的渡口 南山旧影 风里的船"),
    ("影片", "部", "南风小镇 十月初雨 西北风筝"), ("课程", "门", "基础素描 周末水彩 风景写生"),
    ("相机", "台", "星幕微单 远望单反 和风卡片机"), ("新车", "辆", "白色轿车 蓝色越野车 绿色旅行车"),
    ("住宅", "套", "花语公寓 河滨小院 星湖别苑"), ("上衣", "件", "亚麻衬衫 蓝色卫衣 防风夹克"),
    ("乐曲", "首", "九月的晚霞 青色雨滴 海岛清晨"), ("耳机", "款", "清音入耳 山雨头戴 沐光挂耳"),
    ("线路", "条", "沿江骑行 环湖绿道 老城小巷"), ("茶叶", "种", "碧螺春 西湖龙井 安吉白茶"),
)


class Shuffled(MockBackend):
    def __init__(self, topic, names):
        self.digest = dict(turn=0, topic=topic, items=[f"{names[i]} / {i+7}分" for i in (1, 2, 0)], quote=names[0])

    def complete(self, *, task, schema, **kwargs):
        if task != "extract":
            raise AssertionError("This probe only permits local extraction")
        data = schema(atoms=[], replies=[self.digest] if self.digest else [])
        self.digest = None
        return Completion(data=data, text=data.model_dump_json())


def cleared(mem):
    conn = mem.store.conn
    return (not conn.execute("SELECT 1 FROM source_messages WHERE content<>'' LIMIT 1").fetchone()
            and not conn.execute("SELECT 1 FROM pending_inputs WHERE quote<>'' LIMIT 1").fetchone())


def choices():
    for topic, unit, options in TOPICS:
        names = options.split()
        listing = topic + "备选\n" + "\n".join(f"{i+1}. **{n}** — 评分{i+7}分" for i, n in enumerate(names))
        for key, cl in (("generic", "个"), ("classifier", unit)):
            with InteractiveMemory(LLMChoice("mock"), EmbedChoice("none"), ":memory:", backend=Shuffled(topic, names),
                                   source_retention_minutes=0, source_recall=False, source_excerpts=False) as mem:
                mem.ingest_session(Session("a", "2026-03-30", [Turn("assistant", listing)], conversation_id="test"))
                yield "cleared", cleared(mem)
                card, = mem.store.all_cards()
                yield key + "_read", names[1] in option_hint(card, f"你刚才推荐的第二{cl}是什么？")
                turn = Turn("user", f"我昨天选了第二{cl}。")
                mem.ingest_session(Session("b", "2026-04-01", [turn], conversation_id="test"))
                yield "cleared", cleared(mem)
                links = mem.store.fact_dependents([card.id])
                results = [r for r in mem.store.all_cards() if r.session_id == "b"]
                yield key + "_write", any(r.value == names[1] and r.event_time == "2026-03-31" and r.id in links
                                          for r in results)
                yield "no_wrong_choice", not any(r.value in {names[0], names[2]} for r in results)


def chronology():
    day = "2028-01-21"
    for speaker in ("user", "assistant"):
        role = "assistant_statement" if speaker == "assistant" else "fact"
        a = MemoryCard("atom", "场地=东楼", observed_at=day, valid_from=day, session_id="private",
                       subject=speaker, assertion_type=role, turn_start=101, turn_end=101)
        b = replace(a, content="场地=西楼", turn_start=108, turn_end=108)
        changed = replace(b, turn_start=89, turn_end=89)
        for question, should_change in (("最后的场地？", True), ("Where was the venue?", False)):
            first = build_prompt([b, a], question, day)
            second = build_prompt([changed, a], question, day)
            yield "visible_order" if should_change else "english_order", (first != second) == should_change
            yield "private_metadata", not any(t in first + second for t in ("private", "101", "108", "89"))


def run():
    counts, passed = Counter(), Counter()
    for suite in (calendar, reporting, quantities, people, choices, chronology):
        for check, correct in suite():
            counts[check] += 1
            passed[check] += int(correct)
    return {k: {"passed": passed[k], "total": counts[k]} for k in sorted(counts)}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--strict", action="store_true", help="Fail unless every check passes")
    args = cli.parse_args()
    results = run()
    print(json.dumps(results, indent=2))
    if args.strict and any(r["passed"] != r["total"] for r in results.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
