"""Check calendar dates offline using DateParser JSON or synthetic weekday pairs.

The specification probe supplies just a phrase and reference day. The weekday
probe additionally exercises event reconciliation inside synthetic sentences.
"""

from __future__ import annotations

import argparse
import calendar
from collections import Counter
from collections.abc import Iterable
from datetime import date, timedelta
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lmem.memory.events import EventFrame, anchored_time, reconcile_event


def _day(value: str) -> str:
    try:
        return date.fromisoformat(value).isoformat()
    except (ValueError, TypeError):
        return ""


def measure(specs: list[dict]) -> dict:
    stats = Counter()
    seen = set()
    for entry in specs:
        stats["inputs"] += 1
        reference = _day(entry.get("Context", {}).get("ReferenceDateTime", "")[:10])
        for result in entry.get("Results", []):
            stats["results"] += 1
            text = result.get("Text", "").strip()
            value = result.get("Value", {})
            past = _day(value.get("PastResolution", {}).get("date"))
            future = _day(value.get("FutureResolution", {}).get("date"))
            if not (reference and text and past and future and result.get("Type") == "date"):
                stats["excluded"] += 1
                continue
            key = reference, text.casefold(), past, future
            if key in seen:
                stats["duplicates"] += 1
                continue
            seen.add(key)
            frame = EventFrame.from_fields("event", [], text)
            actual = anchored_time(frame, reference, text, text)
            if past != future:
                stats["ambiguous"] += 1
                stats["ambiguous_specific_day"] += bool(_day(actual))
                continue
            stats["unambiguous"] += 1
            if not actual:
                stats["unknown"] += 1
            elif actual == past:
                stats["correct_day"] += 1
            elif len(actual) in (4, 7) and past.startswith(actual + "-"):
                stats["partial"] += 1
            else:
                stats["wrong"] += 1
    return dict(stats)


def _weekday_pairs(day: date, weekday: int):
    # Keep the input language independent of the host's locale.
    en = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()[weekday]
    zh = "一二三四五六日"[weekday]
    months = "January February March April May June July August September October November December"
    month = months.split()[day.month - 1]
    named = f"{month} {day.day}, {day.year}"
    local = f"{day.year}年{day.month}月{day.day}日"
    return {
        "standard": (f"{en}, {named}", f"{en}, {day.day} {month} {day.year}", f"{day} ({en})", f"{named} ({en})",
                     f"{local}（周{zh}）", f"星期{zh}，{local}", f"{local}礼拜{zh}", f"{day}（星期{zh}）"),
        "parenthetical": (f"{en} ({named})", f"{en} ({day.day} {month} {day.year})", f"{en} ({day})",
                          f"{named} ( {en} )", f"周{zh}（{local}）", f"星期{zh}（{local}）",
                          f"礼拜{zh}（{local}）", f"{day}（ 星期{zh} ）"),
    }


def measure_weekdays(days: Iterable[date]) -> dict:
    """Rotate through all six wrong weekdays and count false dates separately."""
    totals = {}
    event = EventFrame("dispatch")
    for index, day in enumerate(days):
        reference = date(day.year, 12, 31).isoformat()
        for kind, shift in (("consistent", 0), ("conflict", 1 + index % 6)):
            expected = "" if shift else day.isoformat()
            for group, phrases in _weekday_pairs(day, (day.weekday() + shift) % 7).items():
                counts = totals.setdefault(group, {}).setdefault(kind, Counter())
                for phrase in phrases:
                    text, action = ((f"We dispatched on {phrase}.", "dispatched") if phrase.isascii()
                                    else (f"我们在{phrase}移交。", "移交"))
                    counts["cases"] += 1
                    for mode, label, proposed in (("complete", phrase, ""), ("omitted", "", ""),
                                                  ("proposed", "", day.isoformat())):
                        _, actual = reconcile_event(event.with_occurrence(label), reference, text,
                                                    action, proposed, max_chars=128)
                        counts[mode + "_errors"] += actual != expected
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("specs", type=Path, nargs="*", help="Local Recognizers-Text DateParser.json files")
    parser.add_argument("--weekday-year", type=int, help="Test every day of a four-digit year in English and Chinese")
    args = parser.parse_args()
    if not args.specs and args.weekday_year is None:
        parser.error("supply a specification or --weekday-year")
    if args.weekday_year is not None:
        year = args.weekday_year
        if not 1000 <= year <= 9999:
            parser.error("--weekday-year must be a four-digit year")
        start = date(year, 1, 1)
        days = (start + timedelta(days=i) for i in range(365 + calendar.isleap(year)))
        print(json.dumps({"year": year, "weekdays": measure_weekdays(days)}))
    for path in args.specs:
        body = path.read_bytes()
        result = measure(json.loads(body))
        print(json.dumps({"path": str(path), "sha256": hashlib.sha256(body).hexdigest(),
                          "counts": result}, ensure_ascii=False))


if __name__ == "__main__":
    main()
