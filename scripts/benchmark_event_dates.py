"""Measure the local calendar normalizer against DateParser JSON test specifications.

Runs offline. A case supplies only a selected date phrase and the reference
date to the normalizer. No source sentence or expected resolution is supplied.
This isolates calendar arithmetic from the model's event and span selection.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import date
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lmem.memory.events import EventFrame, anchored_time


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("specs", type=Path, nargs="+", help="Local Recognizers-Text DateParser.json files")
    args = parser.parse_args()
    for path in args.specs:
        body = path.read_bytes()
        result = measure(json.loads(body))
        print(json.dumps({"path": str(path), "sha256": hashlib.sha256(body).hexdigest(),
                          "counts": result}, ensure_ascii=False))


if __name__ == "__main__":
    main()
