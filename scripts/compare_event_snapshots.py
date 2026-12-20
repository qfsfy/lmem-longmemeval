"""Compare two graded fact-only Oracle snapshots offline.

Use two independent captures to compare writers, or a capture and its replay
to isolate the reader. Only aggregate counts and uncertainty are printed.
The dataset is used locally to verify packet hashes and find shared sessions.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from scripts import oracle_snapshot as snap
from scripts.fact_overlap import measure_overlap
from scripts.frozen_oracle import shared_sessions
from scripts.quantity_coverage import tally
from systems.three_arm import mcnemar_exact_p


def paired_scores(pairs):
    """Each observation is (cluster, old correct, new correct, identical answer)."""
    groups = defaultdict(list)
    before = after = gains = losses = same = disagreements = adjusted = 0
    for key, old, new, identical in pairs:
        if any(type(v) is not bool for v in (old, new, identical)):
            raise ValueError("Paired outcomes must be boolean")
        before += old
        after += new
        gains += new and not old
        losses += old and not new
        same += identical
        disagreements += identical and old != new
        if not identical:
            adjusted += new - old
        groups[key].append(new - old)
    if not groups:
        raise ValueError("Cannot compare empty samples")
    totals = np.array([sum(deltas) for deltas in groups.values()])
    sizes = np.array([len(deltas) for deltas in groups.values()])
    n = int(sizes.sum())
    ci = None
    if len(groups) > 1:
        # Resample whole groups, not independent questions from a shared history.
        rng = np.random.default_rng(20261216)
        samples = []
        for _ in range(20):
            draw = rng.integers(0, len(sizes), (1000, len(sizes)))
            samples.append(totals[draw].sum(axis=1) / sizes[draw].sum(axis=1) * 100)
        ci = [round(float(x), 2) for x in np.quantile(np.concatenate(samples), [0.025, 0.975])]
    return dict(
        n=n,
        before=before,
        after=after,
        gains=gains,
        losses=losses,
        delta_pp=round(100 * (after - before) / n, 2),
        clusters=len(groups),
        cluster_ci95_pp=ci,
        p_exact=mcnemar_exact_p(gains, losses),
        identical=same,
        disagreements=disagreements,
        delta_if_identical_tie=adjusted,
    )


def _visible_view(card, brief, legacy):
    """Allow older readers to choose other excerpts, but never add evidence."""
    content = brief.get("content")
    if content == card.content:
        return card
    if not isinstance(content, str):
        return None
    if legacy or not card.event:
        start, end = "[excerpt] ", " [excerpt ends]"
        if not content.endswith(end):
            return None
        piece = content.removesuffix(end)
        if piece.startswith(start):
            piece = piece.removeprefix(start)
            valid = piece in card.content
        else:
            valid = card.content.startswith(piece)
        return replace(card, content=content) if piece and valid else None
    event = brief.get("event")
    if (
        not card.is_assistant_statement
        or not isinstance(event, dict)
        or not card.value
        or card.content.count(card.value) != 1
    ):
        return None
    items = event.get("items")
    if not isinstance(items, list) or not any(items):
        return None
    try:
        view = card.event.with_items(items)
    except ValueError:
        return None
    value = view.render()
    return replace(card, event=view, value=value, content=card.content.replace(card.value, value))


def _check_evidence(cards, final, budget_version=None):
    """Check the actual text, speaker, dates, item positions and citation order."""
    if not isinstance(final, list):
        raise ValueError("Unbound evidence in first answer")
    legacy = budget_version == "bounded-evidence-v1"
    remaining = {c.id: c for c in cards}
    for pos, brief in enumerate(final, 1):
        key = brief.get("id") if isinstance(brief, dict) else None
        card = remaining.pop(key, None) if isinstance(key, str) else None
        view = _visible_view(card, brief, legacy) if card else None
        if not view or view.kind == "source_excerpt":
            raise ValueError("Unbound evidence in first answer")
        expected = view.brief(pos)
        if legacy and "value" not in brief:
            expected.pop("value", None)
        if snap.digest(expected) != snap.digest(brief):
            raise ValueError("Unbound evidence in first answer")


def _accumulate(summary, values):
    for name, counts in values.items():
        summary.setdefault(name, Counter()).update(counts)


def _read(path, rows, data_sha256, pin, measurements=None, *, overlap=None, window=None):
    seal = (path / "manifest.sha256").read_text(encoding="ascii").strip()
    if pin and seal != pin:
        raise ValueError("Snapshot pin mismatch")
    meta = json.loads(snap.checked(path / "manifest.json", seal))
    snap.checked(path / "report.json", meta["report_sha256"])
    if meta["version"] != snap.VERSION or meta["data_sha256"] != data_sha256:
        raise ValueError("Incompatible snapshot or dataset")
    config = meta["config"]
    if config["writer"].get("source_retention_minutes") != 0 or config["source_excerpts"]:
        raise ValueError("Expected a fact-only writer and reader")
    if not config["judge"] or config["reader"]["protocol"] == "mock":
        raise ValueError("Both snapshots need scored first answers")
    results = {}
    for i, entry in enumerate(meta["packets"]):
        key = entry["id"]
        if key in results or key not in rows:
            raise ValueError("Unknown or repeated question")
        packet = json.loads(snap.checked(path / "private" / f"{i:04d}.json", entry["sha256"]))
        if packet["id"] != key or packet["row_sha256"] != snap.digest(rows[key]):
            raise ValueError("Snapshot row mismatch")
        row = rows[key]
        cards = snap.validate(packet, row)
        trace = packet["retrieval"]
        _check_evidence(cards, trace["final"], trace["budget"].get("evidence_budget_version"))
        if measurements is not None or overlap is not None:
            sessions = snap._session_index(row)
            if measurements is not None:
                _accumulate(measurements, tally(sessions, cards, packet["refs"]))
            if overlap is not None:
                counts, kept = measure_overlap(sessions, cards, window)
                _accumulate(overlap, counts)
                if measurements is not None:
                    _accumulate(
                        overlap.setdefault("retained_measurements", {}), tally(sessions, kept, packet["refs"])
                    )
        verdict = packet["judge"]["verdict"]
        hypothesis = packet["reader"]["hypothesis"]
        if verdict not in ("yes", "no") or not isinstance(hypothesis, str):
            raise ValueError("Incomplete judge verdict")
        prompt = snap.grader_prompt(
            row["question_type"], row["question"], str(row["answer"]), hypothesis, key.endswith("_abs")
        )
        if snap.digest([config["judge"], prompt]) != packet["judge"]["prompt_sha256"]:
            raise ValueError("Verdict does not match first answer")
        results[key] = (verdict == "yes", hypothesis)
    return seal, meta, results


def _score_groups(rows, before, after, clusters):
    groups = defaultdict(list)
    for q, cluster in clusters.items():
        pair = (cluster, before[q][0], after[q][0], before[q][1] == after[q][1])
        groups["all"].append(pair)
        kind = rows[q]["question_type"]
        if kind in {
            "temporal-reasoning",
            "single-session-assistant",
            "single-session-user",
            "knowledge-update",
            "single-session-preference",
            "multi-session",
        }:
            groups[kind].append(pair)
    return {key: paired_scores(items) for key, items in groups.items()}


def session_audit(rows, before, after, development_ids):
    """Exclude whole development components, including links through unscored rows."""
    if (not isinstance(development_ids, (list, tuple, set, frozenset)) or not development_ids
            or not all(isinstance(q, str) and q and q in rows for q in development_ids)
            or len(set(development_ids)) != len(development_ids)):
        raise ValueError("Expected unique development question IDs from this dataset")
    if not before or before.keys() != after.keys() or not before.keys() <= rows.keys():
        raise ValueError("Invalid scored question sets")
    groups = dict(zip(rows, shared_sessions(list(rows.values())), strict=True))
    blocked = {groups[q] for q in development_ids}
    direct = len(before.keys() & set(development_ids))
    keep = {q: c for q, c in groups.items() if q in before and c not in blocked}
    return dict(development=len(development_ids), development_sha256=snap.digest(sorted(development_ids)),
                direct=direct, shared=len(before) - direct - len(keep),
                retained=len(keep), retained_clusters=len(set(keep.values())),
                scores=_score_groups(rows, before, after, keep))


def compare(data, before, after, before_pin=None, after_pin=None, *, measurements=False, overlap_window=None,
            development_ids=None):
    if overlap_window is not None and (type(overlap_window) is not int or overlap_window < 1):
        raise ValueError("Expected a positive integer overlap window")
    checksum = snap.digest(data.read_bytes())
    records = snap.load_questions(data)
    rows = {r["question_id"]: r for r in records}
    if not rows or len(rows) != len(records):
        raise ValueError("Invalid dataset")
    if checksum != snap.digest(data.read_bytes()):
        raise ValueError("Dataset changed while reading")
    totals = {"before": {}, "after": {}} if measurements else {}
    overlap = {"before": {}, "after": {}} if overlap_window is not None else {}
    base, a, x = _read(
        before,
        rows,
        checksum,
        before_pin,
        totals.get("before"),
        overlap=overlap.get("before"),
        window=overlap_window,
    )
    _, b, y = _read(
        after,
        rows,
        checksum,
        after_pin,
        totals.get("after"),
        overlap=overlap.get("after"),
        window=overlap_window,
    )
    if a["base_sha256"] or b["base_sha256"] and b["base_sha256"] != base:
        raise ValueError("Expected a capture and an independent capture or its own replay")
    if not x or x.keys() != y.keys():
        raise ValueError("Question sets differ or are empty")
    if any(a["config"][k] != b["config"][k] for k in ("judge", "reader", "embedding")):
        raise ValueError("Reader, judge and embedding configurations must match")
    order = [q for q in rows if q in x]
    clusters = shared_sessions([rows[q] for q in order])
    report = _score_groups(rows, x, y, dict(zip(order, clusters, strict=True)))
    if development_ids is not None:
        report["session_audit"] = session_audit(rows, x, y, development_ids)
    if measurements:
        report["measurements"] = totals
    if overlap_window is not None:
        report["literal_overlap"] = {"window": overlap_window, **overlap}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--before-pin", help="Trusted SHA-256 of the first manifest")
    parser.add_argument("--after-pin", help="Trusted SHA-256 of the second manifest")
    parser.add_argument(
        "--development-ids",
        type=Path,
        help="Also score questions without a shared development conversation. "
        "Supply a UTF-8 file with one development question ID per line. Full scores stay unchanged.",
    )
    parser.add_argument(
        "--measurements",
        action="store_true",
        help="Include turn-level matching of literal clocks, durations and quantities",
    )
    parser.add_argument(
        "--overlap-window",
        type=int,
        help="Count cards sharing this many consecutive normalized tokens with a source turn. "
        "With --measurements, show what whole-card removal would retain. Scores stay unchanged.",
    )
    args = parser.parse_args()
    development_ids = None
    if args.development_ids is not None:
        lines = args.development_ids.read_text(encoding="utf-8-sig").splitlines()
        development_ids = [line.strip() for line in lines if line.strip()]
    report = compare(
        args.data,
        args.before,
        args.after,
        args.before_pin,
        args.after_pin,
        measurements=args.measurements,
        overlap_window=args.overlap_window,
        development_ids=development_ids,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
