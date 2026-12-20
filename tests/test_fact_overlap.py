"""A local measurement, independent of questions, answers and penalties for short values."""

import json
from dataclasses import asdict

import pytest

from lmem.memory.events import EventFrame
from lmem.memory.schema import MemoryCard, Session, Turn
from scripts.fact_overlap import measure_overlap


def test_offline_report_keeps_the_first_verdict_and_compares_retained_quantities(tmp_path):
    from scripts import compare_event_snapshots as compare
    from scripts import oracle_snapshot as snap

    def save(path, data):
        path.write_text(json.dumps(data), encoding="utf8")
        return snap.digest(path.read_bytes())

    sentence = "Check the west wing near the garden for 15 minutes before booking a visit."
    row = dict(
        question_id="unique",
        question_type="single-session-assistant",
        question="What was your suggestion?",
        answer="west wing",
        question_date="2032/03/25",
        haystack_session_ids=["display"],
        haystack_dates=["2032/03/24"],
        haystack_sessions=[[dict(role="assistant", content=sentence)]],
    )
    data = tmp_path / "input.json"
    dataset = save(data, [row])
    sid = snap._session_index(row)[0].session_id
    claim = card("test", "west wing near the garden for 15 minutes", sid=sid)
    loc = dict(source_id="anchor", session_id=sid, turn_index=0, role="assistant", start=10, end=19)
    config = dict(
        writer=dict(source_retention_minutes=0),
        reader=dict(protocol="offline-ledger"),
        source_excerpts=False,
        judge="synthetic-test",
        embedding="none",
    )
    prompt = snap.grader_prompt(row["question_type"], row["question"], row["answer"], row["answer"], False)
    packet = dict(
        id="unique",
        row_sha256=snap.digest(row),
        cards=[asdict(claim)],
        extraction=[],
        refs={"test": [loc]},
        retrieval=dict(final=[], budget={}),
        reader=dict(hypothesis=row["answer"]),
        judge=dict(verdict="yes", prompt_sha256=snap.digest([config["judge"], prompt])),
    )
    private = tmp_path / "private"
    private.mkdir()
    entry = dict(id="unique", sha256=save(private / "0000.json", packet))
    meta = dict(
        version=snap.VERSION,
        config=config,
        data_sha256=dataset,
        base_sha256=None,
        report_sha256=save(tmp_path / "report.json", {}),
        packets=[entry],
    )
    pin = save(tmp_path / "manifest.json", meta)
    (tmp_path / "manifest.sha256").write_text(pin, encoding="ascii")
    default = compare.compare(data, tmp_path, tmp_path)
    report = compare.compare(data, tmp_path, tmp_path, measurements=True, overlap_window=7)
    assert "literal_overlap" not in default and report["all"] == default["all"]
    assert "west wing" not in json.dumps(report)
    assert report["measurements"]["before"]["assistant/duration"]["kept"] == 1
    details = report["literal_overlap"]
    assert details["after"]["all"]["removed"] == 1
    assert details["after"]["retained_measurements"]["assistant/duration"]["kept"] == 0
    assert details["after"] == details["before"]
    with pytest.raises(ValueError, match="positive"):
        compare.compare(data, tmp_path, tmp_path, overlap_window=0)


def session(*texts, sid="sample"):
    return Session(sid, "2032-03-24", [Turn("assistant", v) for v in texts])


def card(name, value, *, turn=0, sid="sample", **kwargs):
    if isinstance(value, EventFrame):
        kwargs["event"] = value
        value = value.render()
    return MemoryCard(
        id=name,
        session_id=sid,
        turn_start=turn,
        turn_end=turn,
        value=value,
        kind="atom",
        assertion_type="assistant_statement",
        predicate="list",
        subject="assistant",
        content="list " + value,
        **kwargs,
    )


def test_window_is_a_stress_test_including_long_names_and_no_source_in_counters():
    prior = session("Here's a place near Pine Harbor — Café and West Wing IV for a picnic.")
    title = card("one", "ＰＩＮＥ harbor café AND west wing Ⅳ")
    short = card("two", "Pine Harbor Café and West Wing")
    data, keep = measure_overlap([prior], [title, short], 7)
    assert keep == [short]
    assert data["all"]["cards"] == 2
    assert data["all"]["retained"] == 1
    assert data["assistant"]["direct"] == 1
    assert "harbor" not in json.dumps(data).casefold()
    assert measure_overlap([prior], [title, short], 8)[1] == [title, short]


@pytest.mark.parametrize("attr", ["subject", "predicate", "content", "condition", "scope", "value"])
def test_checks_each_display_field_regardless_of_punctuation(attr):
    c = card("a", "Birdwatching")
    setattr(c, attr, "在北岸，等到周日")
    obs = session("他们建议在北岸等到周日再观鸟。")
    data, keep = measure_overlap([obs], [c], 7)
    assert not keep
    assert data["assistant"]["direct"] == 1


def test_reassembles_across_fields_without_allowing_the_labels_to_hide_a_copy():
    record = EventFrame.from_fields("Alex handed", ["what=three boxes", "destination=to Mia yesterday"])
    c = card("a", record)
    d, keep = measure_overlap(
        [session("This time Alex handed three boxes to Mia yesterday at noon.")], [c], 7
    )
    assert not keep
    assert d["assistant"]["reassembled"] == 1 and not d["assistant"]["direct"]


def test_omissions_do_not_make_passages_disappear():
    c = card("a", EventFrame("white barn", items=("near a", None, "clear mountain stream")))
    d, keep = measure_overlap(
        [session("Use the white barn near a clear mountain stream for orientation.")], [c], 7
    )
    assert not keep and d["assistant"]["reassembled"] == 1


def test_no_match_across_source_turns_or_session_boundaries():
    prior = session("The top floor has one", "large skylight and two plants.")
    other = session("The top floor has one large skylight and two plants.", sid="other")
    c = card("c", "top floor has one large skylight and two")
    assert measure_overlap([prior, other], [c], 7)[1] == [c]
    with pytest.raises(ValueError, match="session"):
        measure_overlap([other], [c], 7)


def test_across_cells_requires_same_primary_turn_and_repeats_after_each_removal():
    s = session(
        "The bright copper vessel arrived in the morning. A small speckled vase cost twenty euros.",
        "Contact the workshop to book.",
    )
    cards = [
        card(str(i), v)
        for i, v in enumerate(
            (
                "bright copper vessel",
                "small speckled vase",
                "cost twenty euros",
                "arrived in the morning",
                "glassware",
            )
        )
    ]
    d, keep = measure_overlap([s], cards, 6)
    assert keep == [cards[-1]] and d["assistant"]["across_cards"] == 4
    extra = card("other", "arrived in the morning", turn=1)
    assert measure_overlap([s], [cards[0], extra], 6)[1] == [cards[0], extra]


def test_grouped_values_do_not_hide_a_verbatim_window():
    # This also checks the option-name and attribute projections separately.
    from lmem.memory.events import Argument, ReplyOption

    opt = ReplyOption(
        "gloves", (Argument("price", "cost nineteen"), Argument("condition", "euros per person"))
    )
    frame = EventFrame("cotton", items=(opt.render(),), group=(1, 1))
    d, keep = measure_overlap(
        [session("The cotton gloves cost nineteen euros per person on weekdays.")], [card("a", frame)], 7
    )
    assert not keep and d["assistant"]["reassembled"] == 1


def test_empty_arms_are_retained_in_denominator_and_no_in_place_edits():
    prior = session("Need this much time to arrange a visit on Saturday.")
    c = card("x", "much time to arrange a visit on Saturday")
    before = dict(vars(c))
    d, keep = measure_overlap([prior], [c], 7)
    assert d["all"]["empty"] == 1 and not keep
    assert vars(c) == before
    assert measure_overlap([prior], [], 7)[0]["all"]["empty"] == 1
    with pytest.raises(ValueError):
        measure_overlap([prior], [c, c], 7)
    for w in [0, -1, True, 2.3]:
        with pytest.raises(ValueError):
            measure_overlap([prior], [c], w)
