from lmem.memory.bounded_evidence import build_bounded_evidence
from lmem.memory.schema import Session, Turn


def test_normal_sources_support_a_dated_quote_and_literal_atom():
    note = Session(
        "private-harbor-notes",
        "2025-05-01",
        [
            Turn("user", "I put the tide notebook in the breakfast cupboard."),
            Turn(
                "assistant",
                "The rest of the notebooks can stay packed away until the new shelves have been fitted.",
            ),
            Turn(
                "user",
                "The long walk this afternoon will take us past the daffodils and on to the harbour.",
            ),
        ],
    )
    atoms = {
        note.session_id: [
            {
                "predicate": "stored_in",
                "object": "breakfast cupboard",
                "quote": "I put the tide notebook in the breakfast cupboard.",
            }
        ]
    }
    result = build_bounded_evidence(
        [note], "Where did I put the tide notebook?", "2025-05-04", grounded_atoms=atoms
    )
    assert "breakfast cupboard" in result.evidence
    assert "2025-05-01 (3 days before question)" in result.evidence
    assert note.session_id not in result.evidence
    assert result.atom_stats["exact_unique_turn_atoms"] == 1
    assert all(
        note.turns[e.turn].content[e.start : e.end] == e.quote for e in result.entries
    )
    assert result.estimated_tokens <= 3600
    assert not all(turn.content in result.evidence for turn in note.turns)


def test_future_withdrawn_and_stale_quote_are_excluded_before_ranking():
    original = Session(
        "visible",
        "2025-04-03",
        [
            Turn("user", "River-otter sketches are filed in the green folder."),
            Turn(
                "assistant",
                "The library can lend you a spare portfolio for the much larger ink drawings.",
            ),
        ],
    )
    future = Session(
        "future",
        "2025-07-04",
        [Turn("user", "The later river-otter exhibit is called Marigold Future.")],
    )
    withdrawn = Session(
        "withdrawn",
        "2025-01-01",
        [Turn("user", "The withdrawn river-otter exhibit is called Orchid Secret.")],
    )
    stale_atoms = {
        "visible": [
            {
                "predicate": "stored_in",
                "object": "Cobalt Hidden",
                "quote": "The sketches were placed in Cobalt Hidden.",
            }
        ]
    }
    result = build_bounded_evidence(
        [original, future, withdrawn],
        "Where are the river-otter sketches?",
        "2025-06-01",
        grounded_atoms=stale_atoms,
        excluded_session_ids={"withdrawn"},
        budget=160,
    )
    assert "green folder" in result.evidence
    assert all(e.session == 0 for e in result.entries)
    assert not any(
        name in result.evidence
        for name in ("Marigold Future", "Orchid Secret", "Cobalt Hidden")
    )
    assert not result.atom_stats.get("exact_unique_turn_atoms")


def test_query_variants_add_grounded_matches_and_do_not_enter_the_prompt():
    notes = [
        "The community workshop is booked in the old ticket office.",
        "I labeled five copper plaques for the late evening ceremony called Lantern Crow.",
        "I set the named badges on a tray in the hallway.",
        "I booked the theatre workshop for Tuesday night.",
        "The early train will carry the workshop equipment tomorrow.",
    ]
    sources = [
        Session(
            str(i),
            "2025-10-01",
            [
                Turn("user", note),
                Turn(
                    "assistant",
                    "I will keep that note together with the other documents in a separate envelope until we need it for the meeting.",
                ),
            ],
        )
        for i, note in enumerate(notes)
    ]
    question = "What supplies did I arrange for the workshop?"
    kwargs = dict(as_of="2025-10-03", budget=180)
    first = build_bounded_evidence(sources, question, **kwargs)
    repeated = build_bounded_evidence(
        sources, question, query_variants=[question, "   "], **kwargs
    )
    assert repeated.evidence == first.evidence
    probes = [
        "copper plaques late ceremony Lantern Crow UnrecordedProbe",
        "named badges tray",
    ]
    expanded = build_bounded_evidence(
        sources, question, query_variants=probes, **kwargs
    )
    assert (
        "copper plaques" not in first.evidence and "copper plaques" in expanded.evidence
    )
    assert (
        "UnrecordedProbe" not in expanded.evidence and expanded.estimated_tokens <= 180
    )
    withdrawn = build_bounded_evidence(
        sources, question, query_variants=probes, excluded_session_ids={"1"}, **kwargs
    )
    assert "copper plaques" not in withdrawn.evidence


def test_competition_export_rejects_wrong_dataset_even_with_optimization(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    dataset = tmp_path / "wrong.json"
    dataset.write_text("[]", encoding="utf-8")
    script = (
        "import sys; from pathlib import Path; "
        "from scripts.bench import build_competition_evidence as exporter; "
        "exporter.DATA = Path(sys.argv[1]); "
        "sys.argv = ['export', '--out', sys.argv[2]]; exporter.main()"
    )
    for optimize in ([], ["-O"]):
        output = tmp_path / ("optimized" if optimize else "normal")
        result = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", *optimize, "-c", script, str(dataset), str(output)],
            cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True,
            encoding="utf-8", timeout=30,
        )
        assert result.returncode != 0
        assert "Dataset SHA-256 does not match the public Oracle benchmark" in result.stderr
        assert not output.exists()
