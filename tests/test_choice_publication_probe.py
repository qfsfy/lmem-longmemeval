"""The offline probe distinguishes a repaired event from a successful model call."""
from collections import Counter
from dataclasses import replace
from itertools import chain
import sys

import pytest

from scripts import benchmark_choice_publication as probe


def test_probe_exercises_every_claim_and_both_storage_modes():
    names = list(probe.name_trials())
    dates = list(probe.date_trials())
    assert Counter(t.group for t in names) == dict(alternate=64, literal=64, expected=64,
                                                  unrelated=64, attribute=64)
    assert Counter(t.group for t in dates) == dict(dated=144, undated=48, controls=312)
    for minutes in (0, 30):
        controls = []
        sample = {t.group: t for t in chain(names, dates) if t.minutes == minutes}
        for trial in sample.values():
            assert probe.check(trial, controls)
        assert len(controls) == 1
        disputed = sample["alternate"]
        assert not probe.check(replace(disputed, target=disputed.reported), controls)
        assert not probe.check(replace(sample["undated"], when="2031-12-29"), controls)


@pytest.mark.parametrize("flags", [["--strict"], ["--control-sha256", "0" * 64]])
def test_missing_group_or_changed_controls_fail_the_cli(monkeypatch, flags):
    monkeypatch.setattr(sys, "argv", ["probe", *flags])
    monkeypatch.setattr(probe, "run", lambda: dict(
        results={"dated": {"total": 144, "passed": 144}}, controls=312, control_sha256="1" * 64))
    with pytest.raises(SystemExit) as exc:
        probe.main()
    assert exc.value.code == 1
