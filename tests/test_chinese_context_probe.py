"""The public probe checks both positive and abstention paths without a model."""
import json
import socket
import sys

import pytest

from scripts import benchmark_chinese_context as probe


def test_offline_probe_has_fixed_denominators_and_outputs_only_counts(monkeypatch, capsys):
    def fail(*args, **kwargs):
        pytest.fail("synthetic checks must stay offline")

    monkeypatch.setattr(socket, "create_connection", fail)
    monkeypatch.setattr(socket.socket, "connect", fail)
    monkeypatch.setattr(sys, "argv", ["probe", "--strict"])
    probe.main()
    counts = {
        "classifier_read": 12, "classifier_write": 12, "generic_read": 12, "generic_write": 12,
        "no_wrong_choice": 24, "cleared": 48, "english_order": 2, "visible_order": 2, "private_metadata": 4,
        "explicit_person": 32, "unrelated_person": 48, "qualified_scalar": 96, "unchanged_scalar": 52,
        "reported_undated": 48, "reported_with_cue": 240, "resolved_day": 120, "rule_day": 60, "unrelated_day": 960,
    }
    assert json.loads(capsys.readouterr().out) == {k: {"passed": n, "total": n} for k, n in counts.items()}


def test_failed_check_is_counted_and_sets_a_failing_exit_status(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["probe", "--strict"])
    monkeypatch.setattr(probe, "run", lambda: {"visible_order": {"passed": 1, "total": 2}})
    with pytest.raises(SystemExit) as status:
        probe.main()
    assert status.value.code == 1
    assert json.loads(capsys.readouterr().out)["visible_order"] == {"passed": 1, "total": 2}
