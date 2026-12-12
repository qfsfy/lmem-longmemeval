"""Offline round trips for the shared retention policy and desktop state."""

import json

import pytest

from lmem import settings
from lmem.runtime import RuntimeConfig
from lmem.ui.app import _source_policy


@pytest.mark.parametrize(("minutes", "notice"), [
    (0, "立即清除"), (1, "暂存 1 分钟"), (30, "暂存 30 分钟"),
    (10080, "暂存 10080 分钟"), (None, "不设到期时间"),
])
def test_retention_round_trip_preserves_legacy_excerpt_preference(tmp_path, minutes, notice):
    path = tmp_path / "shared.json"
    settings.patch_document({"memory": {"source_excerpts": True}}, path, env={})
    settings.patch_document({"memory": {
        "source_retention_minutes": minutes, "source_recall": False,
    }}, path, env={})
    raw = json.loads(path.read_text(encoding="utf-8"))["memory"]
    assert ("source_retention_minutes" in raw) == (minutes != 30)
    assert raw["source_recall"] is False
    doc = settings.load_document(path, env={}).document
    assert doc["memory"]["source_excerpts"] is True
    assert doc["memory"]["source_retention_minutes"] == minutes
    doc["storage"]["path"] = ":memory:"
    with RuntimeConfig.from_document(doc, env={}).create_memory() as memory:
        assert memory.source_retention_minutes == minutes
        assert not memory.source_recall
        assert memory.source_excerpts is (minutes != 0)
        assert notice in _source_policy(memory)
        assert ("24 小时" in _source_policy(memory)) is (minutes is not None)
        if minutes is None:
            assert "相关历史归档" in _source_policy(memory)


@pytest.mark.parametrize("value", [True, False, -1, 10081, 2.5, "30", {}])
def test_retention_must_be_whole_minutes_or_null(value):
    with pytest.raises(settings.ConfigValidationError):
        settings.validate_document({"memory": {"source_retention_minutes": value}})


@pytest.mark.parametrize("value", [0, 1, None, "false"])
def test_source_recall_must_be_boolean(value):
    with pytest.raises(settings.ConfigValidationError):
        settings.validate_document({"memory": {"source_recall": value}})


def test_derived_only_overrides_retention_and_recall():
    cfg = RuntimeConfig.from_document({
        "memory": {"derived_only": True, "source_retention_minutes": None},
        "storage": {"path": ":memory:"},
    }, env={})
    with cfg.create_memory() as memory:
        assert memory.source_retention_minutes == 0
        assert not memory.source_recall
        assert "不保存会话原文" in _source_policy(memory)


def test_desktop_reports_running_policy_until_restart(tmp_path, monkeypatch):
    from systems import config
    from lmem import apiprofiles, desktop

    monkeypatch.setattr(config, "load_env", lambda *_: None)
    monkeypatch.setattr(config, "load_checkout_env", lambda *_: None)
    monkeypatch.setattr(apiprofiles, "_STATE", None)
    for name in ("LMEM_SPACE", "LMEM_STORE", "LMEM_LISTEN_DIR", "LMEM_CONFIG", "LMEM_LLM", "LMEM_EMBED"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LMEM_DATA_DIR", str(tmp_path))
    path = tmp_path / "shared.json"
    settings.patch_document({"storage": {"path": str(tmp_path / "private.sqlite3")}}, path, env={})
    stored = json.loads(path.read_text(encoding="utf-8"))["memory"]
    assert "source_recall" not in stored and "source_retention_minutes" not in stored
    state = desktop.State(config_path=path)
    try:
        state.start()
        draft = state.config_snapshot()
        draft["document"]["memory"]["source_retention_minutes"] = 0
        assert state.save_config(draft)["restart_required"]
        before = state.snapshot()
        assert before["source_retention_minutes"] == 30 and before["source_recall"]
        state.start()
        after = state.snapshot()
        assert after["source_retention_minutes"] == 0 and not after["source_recall"]
        assert state.config_snapshot()["document"]["memory"]["source_recall"] is True
    finally:
        state.close()
