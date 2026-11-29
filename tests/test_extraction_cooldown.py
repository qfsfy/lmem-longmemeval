"""A single response can fail extraction while its endpoint remains healthy."""

from collections import deque

import pytest

from lmem.llm.client import BaseBackend, Completion, OperationBudgetExceeded
from lmem.memory.schema import Session, Turn
from lmem.runtime import FallbackConfig
from systems.interactive import InteractiveMemory, LLMChoice


class ScriptedBackend(BaseBackend):
    def __init__(self, *responses):
        self.responses = deque(responses)
        self.calls = 0

    def complete(self, *, task, schema, **kwargs):
        assert task == "extract" and kwargs["fast_fail"]
        self.calls += 1
        result = self.responses.popleft()
        if isinstance(result, Exception):
            raise result
        if result == "truncated":
            return Completion(text='{"atoms":[', finish_reason="length")
        if result == "ungrounded":
            obj = {"predicate": "pet", "object": "otter", "quote": "absent quotation",
                   "kind": "fact", "date": "", "importance": 0.8}
            return Completion(data=schema.model_validate({"atoms": [obj]}))
        return Completion(data=schema.model_validate({"atoms": []}))


def session(sid):
    return Session(sid, "2026-11-01", [Turn("user", "I ride my bicycle to work.")])


def memory(primary, backup=None):
    fallback = FallbackConfig(enabled=backup is not None, base_url="http://backup.invalid",
                              model="backup")
    mem = InteractiveMemory(llm=LLMChoice("openai", "primary", "http://primary.invalid"),
                            backend=primary, fallback=fallback, derived_only=True)
    if backup is not None:
        mem._fallback_instance = backup
    return mem


@pytest.mark.parametrize("reason", ["truncated", "ungrounded"])
def test_next_session_calls_primary_after_response_failure(reason):
    primary = ScriptedBackend(reason, "ok")
    with memory(primary) as mem:
        first = mem.ingest_session(session("first"))
        second = mem.ingest_session(session("next"))
        assert first["primary_extract_status"] == reason
        assert (primary.calls, second["primary_extract_status"]) == (2, "valid_empty")


def test_backup_can_process_a_new_session_after_truncation():
    primary = ScriptedBackend(ConnectionError("unavailable"))
    backup = ScriptedBackend("truncated", "ok")
    with memory(primary, backup) as mem:
        first = mem.ingest_session(session("first"))
        second = mem.ingest_session(session("next"))
        assert first["fallback_extract_status"] == "truncated"
        assert (backup.calls, second["fallback_extract_status"]) == (2, "valid_empty")
        assert primary.calls == 1


def test_network_failure_on_backup_is_not_cleared_by_primary_success():
    primary = ScriptedBackend("truncated", "ok", "ungrounded")
    backup = ScriptedBackend(TimeoutError("network timeout"))
    with memory(primary, backup) as mem:
        results = [mem.ingest_session(session(str(i))) for i in range(3)]
        assert [r["primary_extract_status"] for r in results] == ["truncated", "valid_empty", "ungrounded"]
        assert (primary.calls, backup.calls) == (3, 1)


def test_session_budget_never_trips_primary_or_backup_circuit():
    primary = ScriptedBackend(OperationBudgetExceeded(), "ungrounded")
    backup = ScriptedBackend(OperationBudgetExceeded(), "ok")
    with memory(primary, backup) as mem:
        first = mem.ingest_session(session("first"))
        second = mem.ingest_session(session("next"))
        assert first["primary_extract_status"] == first["fallback_extract_status"] == "operation_budget_exhausted"
        assert (primary.calls, backup.calls, second["fallback_extract_status"]) == (2, 2, "valid_empty")


@pytest.mark.parametrize("overrides,expected", [
    ({"llm_timeout_s": "450", "index_wait_s": "45"},
     {"llm_timeout_s": 450.0, "index_wait_s": 45.0}),
    ({"operation_timeout_s": "0.05", "embedding_timeout_s": "600", "index_wait_s": "600"},
     {"operation_timeout_s": 0.05, "embedding_timeout_s": 600.0, "index_wait_s": 600.0}),
    ({"llm_timeout_s": "601", "index_wait_s": "45"}, {}),
    ({"llm_timeout_s": "0"}, {}),
    ({"llm_timeout_s": "nan"}, {}),
    ({"index_wait_s": "inf"}, {}),
    ({"llm_timeout_s": "invalid", "index_wait_s": "45"}, {}),
    ({"index_retry_min_s": "100"}, {}),
    ({"index_retry_min_s": "0"}, {}),
    ({"index_retry_min_s": "100", "index_retry_max_s": "120"},
     {"index_retry_min_s": 100.0, "index_retry_max_s": 120.0}),
    ({"llm_cooldown_s": "0", "embedding_cooldown_s": "86400", "index_wait_s": "0"},
     {"llm_cooldown_s": 0.0, "embedding_cooldown_s": 86400.0, "index_wait_s": 0.0}),
    ({"llm_timeout_s": "  ", "index_wait_s": " 45 "}, {"index_wait_s": 45.0}),
])
def test_legacy_and_shared_settings_resolve_resilience_identically(tmp_path, overrides, expected):
    from dataclasses import asdict
    from lmem.runtime import ResilienceConfig, RuntimeConfig

    values = {"LMEM_DATA_DIR": str(tmp_path), "LMEM_STORE": ":memory:"}
    values.update({"LMEM_" + key.upper(): value for key, value in overrides.items()})
    legacy = RuntimeConfig.from_env(env=values)
    migrated = RuntimeConfig.load(config_path=tmp_path / "settings.json", env=values)
    wanted = {**asdict(ResilienceConfig()), **expected}
    assert asdict(legacy.resilience) == wanted
    assert asdict(migrated.resilience) == wanted
    assert not (tmp_path / "settings.json").exists()
