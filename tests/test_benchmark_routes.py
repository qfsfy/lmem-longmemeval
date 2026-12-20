"""Offline route checks. Never load credentials from the checkout."""
import argparse
import json
import sys
from types import SimpleNamespace

import pytest

from scripts import benchmark_fact_transfer as probe
from scripts.benchmark_product_oracle import check_benchmark_routes
from systems.config import CODING_BASE_URL, coding_plan_config


@pytest.fixture
def config(monkeypatch):
    monkeypatch.setenv("ZAI_CODING_KEY", "synthetic-generation-secret")
    monkeypatch.setenv("ZHIPU_EMBED_KEY", "synthetic-embedding-secret")
    monkeypatch.delenv("ZHIPU_BASE_URL", raising=False)
    monkeypatch.delenv("ZHIPU_MODEL", raising=False)
    monkeypatch.setattr(probe, "load_env", lambda _: None)


@pytest.mark.parametrize("name,value", [
    ("ZHIPU_BASE_URL", "https://open.bigmodel.cn/api/paas/v4"),
    ("ZHIPU_BASE_URL", CODING_BASE_URL + "/chat/completions"),
    ("ZHIPU_MODEL", "embedding-3"),
    ("ZAI_CODING_KEY", " "),
    ("ZAI_CODING_KEY", "synthetic-embedding-secret"),
])
def test_coding_plan_fails_closed(config, monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError) as exc:
        coding_plan_config()
    assert "secret" not in str(exc.value)


@pytest.mark.parametrize("use_plan", [False, True])
def test_probe_uses_local_by_default_and_explicit_plan(config, tmp_path, monkeypatch, use_plan):
    output = tmp_path / "report.json"
    cases = tmp_path / "cases.json"
    cases.write_text(json.dumps([{"id": "route"}]), encoding="utf-8")
    argv = ["probe", "--cases", str(cases), "--output", str(output)]
    if use_plan:
        argv.append("--coding-plan")
    monkeypatch.setattr(sys, "argv", argv)

    def offline(case, llm, *, detailed_events, repair_replies):
        assert not detailed_events
        assert not repair_replies
        assert llm.api_key == ("ENV:ZAI_CODING_KEY" if use_plan else "local")
        return dict(id=case["id"], status="ok", checks=[True], conflicts=[])

    monkeypatch.setattr(probe, "evaluate", offline)
    probe.main()
    report = json.loads(output.read_bytes())
    assert [row["id"] for row in report["cases"]] == ["route"]
    assert report["endpoint"] == (CODING_BASE_URL if use_plan else "http://127.0.0.1:8321/v1")
    assert report["model"] == ("glm-5.3-flash" if use_plan else "qwen3-4b-instruct-2507")
    assert report["embedding"] == "none"
    assert "secret" not in output.read_text(encoding="utf-8")


def test_missing_default_cases_explains_how_to_supply_them(tmp_path, monkeypatch, capsys):
    # A source release includes the probe but no benchmark conversations.
    monkeypatch.setattr(probe, "__file__", str(tmp_path / "benchmark_fact_transfer.py"))
    output = tmp_path / "report.json"
    monkeypatch.setattr(sys, "argv", ["probe", "--output", str(output), "--coding-plan"])
    monkeypatch.setattr(probe, "load_env", lambda _: pytest.fail("should not load credentials"))
    with pytest.raises(SystemExit) as exc:
        probe.main()
    assert exc.value.code == 2
    error = capsys.readouterr().err
    assert "fact_transfer_zh.json" in error and "--cases" in error
    assert not output.exists()


def test_quantity_probe_cannot_borrow_from_another_option():
    from lmem.memory.events import EventFrame
    from lmem.memory.schema import MemoryCard

    event = EventFrame("ports", items=("1 Major €59", None, "3 Minor €62"))
    card = MemoryCard(kind="atom", content=event.render(), value=event.render(), event=event,
                      assertion_type="assistant_statement")
    claim = {"speaker": "assistant", "item": "Major", "number": "59"}
    assert probe.matches(claim, card)
    assert not probe.matches(dict(claim, number="62"), card)
    assert not probe.matches(dict(claim, number="1"), card)


def test_split_probe_never_sends_the_gold_or_first_transcript(config, tmp_path, monkeypatch):
    from lmem.llm.client import Completion

    seen = []

    def reply(self, *, schema, user, **kwargs):
        seen.append(user)
        record = dict(predicate="rental", object="Cargo bike", quote="Cargo bike") if len(seen) == 1 else (
            dict(predicate="duration", object="Cargo bike | duration=5 days",
                 quote="five days", antecedents=["F0"]))
        data = schema(atoms=[dict(record, kind="event", importance=0.8, date="")])
        return Completion(data=data, text=data.model_dump_json())

    monkeypatch.setattr(probe.ObservedBackend, "complete", reply)
    source, output = tmp_path / "case.json", tmp_path / "report.json"
    source.write_text(json.dumps([dict(id="one", split_at=1, expected=["GOLD"], false=["WRONG"],
                                       turns=[["user", "I rented a Cargo bike."],
                                              ["user", "I had it for five days."]])]))
    monkeypatch.setattr(sys, "argv", ["probe", "--cases", str(source), "--output", str(output)])
    probe.main()
    result = json.loads(output.read_bytes())
    assert len(seen) == 2 and all("GOLD" not in s and "WRONG" not in s for s in seen)
    assert "I rented" not in seen[1] and "Cargo bike" in seen[1]
    assert result["scoring"] == "manual" and "hits" not in result
    case, = result["cases"]
    assert case["remaining_messages"] == 0 and case["status"] == ["ok", "ok"]
    assert {c["session"] for c in case["facts"]} == {"step-0", "step-1"}


def test_split_probe_reports_events_and_order_without_sources(config, tmp_path, monkeypatch):
    from lmem.llm.client import Completion

    seen = []

    def reply(self, *, schema, user, **kwargs):
        assert "replies" in schema.model_json_schema()["properties"]
        seen.append(user)
        if len(seen) == 1:
            data = schema(atoms=[dict(predicate="hired", object="Wagon", quote="hired a wagon",
                                      when="yesterday", fields=["fee=52 EUR"],
                                      kind="event", importance=0.7, date="")])
        else:
            data = schema(atoms=[], replies=[dict(turn=0, topic="Pickup", quote="Cedar",
                                                  items=["Cedar 10:00", "Pine 11:00"])])
        return Completion(data=data, text=data.model_dump_json())

    monkeypatch.setattr(probe.ObservedBackend, "complete", reply)
    source, output = tmp_path / "story.json", tmp_path / "results.json"
    turns = [["user", "Yesterday I hired a wagon for 52 EUR."],
             ["assistant", "Pickup sites are Cedar at 10:00 and Pine at 11:00."]]
    source.write_text(json.dumps([dict(id="one", split_at=1, expected=["GOLD"], turns=turns)]))
    monkeypatch.setattr(sys, "argv", ["probe", "--cases", str(source), "--detailed-events",
                                      "--output", str(output)])
    probe.main()
    result = json.loads(output.read_bytes())
    assert result["detailed_events"] and all("GOLD" not in request for request in seen)
    entry, = result["cases"]
    assert entry["remaining_messages"] == 0 and entry["status"] == ["ok", "ok"]
    user, assistant = sorted(entry["facts"], key=lambda c: c["session"])
    assert user["event_time"] == "2026-09-16" and user["observed_at"] == "2026-09-17"
    assert user["event"]["arguments"][-1] == {"role": "fee", "value": "52 EUR"}
    assert assistant["assertion_type"] == "assistant_statement"
    assert assistant["event"]["items"] == ["Cedar 10:00", "Pine 11:00"]
    assert all(turn[1] not in json.dumps(result) for turn in turns)


def _routes(**kwargs):
    params = dict(api_key_env="ZAI_CODING_KEY", url=CODING_BASE_URL + "/",
                  judge_api_key_env=None, judge_url=None, embed_api_key_env="ZHIPU_EMBED_KEY")
    check_benchmark_routes(argparse.ArgumentParser(), SimpleNamespace(**{**params, **kwargs}))


def test_oracle_preserves_separate_and_local_routes(config):
    _routes()
    _routes(judge_api_key_env="ZAI_CODING_KEY")
    _routes(api_key_env=None, url="http://localhost:9090/v1", judge_api_key_env="JUDGE_KEY",
            judge_url="https://example.org/v1")


@pytest.mark.parametrize("options", [
    dict(api_key_env="ZHIPU_EMBED_KEY"),
    dict(judge_api_key_env="zhipu_embed_key"),
    dict(embed_api_key_env="ZAI_CODING_KEY"),
    dict(url="https://open.bigmodel.cn/api/paas/v4"),
    dict(judge_api_key_env="ZAI_CODING_KEY", judge_url="https://example.org/v1"),
])
def test_oracle_blocks_crossed_credentials(config, options):
    with pytest.raises(SystemExit) as exc:
        _routes(**options)
    assert exc.value.code == 2


def test_alias_does_not_turn_embedding_credential_into_reader_key(config, monkeypatch, capsys):
    monkeypatch.setenv("OLD_READER", "synthetic-embedding-secret")
    with pytest.raises(SystemExit):
        _routes(api_key_env="OLD_READER")
    assert "secret" not in capsys.readouterr().err


@pytest.mark.parametrize("value,expected", [
    ("A | 4 kg", True), ("A | ４ kg", True), ("A | 14 kg", False),
    ("A | 4.5 kg", False), ("A | 0.4 kg", False), ("B | 4 kg", False),
])
def test_literal_pair_needs_whole_number_and_source_speaker(value, expected):
    check = dict(speaker="user", item="A", number="4")
    card = SimpleNamespace(assertion_type="fact", content=value)
    assert probe.matches(check, card) == expected
    card.assertion_type = "assistant_statement"
    assert not probe.matches(check, card)
