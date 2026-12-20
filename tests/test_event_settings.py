"""The optional extra pass remains independent of retention and query-time source access."""

import json

import pytest

from lmem import settings
from lmem.llm.client import MockBackend
from lmem.runtime import RuntimeConfig
from systems.config import ModelConfig
from systems.reply_repair import MissingReplies


def test_reply_repair_config_is_explicit_and_can_be_rolled_back(tmp_path):
    path = tmp_path / "lmem.json"
    doc = settings.default_document()
    doc["storage"]["path"] = str(tmp_path / "config-test.sqlite3")
    doc["memory"].update(source_retention_minutes=0, source_recall=False)
    assert doc["memory"]["repair_replies"] is False
    for enabled in (True, False):
        doc["memory"]["repair_replies"] = enabled
        settings.save_document(doc, path=path, env={})
        settings_file = json.loads(path.read_bytes())
        assert settings_file["memory"].get("repair_replies") is (True if enabled else None)
        cfg = RuntimeConfig.load(config_path=path, env={})
        assert cfg.memory.repair_replies is enabled
        with cfg.create_memory(embed_tier="none") as engine:
            assert engine.repair_replies is enabled
            assert not engine.source_recall and not engine.source_retention_minutes


def test_reject_an_ambiguous_reply_repair_setting():
    doc = settings.default_document()
    doc["memory"]["repair_replies"] = "false"
    with pytest.raises(settings.ConfigValidationError):
        settings.validate_document(doc)


def test_no_fabricated_options_from_offline_extractor():
    reply = MockBackend().complete(
        task="extract",
        schema=MissingReplies,
        model_cfg=ModelConfig(name="mock"),
        extra={"turns": [{"role": "assistant", "content": "1. A\n2. B"}]},
    )
    assert isinstance(reply.data, MissingReplies)
    assert reply.data.topic == "" and not reply.data.entries
