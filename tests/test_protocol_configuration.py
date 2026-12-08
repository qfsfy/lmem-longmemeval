"""Protocol choices survive the CLI, desktop, stored JSON, and MCP connection snapshot."""
import json
from html.parser import HTMLParser
from pathlib import Path

import pytest

from lmem import apiprofiles, settings
from lmem.cli import build_parser
from lmem.protocols import API_EMBED_TIERS, EMBED_TIERS, LLM_PROTOCOLS
from lmem.runtime import RuntimeConfig, connection_env


class ProtocolMenus(HTMLParser):
    def __init__(self):
        super().__init__()
        self.active = None
        self.choices = {}

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "select":
            self.active = attrs.get("id")
        if tag == "option" and self.active:
            self.choices.setdefault(self.active, set()).add(attrs.get("value"))

    def handle_endtag(self, tag):
        if tag == "select":
            self.active = None


def test_new_configuration_menus_and_schema_match_supported_protocols():
    menus = ProtocolMenus()
    root = Path(__file__).resolve().parents[1]
    menus.feed((root / "src/lmem/webui/index.html").read_text("utf8"))
    assert menus.choices["pf-protocol"] == menus.choices["fb-protocol"] == set(LLM_PROTOCOLS)
    assert menus.choices["embed-tier"] == {"none", *API_EMBED_TIERS}
    assert {v for v, _ in apiprofiles.EMBED_TIERS} == menus.choices["embed-tier"]
    assert settings.schema_document() == json.loads((root / "src/lmem/schemas/config.schema.json").read_text("utf8"))
    for tier in EMBED_TIERS:
        assert settings.validate_document({"embedding": {"tier": tier}})["embedding"]["tier"] == tier


@pytest.mark.parametrize("protocol", LLM_PROTOCOLS)
def test_remote_choices_round_trip_to_prepared_runtime_and_snapshot(tmp_path, protocol, monkeypatch):
    from lmem import runtime
    from types import SimpleNamespace
    config_path = tmp_path / "settings.json"
    cli = build_parser().parse_args(["serve", "--llm", protocol, "--embed", "gemini"])
    assert (cli.llm, cli.embed) == (protocol, "gemini")
    document = settings.default_document()
    profile = dict(name="selected", protocol=protocol, base_url="https://example.test/gateway",
                   model="my-model", api_key="ENV:MY_TEST_KEY", extra_body={"reasoning_effort": "low"})
    document.update(active_profile="selected", profiles=[profile],
                    fallback=dict(enabled=True, protocol="ollama", model="other", base_url="http://localhost:11434"),
                    embedding=dict(tier="gemini", model="vectors", base_url="https://example.test/v1beta"))
    settings.save_document(document, config_path)
    config = RuntimeConfig.load(config_path=config_path, env={})
    monkeypatch.setattr(runtime, "create_memory", lambda **kw: SimpleNamespace(**kw))
    memory = config.create_memory()
    assert (memory.llm.protocol, memory.embed.tier, memory.fallback.protocol) == (protocol, "gemini", "ollama")
    assert memory.llm.extra_body == {"reasoning_effort": "low"}
    snapshot = RuntimeConfig.load(config_path=connection_env(config, snapshot=True)["LMEM_CONFIG"], env={})
    assert snapshot.protocol == protocol and snapshot.extra_body == config.extra_body
    assert snapshot.fallback == config.fallback and snapshot.embed_model == "vectors"


@pytest.mark.parametrize("changed", [{"base_url": "https://other.test/v1"}, {"protocol": "gemini"}])
def test_cli_endpoint_override_does_not_move_credentials_or_options(tmp_path, changed):
    doc = settings.default_document()
    doc["profiles"][0].update(protocol="openai", base_url="https://original.test/v1", api_key="private",
                              extra_body={"reasoning_effort": "low"})
    config = RuntimeConfig.from_document(doc, config_path=tmp_path/"config.json", overrides=changed, env={})
    assert not config.api_key and not config.extra_body
    same = RuntimeConfig.from_document(doc, overrides={"base_url": "https://original.test/v1/"}, env={})
    assert same.api_key == "private"


def test_request_extensions_cannot_hide_authentication_in_a_public_export():
    doc = settings.default_document()
    doc["profiles"][0]["extra_body"] = {"headers": {"x-goog-api-key": "my-secret"}}
    with pytest.raises(settings.ConfigValidationError) as error:
        settings.validate_document(doc)
    assert "my-secret" not in str(error.value)


@pytest.mark.parametrize("tier", API_EMBED_TIERS)
def test_desktop_embedding_drafts_use_their_own_protocol_and_key(tmp_path, monkeypatch, tier):
    from lmem.desktop import State
    from systems import model_catalog
    monkeypatch.setattr(apiprofiles, "_STATE", tmp_path/"profiles.json")
    monkeypatch.setenv("LMEM_LISTEN_DIR", str(tmp_path/"listen"))
    state = State(store_path=str(tmp_path/"store.sqlite3"))
    try:
        state.set_embed(tier, {"base_url":"https://host.test/gw", "model":"vectors", "api_key":"private"})
        calls = []
        monkeypatch.setattr(model_catalog, "discover_models", lambda *args: calls.append(args) or {})
        draft = {"purpose":"embedding", "protocol":tier, "base_url":"https://host.test/gw"}
        state.list_models(draft)
        assert calls[-1] == (tier, draft["base_url"], "private")
        state.list_models({**draft, "protocol":"anthropic"})
        assert calls[-1][-1] is None
        assert "private" not in json.dumps(state.snapshot())
    finally:
        state.close()
