"""Round trips, split integrity, disclosure and fail-closed behavior of Oracle snapshots."""
import json
import socket
import sys
from dataclasses import asdict, fields
from types import SimpleNamespace

import httpx
import pytest

from lmem.llm.client import MockBackend, OpenAICompatBackend
from lmem.memory.schema import MemoryCard
from scripts import benchmark_product_oracle as cli
from scripts import compare_event_snapshots as compare_events
from scripts import oracle_snapshot as snap


def read(path):
    return json.loads(path.read_bytes())


def blocked(*a, **kw):
    pytest.fail("unexpected inference, write or network access")


@pytest.fixture
def sample(tmp_path, monkeypatch):
    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(httpx.Client, "send", blocked)
    monkeypatch.setattr(sys, "path", sys.path[:])
    rows = [
        dict(question_id="private-id", question_type="single-session-user", question_date="2025/01/03",
             question="我现在住在上海吗？", answer="ReferenceOnly42", haystack_session_ids=["answer_unique"],
             haystack_dates=["2025/01/01"],
             haystack_sessions=[[dict(role="user", content="我现在住在上海。我喜欢跳舞。RawSentence999!", has_answer=True)]]),
        dict(question_id="private-id_abs", question_type="single-session-user", question_date="2025/01/04",
             question="Where did I go to school?", answer="Unknown", haystack_session_ids=["answer_unique"],
             haystack_dates=["2025/01/01"], haystack_sessions=[[dict(role="user", content="?", has_answer=False)]]),
    ]
    file = tmp_path / "input.json"
    file.write_text(json.dumps(rows), encoding="utf-8")
    base = tmp_path / "base"

    def run(*opts, result=None):
        args = ["bench", "snapshot" if result is None else "snapshot-replay", "--data", str(file),
                "--out", str(base), *opts]
        if result is not None:
            args += ["--results", str(tmp_path / result)]
        monkeypatch.setattr(sys, "argv", args)
        cli.main()
        return tmp_path / result if result else base

    return run


def test_full_checkpoint_and_offline_replay(sample, monkeypatch):
    base = sample("--snapshot-embedding", "hash")
    frozen = {p: p.read_bytes() for p in base.rglob("*") if p.is_file()}
    manifest = read(base / "manifest.json")
    digest = (base / "manifest.sha256").read_text().strip()
    assert manifest["dimensions"] == 128
    assert manifest["config"]["reader"]["max_tokens"] == 400
    assert manifest["config"]["source_excerpts"] is False
    assert manifest["packets"][0]["id"] == "private-id"
    packet = read(base / "private/0000.json")
    assert packet["cards"] and packet["extraction"][0]["atoms"]
    assert all(set(card) == {f.name for f in fields(MemoryCard)} for card in packet["cards"])
    assert all(set(loc) == set(snap.LOCATOR) for locs in packet["refs"].values() for loc in locs)
    assert packet["retrieval"]["dense"] and packet["retrieval"]["lexical"]
    assert packet["retrieval"]["final"] and packet["metrics"]["covered"] == 1
    assert not read(base / "private/0001.json")["retrieval"]["final"]
    assert read(base / "report.json")["stages"]["reader"]["calls"] == 2
    for p, contents in frozen.items():
        if p.suffix == ".json":
            for text in ("RawSentence999", "我现在住在上海。", "answer_unique", "ReferenceOnly42"):
                assert text not in contents.decode()
    for text in ("private-id", "上海", "school", "hypothesis", "question_id"):
        assert text not in (base / "report.json").read_text(encoding="utf-8")

    monkeypatch.setattr(snap, "_test_vector", blocked)
    monkeypatch.setattr(MockBackend, "complete", blocked)
    monkeypatch.setattr(snap.interactive.InteractiveMemory, "ingest_session", blocked)
    replay = sample("--snapshot-sha256", digest, result="same")
    assert read(replay / "manifest.json")["base_sha256"] == digest
    assert all(p.read_bytes() == original for p, original in frozen.items())
    for f in ("0000.json", "0001.json"):
        a, b = (read(d / "private" / f) for d in (base, replay))
        assert a["metrics"] == b["metrics"]
        assert b["reader"]["reused"] and a["reader"]["hypothesis"] == b["reader"]["hypothesis"]
        assert a["retrieval"]["final"] == b["retrieval"]["final"]
        assert a["retrieval"]["dense"] == b["retrieval"]["dense"]
    report = read(replay / "report.json")
    assert report["answerable"]["paired_first"] == {"gained": 0, "lost": 0, "p": 1.0}
    assert all(not report["stages"][name].get("calls") for name in ("reader", "write", "vectors", "judge"))


@pytest.mark.parametrize("filename", ["manifest.json", "report.json", "private/0000.f32", "private/0001.json"])
def test_refuse_corrupt_checkpoint_before_inference(sample, monkeypatch, filename):
    base = sample("--snapshot-embedding", "hash")
    path = base / filename
    path.write_bytes(path.read_bytes() + b" ")
    monkeypatch.setattr(MockBackend, "complete", blocked)
    with pytest.raises(ValueError, match="checksum mismatch"):
        sample("--typed-memory", result="replay")


def test_refuse_split_dataset_pin_model_and_overwrite(sample, tmp_path):
    sample()
    with pytest.raises(FileExistsError):
        sample()
    with pytest.raises(ValueError, match="digest mismatch"):
        sample("--snapshot-sha256", "0" * 64, result="pin")
    with pytest.raises(ValueError, match="split or ordering"):
        sample("--question-id", "private-id_abs", "--question-id", "private-id", result="split")
    with pytest.raises(ValueError, match="model mismatch"):
        sample("--snapshot-llm", "openai", result="swap")
    with pytest.raises(ValueError, match="pinned embedding cache"):
        sample("--embed-model", "another", result="remap")
    file = tmp_path / "input.json"
    file.write_bytes(file.read_bytes().replace(b"2025/01/03", b"2025/01/09"))
    with pytest.raises(ValueError, match="dataset"):
        sample(result="changed")


def test_replay_is_paired_and_uses_only_frozen_vectors(sample, monkeypatch):
    sample("--snapshot-embedding", "hash")
    monkeypatch.setattr(snap, "_test_vector", blocked)
    replay = sample("--typed-memory", "--evidence-tokens", "2000", result="different")
    manifest = read(replay / "manifest.json")
    assert manifest["config"]["typed_memory"] and manifest["config"]["evidence_tokens"] == 2000
    report = read(replay / "report.json")
    assert report["answerable"]["changed_prompts"] == 1
    assert report["stages"]["reader"]["calls"] == 1
    assert "passed" not in report["answerable"]



def test_live_protocol_from_mock_transport_and_offline_refusal(sample, monkeypatch):
    """No sockets. Exercise the real writer, embedding client, reader and alternate judge."""
    reader_key, judge_key, embed_key = ("unshared-credential-" + s for s in ("llm", "judge", "embed"))
    for key, value in zip(("TEST_READER", "TEST_JUDGE", "TEST_EMBED"), (reader_key, judge_key, embed_key)):
        monkeypatch.setenv(key, value)
    calls = []

    def respond(client, request, **kw):
        body = json.loads(request.content)
        calls.append(body["model"])
        usage = {"prompt_tokens": 9, "completion_tokens": 3, "total_tokens": 12}
        if body["model"] == "toy-vector":
            assert request.headers["authorization"] == "Bearer " + embed_key
            return httpx.Response(200, request=request, json={"usage": usage, "data": [
                {"index": i, "embedding": [0.7, 0.2]} for i in range(len(body["input"]))]})
        assert body["model"] == "toy-judge"
        assert request.headers["authorization"] == "Bearer " + judge_key
        assert request.url.host == "judge.invalid"
        return httpx.Response(200, request=request, json={
            "usage": usage, "choices": [{"message": {"content": "yes"}}]})

    def chat(cfg, body, **kw):
        assert cfg.api_key() == reader_key and kw["max_attempts"] == 1
        if body.get("extra_body"):
            assert body["max_tokens"] == 400 and body["extra_body"]["reasoning_effort"] == "low"
            assert body["response_format"] == {"type": "json_object"}
            assert body["temperature"] == 0
            text = '{"answer":"上海","abstained":false}'
        else:
            assert body["model"] == "toy-reader"
            text = json.dumps({"atoms": [{"predicate": "lives_in", "object": "上海", "kind": "profile",
                                          "date": "", "quote": "我现在住在上海", "importance": 0.8}]})
        return SimpleNamespace(usage=SimpleNamespace(prompt_tokens=9, completion_tokens=3), choices=[
            SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=text))])

    monkeypatch.setattr(httpx.Client, "send", respond)
    monkeypatch.setattr(OpenAICompatBackend, "_client", lambda self, cfg: cfg)
    monkeypatch.setattr(OpenAICompatBackend, "_create_with_retry", staticmethod(chat))
    opts = ["--snapshot-llm", "openai", "--model", "toy-reader", "--url", "https://reader.invalid/v1",
            "--api-key-env", "TEST_READER", "--judge-url", "https://judge.invalid/v1",
            "--judge-model", "toy-judge", "--judge-api-key-env", "TEST_JUDGE"]
    base = sample("--question-id", "private-id", *opts, "--reader-effort", "low",
                  "--snapshot-embedding", "openai", "--embed-url", "https://embed.invalid/v1",
                  "--embed-model", "toy-vector", "--embed-api-key-env", "TEST_EMBED")
    stats = read(base / "report.json")
    assert stats["answerable"]["passed"] == 1
    for stage in ("reader", "judge", "vectors", "write"):
        assert stats["stages"][stage]["total_tokens"] > 0
    assert calls.count("toy-judge") == 1 and calls.count("toy-vector") == 2
    for path in base.rglob("*.json"):
        assert not any(key in path.read_text(encoding="utf-8") for key in
                       (reader_key, judge_key, embed_key, "judge.invalid", "reader.invalid", "embed.invalid"))
    monkeypatch.setattr(httpx.Client, "send", blocked)
    replay = sample(result="offline")
    report = read(replay / "report.json")
    assert report["answerable"]["paired_answers"]["n"] == 1
    assert all(cost["calls"] == 0 for cost in report["stages"].values())
    paired = compare_events.compare(base.parent / "input.json", base, replay)
    assert paired["all"] == paired["single-session-user"]
    assert paired["all"]["before"] == paired["all"]["after"] == 1
    assert paired["all"]["cluster_ci95_pp"] is None
    assert paired["all"]["identical"] == 1
    assert not any(s in json.dumps(paired) for s in (reader_key, judge_key, "private-id", "toy-judge"))
    with_values = compare_events.compare(base.parent / "input.json", base, replay, measurements=True)
    literals = with_values.pop("measurements")
    assert paired == with_values
    assert literals["before"] == literals["after"]
    assert "private-id" not in json.dumps(literals)
    with pytest.raises(ValueError, match="pin mismatch"):
        compare_events.compare(base.parent / "input.json", base, replay, before_pin="0" * 64)
    with pytest.raises(ValueError, match="Changed reader request"):
        sample("--typed-memory", result="refuse")
    with pytest.raises(ValueError, match="Judge model or endpoint mismatch"):
        sample(*opts, "--judge-model", "other", result="mismatch")


def test_reject_unbound_source_and_input_swap(sample, tmp_path):
    base = sample("--snapshot-embedding", "hash")
    row = read(tmp_path / "input.json")[0]
    data = read(base / "private/0000.json")
    cards = snap.validate(data, row)
    spec = read(base / "manifest.json")["config"]["embedding"]
    for changed, question in ((spec, "Another question"), (dict(spec, model="renamed"), row["question"])):
        with pytest.raises(ValueError, match="Vector model, input or order mismatch"):
            snap.vectors(base / "private/0000.f32", cards, question, changed, None, data["vectors"])
    atom = data["extraction"][0]["atoms"][0]
    atom["quote"] = "RawSentence999"
    with pytest.raises(ValueError, match="Unexpected extraction field"):
        snap.validate(data, row)
    del atom["quote"]
    loc = next(iter(data["refs"].values()))[0]
    loc["turn_index"] = -1
    with pytest.raises(ValueError, match="Source locator"):
        snap.validate(data, row)
    loc["turn_index"] = 0
    data["cards"][0]["value"] = "我现在住在上海。"
    with pytest.raises(ValueError, match="Transcript text"):
        snap.validate(data, row)


def test_refuse_echoed_credentials(tmp_path):
    key = 'synthetic"token'
    dst = tmp_path / "out.json"
    with pytest.raises(ValueError, match="Credential"):
        snap._save(dst, {"result": key}, SimpleNamespace(api_key=key))
    assert not dst.exists()


def test_event_checkpoint_round_trip_and_pre_frame_snapshot():
    from lmem.memory.events import EventFrame
    from lmem.memory.store import MemoryStore

    reply = EventFrame("places", items=("garden", None, "museum"))
    event = EventFrame.from_fields("class", ["with=Kai", "with=Rae"], "yesterday")
    with MemoryStore(":memory:") as store:
        for value in (event, reply):
            store.add_card(MemoryCard("atom", value.render(), value=value.render(), event=value))
        store.add_card(MemoryCard("profile", "city", value="Paris"))
        cards = store.all_cards()
    packet = json.loads(json.dumps(dict(cards=[asdict(c) for c in cards], atom_meta=[])))
    # Early event checkpoints predate the optional list position metadata.
    for row in packet["cards"][:2]:
        row["event"].pop("group", None)
        row["event"].pop("layout", None)
    packet["cards"][-1].pop("event")
    with snap.interactive.InteractiveMemory(store_path=":memory:") as memory:
        snap.restore(memory, packet, [MemoryCard(**c) for c in packet["cards"]])
        assert [c.event for c in memory.store.all_cards()] == [event, reply, None]
    assert "group" not in packet["cards"][0]["event"]
    packet["cards"][1]["event"]["group"] = [1, 2]
    with snap.interactive.InteractiveMemory(store_path=":memory:") as memory:
        with pytest.raises(ValueError, match="differs from checkpoint"):
            snap.restore(memory, packet, cards)
    packet["cards"][1]["event"].pop("group")
    packet["cards"][0]["content"] = "changed since validation"
    with snap.interactive.InteractiveMemory(store_path=":memory:") as memory:
        with pytest.raises(ValueError, match="differs from checkpoint"):
            snap.restore(memory, packet, cards)


@pytest.mark.parametrize("option", ["detailed_events", "repair_replies"])
def test_checkpoint_erases_source_before_retrieval(sample, monkeypatch, option):
    capture = snap.capture
    retrieve = snap.retrieve
    seen = []

    def write(memory, row):
        assert set(row) <= {"haystack_session_ids", "haystack_dates", "haystack_sessions"}
        assert all(set(turn) <= {"role", "content"} for turns in row["haystack_sessions"] for turn in turns)
        return capture(memory, row)

    def inspect(memory, row, embedder):
        assert set(row) == {"question", "question_date"}
        assert getattr(memory, option)
        assert not memory.source_recall and memory.source_retention_minutes == 0
        for table in ("source_messages", "source_spans", "source_revisions", "memory_evidence"):
            assert not memory.store.conn.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone()
        seen.append(row["question"])
        return retrieve(memory, row, embedder)

    monkeypatch.setattr(snap, "capture", write)
    monkeypatch.setattr(snap, "retrieve", inspect)
    root = sample("--" + option.replace("_", "-"))
    assert read(root / "report.json")["profile"]["cold_reader"]
    config = read(root / "manifest.json")["config"]["writer"]
    assert config[option] and config["source_retention_minutes"] == 0
    sample(result="replay")
    assert len(seen) == 4


@pytest.mark.parametrize("insert", [
    "INSERT INTO source_spans VALUES('unexpected', 'm', 0, 1)",
    "INSERT INTO pending_inputs(pending_id, quote) VALUES('unexpected', 'unresolved note')",
    "INSERT INTO source_heads(session_id, revision_id) VALUES('unexpected', 'head')",
])
def test_initial_snapshot_rejects_a_contaminated_reader_before_vectorization(sample, monkeypatch, insert):
    restore = snap.restore

    def contaminate(memory, data, cards):
        restore(memory, data, cards)
        memory.store.conn.execute(insert)

    monkeypatch.setattr(snap, "restore", contaminate)
    monkeypatch.setattr(snap, "vectors", blocked)
    with pytest.raises(ValueError, match="source records"):
        sample("--snapshot-embedding", "hash")


@pytest.mark.parametrize("entry", [("unresolved note", ""), ("", "source-bearing explanation")])
def test_snapshot_capture_refuses_unexpired_pending_text(sample, monkeypatch, entry):
    ingest = snap.interactive.InteractiveMemory.ingest_session

    def contaminate(memory, session):
        status = ingest(memory, session)
        memory.store.conn.execute(
            "INSERT INTO pending_inputs(pending_id, quote, reason) VALUES('unexpected', ?, ?)", entry
        )
        return status

    monkeypatch.setattr(snap.interactive.InteractiveMemory, "ingest_session", contaminate)
    monkeypatch.setattr(snap, "vectors", blocked)
    with pytest.raises(ValueError, match="Source text"):
        sample("--snapshot-embedding", "hash")


def test_recoverable_failure_is_counted_without_losing_primary_facts(sample, tmp_path, monkeypatch):
    from lmem.llm.client import MockBackend
    from systems.reply_repair import MissingReplies

    data = tmp_path / "input.json"
    rows = read(data)
    rows[0]["haystack_sessions"][0].append(dict(
        role="assistant", has_answer=False,
        content=("1. **River Studio** offers day tickets for $20, with a small terrace.\n"
                 "2. **Mill Hall** has a weekend pass for $30 including equipment rental.")))
    data.write_text(json.dumps(rows), encoding="utf-8")
    original = MockBackend.complete

    def timeout(self, **kwargs):
        if kwargs.get("schema") is MissingReplies:
            raise TimeoutError("Private response detail")
        return original(self, **kwargs)

    monkeypatch.setattr(MockBackend, "complete", timeout)
    base = sample("--repair-replies")
    packet = read(base / "private/0000.json")
    assert packet["cards"]
    calls = packet["extraction"][0]["calls"]
    assert calls[-1]["error_type"] == "TimeoutError" and calls[-1]["usage"] == {}
    assert "Private response detail" not in json.dumps(packet)
    stats = read(base / "report.json")["stages"]["write"]
    assert stats["failed_calls"] == 1 and stats["missing_usage"] >= 1
    assert stats["calls"] >= 2
    sample(result="replay")


def test_compare_excludes_mock_answers_and_rejects_corruption(sample):
    base = sample()
    data = base.parent / "input.json"
    with pytest.raises(ValueError, match="scored"):
        compare_events.compare(data, base, base)
    (base / "report.json").write_text("{}", encoding="utf8")
    with pytest.raises(ValueError, match="checksum"):
        compare_events.compare(data, base, base)


def test_compare_binds_final_briefs_to_checkpoint_even_when_content_is_clipped():
    from lmem.memory.events import EventFrame
    from systems.evidence import budget_evidence

    reply = EventFrame("routes", items=("a " * 2500 + "park", None, "museum", "bridge"))
    card = MemoryCard("atom", f"tips: {reply.render()} (may change)", value=reply.render(),
                      event=reply, assertion_type="assistant_statement")
    note = MemoryCard("note", "sunset " * 3000 + "harbour " * 700)
    cards = [card, note]
    visible, stats = budget_evidence(cards, "harbour")
    assert stats["evidence_clipped_cards"] == 2
    briefs = [c.brief(i) for i, c in enumerate(visible, 1)]
    assert briefs[0]["event"]["items"] == [None, None, "museum", "bridge"]
    assert briefs[1]["content"].startswith("[excerpt] ")
    compare_events._check_evidence(cards, briefs)
    compare_events._check_evidence(cards, [card.brief(1), note.brief(2)])
    for bad in (dict(briefs[0], id="unregistered"), dict(briefs[0], cite=True),
                dict(briefs[0], content="a forged transcript"), dict(briefs[0], condition="extra"),
                dict(briefs[0], value="a different projection"), dict(briefs[0], event=reply.as_dict()),
                dict(briefs[0], turn_start=12), dict(briefs[0], kind="source_excerpt"),
                dict(briefs[0], extra="hidden")):
        with pytest.raises(ValueError, match="Unbound evidence"):
            compare_events._check_evidence(cards, [bad])
    for items in ((None, "new", "museum", "bridge"), (None, None, "bridge", "museum"),
                  ("museum", "bridge"), (None, None, None, None)):
        forged = EventFrame("routes", items=items)
        brief = dict(briefs[0], event=forged.as_dict(), value=forged.render(),
                     content=f"tips: {forged.render()} (may change)")
        with pytest.raises(ValueError, match="Unbound evidence"):
            compare_events._check_evidence(cards, [brief])
    for tail in (dict(briefs[0], cite=2), dict(briefs[1], content="[excerpt] forged [excerpt ends]"),
                 dict(briefs[1], content="harbour [excerpt ends]")):
        with pytest.raises(ValueError, match="Unbound evidence"):
            compare_events._check_evidence(cards, [briefs[0], tail])
    # Historical v1 diagnostics included the full event and a clipped text
    # projection. They did not yet carry a separate value field.
    old = card.brief(1)
    old.pop("value")
    old["content"] = "[excerpt] park | [item omitted] | muse [excerpt ends]"
    compare_events._check_evidence(cards, [old], "bounded-evidence-v1")
    with pytest.raises(ValueError, match="Unbound evidence"):
        compare_events._check_evidence(cards, [old], "bounded-evidence-v2")
    with pytest.raises(ValueError, match="Unbound evidence"):
        compare_events._check_evidence(cards, [dict(old, value="injected")], "bounded-evidence-v1")


def test_shared_session_components_include_aliases_and_transitive_overlap():
    rows = [dict(haystack_session_ids=[key], haystack_sessions=[[dict(role=speaker, content=text)]])
            for key, speaker, text in [("a", "user", "Old"), ("a", "user", "Ｆern   trees"),
                                       ("b", "user", "fern trees"), ("c", "assistant", "Fern trees")]]
    keys = compare_events.shared_sessions(rows)
    assert keys[0] == keys[1] == keys[2] != keys[3]


def test_grouped_paired_scores_and_sensitivity_to_judging_identical_answers():
    pairs = [(0, True, False, True), (0, False, True, False), (1, False, True, False)]
    stats = compare_events.paired_scores(pairs)
    assert stats["n"] == 3 and stats["before"] == 1 and stats["after"] == 2
    assert stats["clusters"] == 2 and stats["cluster_ci95_pp"] == [0.0, 100.0]
    assert stats["gains"] == 2 and stats["losses"] == 1 and stats["delta_pp"] == 33.33
    assert stats["disagreements"] == 1 and stats["delta_if_identical_tie"] == 2
    with pytest.raises(ValueError, match="empty"):
        compare_events.paired_scores([])
    with pytest.raises(ValueError, match="boolean"):
        compare_events.paired_scores([(0, False, "no", False)])


def test_event_comparison_audits_development_overlap_through_unscored_rows(tmp_path, monkeypatch, capsys):
    # The bridge connects a development ID and an alias by normalized content.
    # Neither needs to be present in the scored snapshots.
    records = [dict(question_id=q, question_type="single-session-user", haystack_session_ids=[key],
                    haystack_sessions=[[dict(role=speaker, content=text)]])
               for q, key, speaker, text in [
                   ("dev", "shared", "user", "Original"),
                   ("bridge", "shared", "user", "Ｆern  trees"),
                   ("alias", "other", "user", "fern trees"),
                   ("independent", "ok", "assistant", "Fern trees"),
                   ("peer", "ok", "assistant", "Newer"),
               ]]
    data = tmp_path / "sample.json"
    data.write_text(json.dumps(records), encoding="utf-8")
    monkeypatch.setattr(compare_events.snap, "load_questions", lambda _: records)
    config = dict(judge="same", reader="same", embedding="same")

    def read(path, *args, **kwargs):
        outputs = {q: (str(path) == "after", "sensitive answer") for q in ("alias", "independent", "peer")}
        return "checksum", dict(base_sha256="", config=config), outputs

    monkeypatch.setattr(compare_events, "_read", read)
    original = compare_events.compare(data, "before", "after")
    result = compare_events.compare(data, "before", "after", development_ids=["dev"])
    audit = result.pop("session_audit")
    assert result == original and result["all"]["n"] == 3
    assert audit["direct"] == 0 and audit["shared"] == 1
    assert audit["retained"] == 2 and audit["retained_clusters"] == 1
    assert audit["scores"]["all"]["gains"] == 2
    assert audit["scores"]["all"] == audit["scores"]["single-session-user"]
    assert not any(s in json.dumps(audit) for s in ("sensitive answer", "alias", "independent", "trees"))
    empty = compare_events.compare(data, "before", "after", development_ids=["dev", "peer"])["session_audit"]
    assert empty["direct"] == 1 and empty["shared"] == 2
    assert not empty["retained"] and empty["scores"] == {}
    path = tmp_path / "development.txt"
    path.write_text(" dev \n\n", encoding="utf-8-sig")
    monkeypatch.setattr(compare_events.sys, "argv", [
        "compare", "before", "after", "--data", str(data), "--development-ids", str(path),
    ])
    compare_events.main()
    assert json.loads(capsys.readouterr().out) == {**original, "session_audit": audit}


@pytest.mark.parametrize("ids", [[], ["missing"], ["x", "x"], "x", [None], [""]])
def test_session_audit_rejects_invalid_development_ids(ids):
    row = dict(question_type="single-session-user", haystack_session_ids=["session"],
               haystack_sessions=[[dict(role="user", content="Sample")]])
    results = {"x": (True, "answer")}
    with pytest.raises(ValueError, match="development"):
        compare_events.session_audit({"x": row}, results, results, ids)
