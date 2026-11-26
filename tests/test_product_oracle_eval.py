"""Offline regression tests for the question-blind derived-only diagnostic."""
import argparse
import os
from types import SimpleNamespace

import pytest

from scripts.benchmark_product_oracle import (
    audit_cards, audit_text_reuse, gold_turns, reader_row, recall, sample, summary, use_endpoint)


def test_selection_uses_no_answers_or_turn_labels():
    rows = [{"question_id": str(i), "question_type": "multi-session"} for i in range(5)]
    rows += [{"question_id": "u_abs", "question_type": "single-session-user"}]
    assert sample(rows) == sample(list(reversed(rows)))
    assert len(sample(rows)) == 3
    assert len(sample(rows, full=True)) == 6


def test_turn_recall_uses_distinct_bound_provenance():
    row = {"haystack_session_ids": ["answer_1"], "haystack_sessions": [
        [{"role": "user", "content": "other", "has_answer": False},
         {"role": "user", "content": "provides answer", "has_answer": True}]]}
    gold = gold_turns(row)
    (sid, turn), = gold
    assert (sid, turn) != ("answer_1", 1)
    refs = {"a": [[sid, 0]], "b": [[sid, 1]], "c": [[sid, 1]]}
    assert recall(["a"], refs, gold) == 0
    assert recall(["b", "c"], refs, gold) == 1


def test_benchmark_endpoint_uses_the_explicitly_selected_key(monkeypatch):
    monkeypatch.setenv("BENCH_TEST_KEY", "example-key")
    args = SimpleNamespace(url="https://example.org/v1", api_key_env="BENCH_TEST_KEY")
    use_endpoint(argparse.ArgumentParser(), args)
    assert args.api_key == "example-key"
    args = SimpleNamespace(url="http://127.0.0.1:8080/v1", api_key_env=None)
    monkeypatch.setenv("NO_PROXY", "localhost")
    monkeypatch.setenv("no_proxy", "localhost")
    use_endpoint(argparse.ArgumentParser(), args)
    assert args.api_key is None
    assert os.environ["NO_PROXY"] == "localhost,127.0.0.1"


def test_transcript_cards_are_rejected():
    for kind, content in (("note", "old turn"), ("atom", 'likes: tea — "I like tea"')):
        with pytest.raises(ValueError):
            audit_cards([SimpleNamespace(kind=kind, predicate="likes", value="tea", content=content)])


def test_retrieved_excerpt_cannot_count_as_generated_direct_answer():
    rows = [{"is_abs": False, "local_judge": "yes", "direct_answer_pass": False,
             "generated": False, "degraded_to": "evidence", "gold_turns": 1,
             "written_gold_turns": 1, "search8_gold_turns": 1, "final_gold_turns": 1}]
    report = summary(rows)["answerable"]
    assert report["local_grades"] == {"yes": 1}
    assert report["direct_answer_pass"] == 0
    assert report["retrieval_only"] == 1


def test_copy_audit_catches_whole_turn_and_subpassage_separately():
    words = ["token" + str(i) for i in range(40)]
    row = {"haystack_sessions": [[{"content": "She clearly said the last bus leaves at noon."},
                                  {"content": " ".join(words)}]]}
    cards = [{"id": "exact", "value": "She clearly said the last bus leaves at noon"},
             {"id": "part", "condition": " ".join(words[3:35])},
             {"id": "short", "value": "at noon"}]
    assert audit_text_reuse(row, cards) == {
        "cards": 3, "whole_turn_copy_cards": 1, "long_passage_copy_cards": 1}


def test_reader_input_discards_transcript_text():
    row = {"question_id": "q", "question_type": "multi-session", "question_date": "2025-01-01",
           "question": "Where?", "answer": "Oslo", "haystack_session_ids": ["s"],
           "haystack_sessions": [[{"content": "turn content is private", "has_answer": True}]]}
    reduced = reader_row(row)
    assert "haystack_sessions" not in reduced and "turn content" not in str(reduced)
    assert len(reduced["labeled_turns"]) == 1


def test_archive_benchmark_verifies_bounds_and_speaker_source():
    from scripts.benchmark_archive_reader import check_evidence

    archive = {"s": ["A source sentence.", "Another source."]}
    item = {"id": "a", "kind": "source_excerpt", "content": "source",
            "source_refs": [{"session_id": "s", "turn_index": 0, "start": 2, "end": 8}]}
    assert check_evidence([item], archive, set(), True) == ({("s", 0)}, {"a"})
    for items, allow in (([item], False), ([dict(item, content="other")], True),
                         ([item, item], True)):
        with pytest.raises(ValueError):
            check_evidence(items, archive, set(), allow)


def test_archive_benchmark_blocks_complete_session_before_inference():
    from scripts.benchmark_archive_reader import observed_complete

    class Backend:
        def complete(self, **kwargs):
            pytest.fail("Unsafe prompt reached the model")

    history = {"s": ["One turn.", "The next turn."]}
    events = []
    call = observed_complete(Backend(), history, set(), True, events)
    with pytest.raises(ValueError, match="entire history session"):
        call(task="generate", user='Memory [1] "The next turn."\nMemory [2] "One turn."')
    assert events[0]["invalid"]


def test_supplemental_quotations_leave_a_whole_word_and_obey_exposure_cap():
    from scripts.benchmark_archive_reader import check_evidence

    text = "red alphabetical blue"
    history = {"s": [text, "extra unused context"]}
    def excerpt(item_id, start, end):
        return {"id": item_id, "kind": "source_excerpt", "content": text[start:end],
                "source_refs": [{"session_id": "s", "turn_index": 0, "start": start, "end": end}]}
    first, last = excerpt("a", 0, 3), excerpt("b", 17, 21)
    assert check_evidence([last, first], history, set(), True, 16, True, True) == ({("s", 0)}, {"a", "b"})
    with pytest.raises(ValueError, match="intervening words"):
        check_evidence([excerpt("a", 0, 5), last], history, set(), True, 16, True, True)
    with pytest.raises(ValueError, match="identifier appeared twice"):
        check_evidence([first, excerpt("a", 17, 21)], history, set(), True, 16, True, True)

    text = "a" * 35 + " x " + "b" * 35
    with pytest.raises(ValueError, match="session exposure cap"):
        check_evidence([excerpt("a", 0, 35), excerpt("b", 38, 73)], {"s": [text]},
                       set(), True, 16, True, True)


def test_archive_benchmark_detects_extra_rows_in_model_payload():
    from scripts.benchmark_archive_reader import observed_complete

    history = {"s": ["Not present.", "Unseen."]}
    record = SimpleNamespace(complete=lambda **kw: pytest.fail("Bad prompt sent"))
    call = observed_complete(record, history, {"x"}, False, [])
    with pytest.raises(ValueError, match="bounded evidence list"):
        call(task="generate", user="User question\nMemories:\n[1] fact\n[2] extra",
             extra={"evidence": [{"id": "x", "kind": "atom", "content": "fact"}]})


def test_reader_revision_and_verification_use_exactly_previously_submitted_evidence():
    from scripts.benchmark_archive_reader import observed_complete

    usage = {'prompt_tokens': 10, 'completion_tokens': 2}
    backend = SimpleNamespace(complete=lambda **kw: SimpleNamespace(usage=usage))
    events = []
    invoke = observed_complete(backend, {}, {'a', 'b'}, False, events, 1200)
    def submit(task, stage, card, text):
        return invoke(task=task, user='Question\nMemories:\n[1] ' + text,
                      extra={'reader_stage': stage, 'evidence': [{'id': card, 'content': text, 'kind': 'atom'}]})
    submit('generate', 'initial', 'a', 'first')
    submit('verify', 'verify', 'a', 'first')
    submit('generate', 'revision', 'a', 'first')
    assert events[2]['reader_stage'] == 'revision' and events[2]['prompt_tokens'] == 10
    with pytest.raises(ValueError, match='changed the fixed evidence list'):
        submit('generate', 'revision', 'b', 'second')
    with pytest.raises(ValueError, match='different evidence list'):
        submit('verify', 'verify', 'b', 'second')


def test_output_kind_distinguishes_an_explicit_refusal_from_a_list_of_evidence():
    from scripts.benchmark_archive_reader import output_kind

    assert output_kind({'citation_status':'abstain','degraded_to':'evidence'}) == 'abstention'
    assert output_kind({'citation_status':'retrieval','degraded_to':'evidence'}) == 'evidence_only'
    assert output_kind({'citation_status':'explicit','degraded_to':''}) == 'answer'


def test_verifier_accepts_a_subset_with_unchanged_original_citation_numbers():
    from scripts.benchmark_archive_reader import observed_complete

    events = []
    backend = SimpleNamespace(complete=lambda **kw: SimpleNamespace(usage={}))
    call = observed_complete(backend, {}, {'a', 'b'}, False, events, 1200)
    items = [{'id': k, 'content': v, 'kind': 'atom'} for k, v in [('a', 'first'), ('b', 'second')]]
    call(task='generate', user='question\nMemories:\n[1] first\n[2] second', extra={'evidence': items})
    call(task='verify', user='verify a claim\nMemories:\n[2] second', extra={'evidence': items[1:]})
    assert events[-1]['evidence_ids'] == ['b']
    for evidence, line in ((items[:1], '[2] second'), (items[1:], '[1] second'),
                           ([dict(items[1], cite=1)], '[2] second')):
        with pytest.raises(ValueError, match='different evidence list'):
            call(task='verify', user='question\nMemories:\n' + line, extra={'evidence': evidence})


def test_draft_trace_is_opt_in_and_keeps_model_input_unchanged():
    from scripts.benchmark_archive_reader import observed_complete

    sent = []
    def complete(**kw):
        sent.append(kw)
        return SimpleNamespace(usage={'prompt_tokens':3, 'completion_tokens':1}, text='YES',
                               data=SimpleNamespace(answer='Green.', abstained=False))
    backend = SimpleNamespace(complete=complete)
    for tracing in (False, True):
        events = []
        invoke = observed_complete(backend, {}, {'x'}, False, events, 1200, tracing)
        for task in ('generate','verify'):
            invoke(task=task, user='Which colour?\nMemories:\n[1] Green.',
                   extra={'question':'Which colour?', 'evidence':[{'kind':'atom','id':'x','content':'Green.'}]})
        if tracing:
            assert events[0]['draft'] == {'answer':'Green.','abstained':False}
            assert events[1]['verdict']['text'] == 'YES' and events[1]['verdict']['status'] == 'accepted'
        else:
            assert 'draft' not in events[0] and 'verdict' not in events[1]
    assert sent[:2] == sent[2:]


def test_archive_benchmark_reads_live_vectors_via_product_factory(tmp_path, monkeypatch):
    import json
    import sys
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from scripts import benchmark_archive_reader as benchmark

    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            requests.append((self.path, self.headers.get('Authorization'), body['model']))
            reply = json.dumps({'data': [{'index': i, 'embedding': [1.0, 0.0]}
                                         for i in range(len(body['input']))]}).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

    data = tmp_path / 'oracle.json'
    data.write_text(json.dumps([{'question_id': 'q', 'question_type': 'single-session-user',
                                 'question': 'Which tea?', 'answer': 'Green', 'question_date': '2025-01-03',
                                 'haystack_dates': ['2025-01-01'], 'haystack_session_ids': ['s'],
                                 'haystack_sessions': [[{'role': 'user', 'content': 'I enjoy green tea.'},
                                                        {'role': 'assistant', 'content': 'Thank you.'}]]}]), encoding='utf-8')
    result = tmp_path / 'result'
    key = 'test-only-key-opaque-to-manifest'
    monkeypatch.setenv('BENCH_EMBED_TEST_KEY', key)
    monkeypatch.setenv('NO_PROXY', '127.0.0.1')
    monkeypatch.setenv('no_proxy', '127.0.0.1')
    with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            monkeypatch.setattr(sys, 'argv', ['benchmark', 'structure', '--workers', '1', '--out', str(result),
                                '--data', str(data), '--embed', 'openai', '--embedding-source', 'live',
                                '--embed-url', f'http://127.0.0.1:{server.server_port}/v1',
                                '--embed-model', 'toy-vector', '--embed-api-key-env', 'BENCH_EMBED_TEST_KEY'])
            benchmark.main()
        finally:
            server.shutdown()
            thread.join()
    assert requests and set(requests) == {('/v1/embeddings', 'Bearer ' + key, 'toy-vector')}
    assert key not in ''.join(f.read_text(encoding='utf-8') for f in result.glob('*.json*'))
    manifest = json.loads((result / 'manifest.json').read_text(encoding='utf-8'))
    assert manifest['embedding_source'] == 'live'
    row = json.loads((result / 'records.jsonl').read_text(encoding='utf-8'))
    assert manifest['verification_strategy'] == 'legacy'
    assert set(a['verification_strategy'] for a in row['arms'].values()) == {'legacy'}
    assert row['arms']['with_excerpts']['retrieval']['mode'] == 'hybrid'
    assert manifest['settings']['avoid_full_source_sessions'] is True
    assert row['arms']['with_excerpts']['search_ms'] >= 0
