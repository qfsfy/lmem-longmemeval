"""One local first answer per Oracle packet, with a separate local proxy judge."""
from __future__ import annotations

import os
from types import SimpleNamespace

import httpx

from lmem.llm.client import _schema_instructions, _try_parse, _visible_reply
from lmem.memory.schema import MemoryCard
from lmem.memory.timebase import normalize_day
from lmem.pipeline.generator import AnswerObj, CLAIM_INSTRUCTIONS
from scripts import benchmark_product_oracle
from systems.prompts import ABSTAIN_PHRASE, GEN_SYSTEM_V3, SOURCE_QUOTE_INSTRUCTIONS, build_prompt
from systems.query import analyze_query_rules
from systems.runner import ABSTAIN

URL = "http://127.0.0.1:18431/v1"
MODEL = "qwen3-4b-instruct-2507"
MAX_TOKENS = 400


class LocalReader:
    def __enter__(self):
        self.client = httpx.Client(trust_env=False, follow_redirects=False, timeout=120)
        # The shared judge constructs its own client. Bypass proxies for loopback only.
        self._proxy = {k: os.environ.get(k) for k in ("NO_PROXY", "no_proxy")}
        self.args = SimpleNamespace(url=URL, model=MODEL, api_key_env=None)
        benchmark_product_oracle.use_endpoint(None, self.args)
        return self

    def __exit__(self, *exc):
        for key, value in self._proxy.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        self.client.close()

    def read(self, row, cards: list[MemoryCard], info: dict, *, typed_memory=False) -> dict:
        question = row["question"]
        qtype = analyze_query_rules(question)["qtype"]
        if info.get("qtype", qtype) != qtype:
            raise ValueError("Reader query type differs from the production query rules")
        prompt = build_prompt(cards, question, normalize_day(row["question_date"]), qtype, typed_memory=typed_memory)
        quotes = SOURCE_QUOTE_INSTRUCTIONS if any(c.kind == "source_excerpt" for c in cards) else ""
        system = GEN_SYSTEM_V3 + quotes + CLAIM_INSTRUCTIONS + _schema_instructions(AnswerObj)
        # A single direct POST also prevents schema repair or transport negotiation retries.
        response = self.client.post(URL + "/chat/completions", json={
            "model": MODEL, "temperature": 0, "max_tokens": MAX_TOKENS,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        })
        response.raise_for_status()
        payload = response.json()
        choice = (payload.get("choices") or [{}])[0]
        text, _ = _visible_reply("generate", (choice.get("message") or {}).get("content") or "")
        parsed = _try_parse(AnswerObj, text)
        # As in the frozen run, preserve an unparsed first response and flag it.
        answer = text.strip()
        if parsed is not None:
            answer = ABSTAIN if parsed.abstained else parsed.answer.strip() or ABSTAIN
        result = {"answer": answer, "generated": bool(text.strip()),
                  "abstained": answer.lower().strip(". !") == ABSTAIN_PHRASE,
                  "usage": payload.get("usage") or {}, "finish_reason": choice.get("finish_reason")}
        if parsed is None:
            result["parse_error"] = "unparsed_response" if answer else "empty_response"
        return result

    def grade(self, row, answer: str) -> str:
        return benchmark_product_oracle.grade(row, answer, self.args)
