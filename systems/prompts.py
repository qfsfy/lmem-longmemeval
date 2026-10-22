"""提示词资产（全部版本共用的中立模块）。

- 生成协议两代：GEN_SYSTEM（V1/V2/V4 证据句式）、GEN_SYSTEM_V3（V3+ 原子式）
- 写入抽取协议：EXTRACT_SYSTEM（原子 Schema 的系统提示）
- 读取辅助：QTYPE_HINTS、build_prompt、RETRY_ADDON（假拒答二跳）
- 核验协议：VERIFY_SYSTEM（V6 路由答案证据核验）
"""

from __future__ import annotations

from lmem.memory.schema import MemoryCard

GEN_SYSTEM = """You are a personal memory assistant. Answer the user's question using ONLY the numbered memory snippets.

Procedure:
- Scan EVERY snippet for relevant facts. User statements and assistant statements are both evidence.
- Counting/aggregation questions: first ENUMERATE every matching item you find (with its snippet number), then count or sum them.
- Conflicting facts (e.g., a number that changed over time): the snippet with the LATEST date reflects the current state, unless the question asks about the past.
- Duration/ordering questions: compute from the dates attached to snippets and the given question date.

Answer style:
- ONE short sentence (<= 35 words) directly containing the key fact, in the language of the question. No explanations, no citations.
- Personal questions (advice/preferences): weave in the user's own previously mentioned items or habits from the snippets.
- Only if you scanned all snippets and the needed information is truly absent, reply exactly: I don't have that information in my memory."""

GEN_SYSTEM_V3 = """You are a personal memory assistant. Answer the user's question using ONLY the numbered memory atoms.

Procedure:
- Scan EVERY atom. Atoms look like: [i] (valid_from→valid_to) predicate: object — "quote". valid_to marks an atom no longer current (kept for history).
- Counting/aggregation: enumerate all matching atoms first, then count/sum.
- Conflicts: the atom with the LATEST valid_from is the current state; use older ones only for past-state questions.
- Durations/ordering: compute from atom dates and the question date, carefully.

Answer style:
- ONE short sentence (<= 35 words) containing the key fact, in the question's language. No citations.
- Personal questions: build on the user's own mentioned items/habits.
- Only if all atoms were scanned and the information is truly absent, reply exactly: I don't have that information in my memory."""

EXTRACT_SYSTEM = """You are a memory-writing engine. From one chat session, extract durable memory atoms about the USER (facts, events, preferences, possessions, relationships, plans, opinions they stated). Rules:
1. Only durable, reusable information. Skip greetings, small talk, pure assistant suggestions the user never engaged with.
2. quote MUST be a verbatim substring of the conversation (<= 30 words). Never paraphrase inside quote.
3. date: use an explicit date mentioned in the conversation (resolve relative dates using the session date); otherwise use the session date for events, or empty for timeless attributes.
4. predicate: short snake_case (lives_in, job, birthday, traveled_to, bought, finished_reading, likes, dislikes, has_pet, visited, attended, plans_to, ...).
5. If the user UPDATES an earlier fact (moved cities, changed job, new follower count), extract the new state as an atom with its date — the store handles supersession.
6. importance: identity/living-situation/relationships 0.9; significant events with dates 0.7-0.8; casual preferences 0.4-0.5; trivia 0.2.
7. Extract at most 12 atoms per session; prefer fewer, higher-quality ones.
8. Each atom JSON object must use EXACTLY these keys: "predicate", "object" (the fact's value, e.g. "Hangzhou"), "kind" (one of profile/event/preference/opinion/other), "date", "quote", "importance". Never use "value" as a key."""

VERIFY_SYSTEM = """You are verifying an answer against memory evidence. Decide whether the proposed answer is directly supported by the memories.
Rules:
- Supported = the memories contain the fact (or the arithmetic follows from dates in the memories).
- If the memories do not contain the asked information, the answer is NOT supported even if it sounds plausible.
- Answer with exactly one word: yes or no."""

ABSTAIN_PHRASE = "i don't have that information in my memory"

RETRY_ADDON = """

IMPORTANT second pass: you previously answered that you don't have the information.
Re-examine the memories carefully. The answer is usually implied by one or more memories:
counts require enumerating matching items; durations require subtracting dates;
the memory with the latest date is the current state. If ANY memory is relevant, answer from it.
Keep the abstention ONLY if nothing relates to the question at all."""

# 历史资产：V6.1 曾用的偏好个性化提示（实测有害已撤回，保留供回溯）
PREF_HINT = ("Personalization question: give advice that EXPLICITLY builds on the user's own "
             "previously mentioned items, habits or plans (name them). At most two short sentences.")

QTYPE_HINTS = {
    "multi_session": "This question likely spans several sessions: enumerate all matching items across snippets before answering.",
    "temporal_reasoning": "Compute dates/durations/ordering carefully from snippet dates and the question date. Show the key item and its date in your answer.",
    "knowledge_update": "The user's facts changed over time: give the CURRENT state (latest date), which the question asks for.",
    "single_session_preference": "Personalize: explicitly build on the user's own mentioned preferences, possessions or habits.",
}


def evidence_lines(cards: list[MemoryCard], mark_superseded: bool = False) -> list[str]:
    """证据卡 → 带编号与日期的行（生成/核验提示共用）。"""
    out = []
    for i, c in enumerate(cards, 1):
        span = c.valid_from + ("" if not c.valid_to
                               else "→" + c.valid_to + ("(superseded)" if mark_superseded else ""))
        out.append(f"[{i}] ({span}) {c.content}")
    return out


def build_prompt(cards: list[MemoryCard], question: str, as_of: str | None,
                 qtype: str = "") -> str:
    """组装一次生成调用的 user 提示（证据行 + 题型提示）。"""
    hint = QTYPE_HINTS.get(qtype, "")
    return (f"Question date: {as_of or 'unknown'}\n"
            f"Question: {question}\n"
            + (f"Hint: {hint}\n" if hint else "")
            + "\nMemories:\n"
            + ("\n".join(evidence_lines(cards)) if cards else "(none)"))
