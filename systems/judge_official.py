"""LongMemEval 官方口径判分（开发期快速复现）。

grader prompt 逐字来自官方脚本（5 种题型模板 + abstention 模板）：
    https://github.com/xiaowu0162/LongMemEval  →  src/evaluation/evaluate_qa.py
官方口径 judge = GPT-4o；本模块允许替换 judge 端点（任何 OpenAI 兼容 API），
开发期用 DeepSeek 判分仅用于迭代相对比较，最终 Benchmark 得分以项目组
统一复跑（GPT-4o judge）为准 —— 见手册附录 C.3。
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path

from openai import OpenAI

from lmem.network import openai_http_client
from systems.config import load_env  # 复用端点配置加载

OFFICIAL_MODEL = "gpt-4o-2024-08-06"
OFFICIAL_BASE_URL = "https://api.openai.com/v1"

ANSCHECK_TEMPLATES: dict[str, str] = {
    "default": (
        "I will give you a question, a correct answer, and a response from a model. "
        "Please answer yes if the response contains the correct answer. Otherwise, answer no. "
        "If the response is equivalent to the correct answer or contains all the intermediate "
        "steps to get the correct answer, you should also answer yes. If the response only "
        "contains a subset of the information required by the answer, answer no. "
        "\n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\n"
        "Is the model response correct? Answer yes or no only."
    ),
    "temporal-reasoning": (
        "I will give you a question, a correct answer, and a response from a model. "
        "Please answer yes if the response contains the correct answer. Otherwise, answer no. "
        "If the response is equivalent to the correct answer or contains all the intermediate "
        "steps to get the correct answer, you should also answer yes. If the response only "
        "contains a subset of the information required by the answer, answer no. In addition, "
        "do not penalize off-by-one errors for the number of days. If the question asks for the "
        "number of days/weeks/months, etc., and the model makes off-by-one errors (e.g., "
        "predicting 19 days when the answer is 18), the model's response is still correct. "
        "\n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\n"
        "Is the model response correct? Answer yes or no only."
    ),
    "knowledge-update": (
        "I will give you a question, a correct answer, and a response from a model. "
        "Please answer yes if the response contains the correct answer. Otherwise, answer no. "
        "If the response contains some previous information along with an updated answer, the "
        "response should be considered as correct as long as the updated answer is the required "
        "answer."
        "\n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\n"
        "Is the model response correct? Answer yes or no only."
    ),
    "single-session-preference": (
        "I will give you a question, a rubric for desired personalized response, and a response "
        "from a model. Please answer yes if the response satisfies the desired response. "
        "Otherwise, answer no. The model does not need to reflect all the points in the rubric. "
        "The response is correct as long as it recalls and utilizes the user's personal "
        "information correctly."
        "\n\nQuestion: {}\n\nRubric: {}\n\nModel Response: {}\n\n"
        "Is the model response correct? Answer yes or no only."
    ),
    "abstention": (
        "I will give you an unanswerable question, an explanation, and a response from a model. "
        "Please answer yes if the model correctly identifies the question as unanswerable. "
        "The model could say that the information is incomplete, or some other information is "
        "given but the asked information is not."
        "\n\nQuestion: {}\n\nExplanation: {}\n\nModel Response: {}\n\n"
        "Does the model correctly identify the question as unanswerable? Answer yes or no only."
    ),
}


def grader_prompt(qtype: str, question: str, answer: str, response: str,
                  is_abs: bool) -> str:
    if is_abs:
        return ANSCHECK_TEMPLATES["abstention"].format(question, answer, response)
    if qtype in ("single-session-user", "single-session-assistant", "multi-session"):
        return ANSCHECK_TEMPLATES["default"].format(question, answer, response)
    return ANSCHECK_TEMPLATES[qtype].format(question, answer, response)


def judge_file(hyp_path: str | Path, ref_path: str | Path, out_path: str | Path | None = None,
               base_url: str | None = None, api_key: str | None = None,
               model: str | None = None) -> dict:
    import os
    # Explicit arguments > JUDGE_* > official GPT-4o. Never switch judges
    # because an unrelated provider key happens to be configured.
    base_url = base_url if base_url is not None else os.getenv("JUDGE_BASE_URL", OFFICIAL_BASE_URL)
    model = model if model is not None else os.getenv("JUDGE_MODEL", OFFICIAL_MODEL)
    official_endpoint = base_url.rstrip("/") == OFFICIAL_BASE_URL
    if api_key is None:
        api_key = os.getenv("JUDGE_API_KEY")
        if not api_key and official_endpoint:
            api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("Judge API key is missing: provide api_key/JUDGE_API_KEY"
                         " (or OPENAI_API_KEY for the official OpenAI endpoint).")
    official = official_endpoint and model == OFFICIAL_MODEL
    hyps = [json.loads(line) for line in Path(hyp_path).read_text(encoding="utf-8-sig").splitlines()
            if line.strip()]
    refs = json.loads(Path(ref_path).read_text(encoding="utf-8-sig"))
    def ids(rows, name):
        values = [row.get("question_id") for row in rows]
        if any(not isinstance(qid, str) or not qid for qid in values):
            raise ValueError(f"{name}: missing or invalid question_id")
        if len(set(values)) != len(values):
            raise ValueError(f"{name}: duplicate question_id")
        return set(values)
    hyp_ids, ref_ids = ids(hyps, "hypotheses"), ids(refs, "references")
    if hyp_ids - ref_ids:
        raise ValueError(f"Unknown question_id: {sorted(hyp_ids - ref_ids)}")
    missing_ids = sorted(ref_ids - hyp_ids)
    qid2ref = {r["question_id"]: r for r in refs}
    client = OpenAI(base_url=base_url, api_key=api_key, timeout=120,
                    http_client=openai_http_client())
    try:
        out_path = Path(out_path or str(hyp_path) + f".judged-{model}")
        acc_by_type: dict[str, list[int]] = defaultdict(list)
        n_ok = n_all = 0
        failures = []
        t0 = time.time()
        with out_path.open("w", encoding="utf-8") as f:
            for i, h in enumerate(hyps, 1):
                ref = qid2ref[h["question_id"]]
                is_abs = h["question_id"].endswith("_abs")
                prompt = grader_prompt(ref["question_type"], ref["question"], ref["answer"],
                                       h["hypothesis"], is_abs)
                label = None
                text = ""
                status = "api_error"
                error_type = ""
                for attempt in range(5):
                    try:
                        r = client.chat.completions.create(
                            model=model, temperature=0, max_tokens=10, n=1,
                            messages=[{"role": "user", "content": prompt}])
                        msg = r.choices[0].message
                        text = (getattr(msg, "content", None) or "")
                        # Upstream uses a 'yes' substring check. For canonical
                        # yes/no outputs labels agree; malformed/ambiguous text
                        # is explicitly invalid instead of becoming a wrong answer.
                        verdict = re.fullmatch(r"\s*(yes|no)[.!]?\s*", text, re.IGNORECASE)
                        if verdict:
                            label = verdict.group(1).lower() == "yes"
                            status = "judged"
                        else:
                            status = "invalid_response"
                        break
                    except Exception as e:
                        error_type = type(e).__name__
                        if attempt < 4:
                            time.sleep(2 ** attempt)
                qtype = ref["question_type"] + ("-abs" if is_abs else "")
                if label is not None:
                    acc_by_type[qtype].append(int(label))
                    n_ok += int(label)
                    n_all += 1
                else:
                    failures.append({"question_id": h["question_id"], "status": status,
                                     "error_type": error_type})
                f.write(json.dumps({**h, "autoeval_label": {"model": model, "label": label,
                                   "status": status, "response": text, "error_type": error_type}},
                                   ensure_ascii=False) + "\n")
                if i % 50 == 0:
                    print(f"judged {i}/{len(hyps)} acc={n_ok / max(n_all, 1):.3f} "
                          f"({time.time() - t0:.0f}s)", flush=True)

        complete = bool(refs) and not failures and not missing_ids
        overall = round(n_ok / n_all, 4) if n_all else None
        print(f"\n== Judge {'complete' if complete else 'incomplete'}: "
              f"{'official' if official else 'unofficial'}, judged={n_all}/{len(refs)} ==")
        for t in sorted(acc_by_type):
            v = acc_by_type[t]
            print(f"  {t:38s} {sum(v) / len(v):.4f} ({len(v)})")
        result = {
            "judge_model": model, "judge_base_url": base_url,
            "judge_protocol": "official" if official else "unofficial",
            "parser": "strict_yes_no; canonical outputs agree with upstream substring parser",
            "status": "complete" if complete else "incomplete",
            "n": n_all, "n_expected": len(refs), "n_submitted": len(hyps),
            "overall_accuracy": overall if complete else None,
            "official_accuracy": overall if complete and official else None,
            "judged_subset_accuracy": overall, "failures": failures,
            "missing_question_ids": missing_ids,
            "by_type": {t: {"acc": round(sum(v) / len(v), 4), "n": len(v)}
                        for t, v in sorted(acc_by_type.items())},
        }
        Path(str(out_path) + ".summary.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
        return result
    finally:
        client.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("hyp_file")
    ap.add_argument("--ref", default="data/longmemeval/longmemeval_oracle.json")
    ap.add_argument("--base-url")
    ap.add_argument("--model")
    args = ap.parse_args()
    if not Path(args.hyp_file).is_file():
        ap.error(f"找不到预测文件 {args.hyp_file}。请传入评测生成的 JSONL 文件。")
    if not Path(args.ref).is_file():
        ap.error(f"找不到参考数据 {args.ref}。请用 --ref 指定已有的 LongMemEval JSON 文件。")
    load_env()
    judge_file(args.hyp_file, args.ref, base_url=args.base_url, model=args.model)


if __name__ == "__main__":
    main()
