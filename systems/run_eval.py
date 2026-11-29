"""评测入口：统一驱动各版本记忆系统（v1/v2/v3）在 LongMemEval Oracle 上产出 JSONL。"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from systems.config import (deepseek_config, load_env, local_config,  # noqa: F401
                            zhipu_config, zhipu_flagship_config)
from systems.evalkit import stratified_subset


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="LongMemEval Oracle 评测驱动")
    ap.add_argument("--system", default="v1",
                    choices=["v1", "v2", "v3", "v4", "v5", "v6", "v8"])
    ap.add_argument("--backend", default="deepseek",
                    choices=["deepseek", "local", "zhipu"],
                    help="zhipu=智谱 coding plan（glm-5.3-flash 答题/判分, glm-5.3 路由）")
    ap.add_argument("--data", default="data/longmemeval/longmemeval_oracle.json")
    ap.add_argument("--out", default="")
    ap.add_argument("--subset", type=int, default=0, help="分层抽样题数，0=全量500")
    ap.add_argument("--limit", type=int, default=0, help="取前 N 题（调试用）")
    ap.add_argument("--abstain-score", type=float, default=None)
    ap.add_argument("--cos-min", type=float, default=0.0, help="v2 稠密通道拒答阈值")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=3, help="答题并发线程（限流严格的后端用 2）")
    ap.add_argument("--arm", default="a0", choices=["a0", "a1", "a2"],
                    help="V8 协议臂：a0=legacy（默认） a1=citation-control a2=decay")
    ap.add_argument("--decay", action="store_true", help="V8 强度衰减重排（默认关闭）")
    ap.add_argument("--decay-temperature-days", type=float, default=None)
    ap.add_argument("--capacity", type=int, default=400, help="V8 card capacity per Oracle history; 0 disables eviction")
    args = ap.parse_args(argv)

    load_env()
    try:
        raw_data = Path(args.data).read_text(encoding="utf-8")
    except FileNotFoundError:
        ap.error(f"找不到评测数据文件 {args.data}。请通过 --data 指定已有的 LongMemEval JSON 文件。")
    questions = json.loads(raw_data)
    if args.subset:
        questions = stratified_subset(questions, args.subset, args.seed)
    if args.limit:
        questions = questions[: args.limit]

    tag_parts = [args.system, "sub%d" % args.subset if args.subset else "full"]
    if args.backend == "local":
        tag_parts.append("loc")
    elif args.backend == "zhipu":
        tag_parts.append("zh")
    if args.system in ("v2", "v3", "v5", "v6", "v8"):
        from systems.embedders import probe_default_tier
        emb = os.environ.get("EMBED_BACKEND", "qwen4b")
        tier = probe_default_tier() if emb == "auto" else emb
        tag_parts.append({"llamacpp": "qe4b", "qwen4b": "qe4b", "auto": "qe4b",
                          "small": "sm", "fastembed": "sm"}.get(tier, tier[:6]))
    if args.seed != 42:
        tag_parts.append("seed%d" % args.seed)
    tag = "_".join(tag_parts)
    out = args.out or f"runs/{args.system}"

    model_cfg = {"deepseek": deepseek_config, "local": local_config,
                 "zhipu": zhipu_config}[args.backend]()
    common = {"workers": args.workers}
    if args.system == "v1":
        from systems.v1 import run as run_v1
        kw = {} if args.abstain_score is None else {"abstain_score": args.abstain_score}
        run_v1(questions, out, tag=tag, model_cfg=model_cfg, **kw, **common)
    elif args.system == "v2":
        from systems.v2 import run as run_v2
        gate = (0.0, 0.0) if args.abstain_score is None else (args.abstain_score, args.cos_min)
        run_v2(questions, out, tag=tag, model_cfg=model_cfg, abstain=gate, **common)
    elif args.system == "v3":
        from systems.v3 import run as run_v3
        run_v3(questions, out, tag=tag, model_cfg=model_cfg, **common)
    elif args.system == "v4":
        from systems.v4 import run as run_v4
        if args.backend == "zhipu":
            run_v4(questions, out, tag=tag, model_cfg=model_cfg,
                   reasoner_cfg=zhipu_flagship_config(), **common)
        else:
            run_v4(questions, out, tag=tag, model_cfg=model_cfg,
                   use_reasoner=(args.backend == "deepseek"), **common)
    elif args.system == "v5":
        from systems.v5 import run as run_v5
        if args.backend == "zhipu":
            run_v5(questions, out, tag=tag, model_cfg=model_cfg,
                   reasoner_cfg=zhipu_flagship_config(), **common)
        else:
            run_v5(questions, out, tag=tag, model_cfg=model_cfg,
                   use_reasoner=(args.backend == "deepseek"), **common)
    elif args.system == "v6":
        from systems.archive.v6_optimized import run as run_v6
        if args.backend == "zhipu":
            run_v6(questions, out, tag=tag, model_cfg=model_cfg,
                   flagship_cfg=zhipu_flagship_config(), **common)
        else:
            run_v6(questions, out, tag=tag, model_cfg=model_cfg, **common)
    elif args.system == "v8":
        # design §5.1：官方 records 只来自 systems/runner.py 的 V8 链；
        # 修复：删除历史遗留的“V8 之后同 tag 再跑 run_v6 覆盖 hyp/records”问题
        from systems.v8 import run as run_v8
        from lmem.memory.strength import load_decay_config
        flagship = None
        if args.backend == "zhipu":
            flagship = zhipu_flagship_config()
        elif args.backend == "deepseek":
            from systems.config import make_reasoner_cfg
            flagship = make_reasoner_cfg(model_cfg)
        arm = args.arm
        run_v8(questions, out, tag=tag, model_cfg=model_cfg,
               flagship_cfg=flagship,
               use_citations=arm in ("a1", "a2"),
               decay_cfg=load_decay_config(
                   enabled=(arm == "a2" or args.decay),
                   temperature_days=args.decay_temperature_days),
               arm=arm, data_path=args.data, capacity=args.capacity, **common)


if __name__ == "__main__":
    main()
