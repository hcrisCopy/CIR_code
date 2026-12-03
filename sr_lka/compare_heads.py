"""Collect complete validation rankings, matched reference intervals and measured training costs."""

import argparse
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from data import load_split
from metrics import PROTOCOL, scope_signature, summarize
from runtime import atomic_file, read_json, write_json
from sr_lka.math_val_cache import load_val_features, rank_vectors
from sr_lka.summarize_experiments import ENDPOINTS, load_run, paired_effect


EXPECTED = {"lk_control": "sr_lka", "lk_gallery": "sr_lka", "lk_paired": "sr_lka",
            **{f"math_{s}_{obj}": "math_head" for s in ("plane", "free") for obj in ("batch", "gallery")},
            "token_attention_gallery": "math_token", "token_uniform_gallery": "math_token"}


def training_cost(path, stage):
    timing = read_json(path / "timing.json") if (path / "timing.json").is_file() else {}
    cfg = read_json(path / "config.json")
    params = timing.get("trainable_parameters")
    if params is None and stage in ("sr_lka", "plain_lora_all_linear") and (path / "adapter.pt").is_file():
        weights = torch.load(path / "adapter.pt", weights_only=True, map_location="cpu", mmap=True)["weights"]
        if stage == "sr_lka":
            weights = weights["adapter"]  # Full SR-LKA stores the fixed calibration separately.
        params = sum(t.numel() for t in weights.values())
    return dict(trainable_parameters=params, train_seconds=timing.get("train_seconds", timing.get("training_seconds")),
                gpu_count=cfg.get("world_size"), timing=timing or None)


def result_table(root, bench, methods, draws):
    ds = bench.dataset
    path = root / ds
    scope = scope_signature(bench)
    expected = dict(dataset=ds, split="val", partial=False, protocol=PROTOCOL, queries=len(bench.queries), scope_sha256=scope)
    names = [k for k, _, _ in ENDPOINTS[ds]]
    avg = f"mean({','.join(names)})"
    names.append(avg)
    results, hits, missing = {}, {}, []
    native = path / "main/eval/base/val/all"
    if (native / "metrics.json").is_file():
        base, hits["base"] = load_run(native, bench, expected, "main", "base")
        source = "main/eval/base/val/all"
    else:
        raw, _, images, meta = load_val_features(root, ds, bench)
        records = rank_vectors(bench, raw, images)
        replay = summarize(ds, records)
        if replay != meta["result"]:
            raise ValueError(f"Frozen Base could not reproduce its verified validation scores for {ds}")
        base = replay["metrics"]
        hits["base"] = np.asarray([[r[field] <= cutoff for _, field, cutoff in ENDPOINTS[ds]] for r in records], dtype=np.int8)
        source = "main/analysis/sr_lka/math-val-features"
    results["base"] = dict(metrics=base, source=source, cost=dict(trainable_parameters=0, train_seconds=0))
    planned = dict(methods)
    if (path / "main/eval/plain_lora_all_linear/val/all/metrics.json").is_file():
        planned["plain_lora_all_linear"] = "plain_lora_all_linear"
    for label, stage in tqdm(planned.items(), desc=f"Check validation rankings ({ds})"):
        run = "main" if stage == "plain_lora_all_linear" else label
        mode = "plain_lora" if stage == "plain_lora_all_linear" else stage
        folder = path / run / "eval" / stage / "val/all"
        if not (folder / "metrics.json").is_file():
            missing.append(label)
            continue
        train = path / run / "train" / stage
        if read_json(train / "config.json")["limit"] != 0:
            raise ValueError(f"Unexpected partial training split in {train}")
        metrics, hits[label] = load_run(folder, bench, expected, run, mode)
        results[label] = dict(metrics=metrics, cost=training_cost(train, stage), source=folder.relative_to(path).as_posix())
    target = base[avg] + 30
    for label, item in tqdm(results.items(), desc=f"Compare methods ({ds})"):
        item["remaining_to_base_plus_30_pp"] = target - item["metrics"][avg]
        comparisons = {}
        contrasts = ["base", "lk_control"]
        # Size-matched geometry and token-pooling controls use the same supervision.
        if label.startswith("math_plane_") or label.startswith("token_attention_"):
            contrasts.append(label.replace("math_plane_", "math_free_").replace("token_attention_", "token_uniform_"))
        for other in dict.fromkeys(contrasts):
            if other in hits and label != other:
                effect = paired_effect(bench.queries, hits[label] - hits[other], draws, names)
                for metric in names:
                    if not np.isclose(effect[metric]["delta_pp"], item["metrics"][metric] - results[other]["metrics"][metric], atol=1e-8):
                        raise ValueError(f"Inconsistent paired difference in {ds}/{label}/{metric}")
                comparisons[other] = effect
        item["comparisons"] = comparisons
    return {**expected, "aggregate": avg, "cutoffs": names[:2], "target_base_plus_30": target,
            "reference_count": len({q.reference for q in bench.queries}), "methods": results, "pending": missing}


def render(report):
    parts = ["# 冻结 Base 方法的完整验证集结果", "",
             "差值采用百分点。95% 区间以参考图为单位重采样，同一张参考图下的查询一起抽取，每次重算官方指标。"]
    for ds, table in report["datasets"].items():
        avg = table["aggregate"]
        a, b = table["cutoffs"]
        parts += ["", f"## {ds} · {table['queries']:,} 条查询", "",
                  f"Base 均分提高 30 个百分点的目标为 {table['target_base_plus_30']:.2f}。", "",
                  f"| 方法 | {a} | {b} | 均分 | 相对 Base [95% CI] | 相对原版 [95% CI] | 距目标 | "
                  f"相对原版改对/改错（{a}，{b}） | 训练秒 | 可训练参数 |",
                  "|---|---:|---:|---:|---:|---:|---:|---|---:|---:|"]
        for name, info in table["methods"].items():
            m, cost, changes = info["metrics"], info["cost"], info["comparisons"]
            cells = []
            for key in ("base", "lk_control"):
                if key in changes:
                    d = changes[key][avg]
                    lo, hi = d["ci95_pp"]
                    cells.append(f"{d['delta_pp']:+.2f} [{lo:+.2f}, {hi:+.2f}]")
                else:
                    cells.append("—")
            switches = "，".join(f"{changes['lk_control'][k]['corrected']}/{changes['lk_control'][k]['lost']}" for k in (a,b)) if "lk_control" in changes else "—"
            seconds = "—" if cost["train_seconds"] is None else f"{cost['train_seconds']:.1f}"
            if (cost.get("timing") or {}).get("start_step", 0) > 0:
                seconds += "（续训段）"
            params = "—" if cost["trainable_parameters"] is None else f"{cost['trainable_parameters']:,}"
            parts.append(f"| `{name}` | {m[a]:.2f} | {m[b]:.2f} | {m[avg]:.2f} | {' | '.join(cells)} | "
                         f"{info['remaining_to_base_plus_30_pp']:.2f} | {switches} | {seconds} | {params} |")
        if table["pending"]:
            parts += ["", "尚无完整结果的运行包括 " + "、".join(table["pending"]) + "。"]
    parts += ["", "原版指单卡同预算的 lk_control。训练秒数取自训练阶段计时，特征抽取与验证耗时另计。"
              "空白成本表示缺少记录。各项翻转数和同预算结构对照保存在 heads.json。"]
    return "\n".join(parts) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--expect-run", action="append", default=[], metavar="RUN",
                        help="Add a planned math_*, token_* or lk_* run before its output exists")
    parser.add_argument("--strict", action="store_true", help="Return a failure if planned runs are incomplete")
    args = parser.parse_args()
    if args.draws < 2:
        parser.error("--draws must be at least two")
    methods = dict(EXPECTED)
    stages = {"math": "math_head", "token": "math_token", "lk": "sr_lka"}
    for run in args.expect_run:
        prefix = run.split("_", 1)[0]
        if Path(run).name != run or prefix not in stages or "_" not in run:
            parser.error(f"Unrecognized experiment name {run!r}")
        methods[run] = stages[prefix]
    for ds in ENDPOINTS:
        for pattern, stage in (("math_*", "math_head"), ("token_*", "math_token")):
            for run in sorted((args.output_root / ds).glob(pattern)):
                config = run / "train" / stage / "config.json"
                if config.is_file() and read_json(config)["limit"] == 0:
                    methods[run.name] = stage
    tables = {ds: result_table(args.output_root, load_split(args.data_root, ds, "val"), methods, args.draws) for ds in ENDPOINTS}
    report = dict(datasets=tables, seed=42, bootstrap_draws=args.draws)
    dest = args.output_root / "math_exploration_1203"
    write_json(dest / "heads.json", report)
    with atomic_file(dest / "heads.md", "w") as stream:
        stream.write(render(report))
    print(f"Wrote {dest / 'heads.md'} and {dest / 'heads.json'}")
    if args.strict and any(table["pending"] for table in tables.values()):
        raise SystemExit("Requested full validation results are still missing")


if __name__ == "__main__":
    main()
