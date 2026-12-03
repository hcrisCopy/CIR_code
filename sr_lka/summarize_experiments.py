"""Compare frozen-Base training runs using complete, saved validation rankings."""

import argparse
from pathlib import Path

import numpy as np
from tqdm import tqdm

from data import load_split
from gallery_cache import shard_file, shards
from metrics import PROTOCOL, scope_signature, summarize
from runtime import atomic_file, read_json, write_json


SEED = 42
CONTROL = ("lk_control", "sr_lka")
ENDPOINTS = {"fashioniq": (("R@10", "global_rank", 10), ("R@50", "global_rank", 50)),
             "cirr": (("R@5", "global_rank", 5), ("Rs@1", "subset_rank", 1))}


def load_run(path, bench, expected, run, mode):
    config = read_json(path / "config.json")
    required = dict(dataset=bench.dataset, split="val", mode=mode, run=run, limit=0, protocol=PROTOCOL)
    if any(config[k] != v for k, v in required.items()):
        raise ValueError("Evaluation config disagrees with requested run or full-val protocol")
    saved = read_json(path / "metrics.json")
    if any(saved[k] != v for k, v in expected.items()):
        raise ValueError("Saved metrics disagree with validation scope or protocol")
    records = []
    for start, end in shards(len(bench.queries), config["batch_size"]):
        part = read_json(shard_file(path / "rankings", start, end, "json"))
        for query, row in zip(bench.queries[start:end], part, strict=True):
            if (row["key"], row["category"]) != (query.key, query.category):
                raise ValueError(f"Ranking does not match query {query.key}")
            rank = row["global_rank"]
            if type(rank) is not int or not 1 <= rank < len(bench.galleries[query.category]):
                raise ValueError(f"Invalid global rank for {query.key}")
            if bench.dataset == "cirr":
                subset = row["subset_rank"]
                if type(subset) is not int or not 1 <= subset < len(query.group) or subset > rank:
                    raise ValueError(f"Invalid subset rank for {query.key}")
        records.extend(part)
    official = summarize(bench.dataset, records)
    if any(saved[key] != value for key, value in official.items()):
        raise ValueError("Saved metrics disagree with scores recomputed from the ranking shards")
    hits = np.array([[row[field] <= k for _, field, k in ENDPOINTS[bench.dataset]]
                     for row in records], dtype=np.int8)
    return official["metrics"], hits


def paired_effect(queries, delta, draws, names):
    # A FashionIQ reference can appear in several categories. Sample it once as a
    # cluster across all categories, then recompute the official category macro.
    _, refs = np.unique([q.reference for q in queries], return_inverse=True)
    _, cats = np.unique([q.category for q in queries], return_inverse=True)
    nrefs, ncat = int(refs.max()) + 1, int(cats.max()) + 1
    # The first column counts queries. The next two aggregate paired hit changes.
    grouped = np.zeros((nrefs, ncat, 3), dtype=np.float64)
    np.add.at(grouped, (refs, cats), np.column_stack((np.ones(len(refs)), delta)))

    def macro(totals):
        if np.any(totals[..., 0] == 0):
            raise ValueError("A reference resample has no observations in a benchmark category")
        rates = 100 * (totals[..., 1:] / totals[..., :1]).mean(axis=-2)
        return np.concatenate((rates, rates.mean(axis=-1, keepdims=True)), axis=-1)

    point = macro(grouped.sum(axis=0))
    rng = np.random.default_rng(SEED)
    bootstrap = []
    for start in range(0, draws, 64):
        picked = rng.integers(0, nrefs, size=(min(draws - start, 64), nrefs))
        bootstrap.append(macro(grouped[picked].sum(axis=1)))
    low, high = np.quantile(np.concatenate(bootstrap), [0.025, 0.975], axis=0)
    result = {}
    for j, key in enumerate(names):
        result[key] = dict(delta_pp=float(point[j]), ci95_pp=[float(low[j]), float(high[j])])
        if j < delta.shape[1]:
            result[key].update(corrected=int(np.sum(delta[:, j] > 0)), lost=int(np.sum(delta[:, j] < 0)))
    return result


def render(report, names):
    a, b, avg = names
    dataset = report["dataset"]
    lines = [f"# {dataset} 验证集训练对照", "",
             f"完整验证集含 {report['queries']:,} 条查询、{report['references']:,} 张参考图。"
             f"差值以 {CONTROL[0]} 单卡复现为基准，单位为百分点。",
             "", f"| 训练实验 | {a} | {b} | 两项平均 | 平均差值及 95% 区间 | "
             f"{a} 改对 / 改错 | {b} 改对 / 改错 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for item in report["runs"]:
        run = f"`{item['run']}/{item['mode']}`"
        if item["state"] != "complete":
            lines.append(f"| {run} | {item['detail']} | — | — | — | — | — |")
            continue
        metrics = item["metrics"]
        effect = item.get("vs_control")
        cells = ["—"] * 3
        if effect:
            lo, hi = effect[avg]["ci95_pp"]
            cells = [f"{effect[avg]['delta_pp']:+.2f} [{lo:+.2f}, {hi:+.2f}]",
                     *(f"{effect[k]['corrected']} / {effect[k]['lost']}" for k in (a, b))]
        lines.append(f"| {run} | {metrics[a]:.2f} | {metrics[b]:.2f} | {metrics[avg]:.2f} | "
                     + " | ".join(cells) + " |")
    lines += ["", "改对和改错按查询条数计。区间按参考图成组重采样，"
              f"固定训练权重，随机种子 42，共 {report['bootstrap_draws']:,} 次。"
              "区间只覆盖该验证集的查询抽样变动，单次训练的种子波动另需重复训练估计。"]
    if dataset == "fashioniq":
        lines.append("FashionIQ 在每次重采样中先计算各类别的召回率，再对三个类别等权平均。")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=ENDPOINTS, required=True)
    parser.add_argument("--queue-dir", type=Path, required=True, help="Directory containing queue.json")
    parser.add_argument("--also-queue", type=Path, action="append", default=[],
                        help="Include an additional queue for this dataset in the comparison.")
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--output-root", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--extra-run", action="append", default=[], help="Additional SR-LKA run outside the queue")
    parser.add_argument("--draws", type=int, default=2000, help="Number of paired reference bootstrap samples")
    args = parser.parse_args()
    if args.draws < 2:
        parser.error("--draws must be at least 2")
    root = args.output_root / args.dataset
    tasks, status = [], {}
    for directory in [args.queue_dir, *args.also_queue]:
        tasks.extend(read_json(directory / "queue.json"))
        status_path = directory / "status.json"
        if status_path.is_file():
            entries = read_json(status_path)
            if status.keys() & entries.keys():
                raise ValueError("A run is present in multiple queue status files")
            status.update(entries)
    runs = [("main", "sr_lka"), ("main", "sr_lka_subspace"), *((t["run"], t["mode"]) for t in tasks)]
    runs.extend((name, "sr_lka") for name in args.extra_run)
    if (root / "lk_paired").is_dir():
        runs.append(("lk_paired", "sr_lka"))
    runs = list(dict.fromkeys(runs))
    bench = load_split(args.data_root, args.dataset, "val")
    expected = dict(dataset=args.dataset, split="val", partial=False, protocol=PROTOCOL,
                    queries=len(bench.queries), scope_sha256=scope_signature(bench))
    report = {**expected, "references": len({q.reference for q in bench.queries}), "seed": SEED,
              "bootstrap_draws": args.draws, "control": "/".join(CONTROL), "runs": []}
    hits = {}
    for run, mode in tqdm(runs, desc="Verify validation results", unit="run"):
        if any(Path(name).name != name or name in {"", ".", ".."} for name in (run, mode)):
            raise ValueError(f"Invalid run or mode name: {run}, {mode}")
        item = dict(run=run, mode=mode)
        report["runs"].append(item)
        stage = status.get(run, {})
        item["queue_exit_codes"] = stage
        if any(code != 0 for code in stage.values()):
            item.update(state="failed", detail=f"队列阶段失败 {stage}")
            continue
        path = root / run / "eval" / mode / "val/all"
        if not (path / "metrics.json").is_file() and stage.get("val") != 0:
            item.update(state="pending", detail="尚无完整验证结果")
            continue
        try:
            metrics, hits[run, mode] = load_run(path, bench, expected, run, mode)
            item.update(state="complete", metrics=metrics)
        except (FileNotFoundError, ValueError, KeyError, TypeError) as exc:
            item.update(state="invalid", detail=f"校验失败 · {exc}")
    names = [name for name, _, _ in ENDPOINTS[args.dataset]]
    names.append(f"mean({','.join(names)})")
    if CONTROL in hits:
        baseline = next(item["metrics"] for item in report["runs"] if (item["run"], item["mode"]) == CONTROL)
        for item in tqdm(report["runs"], desc="Compare paired reference clusters", unit="run"):
            key = (item["run"], item["mode"])
            if key in hits:
                effects = paired_effect(bench.queries, hits[key] - hits[CONTROL], args.draws, names)
                for name in names:
                    if not np.isclose(effects[name]["delta_pp"], item["metrics"][name] - baseline[name], atol=1e-9):
                        raise ValueError(f"Paired difference disagrees with the official metric {name}: {key}")
                item["vs_control"] = effects
    write_json(args.queue_dir / "summary.json", report)
    with atomic_file(args.queue_dir / "summary.md", "w") as stream:
        stream.write(render(report, names))
    print(f"Wrote {args.queue_dir / 'summary.md'} and {args.queue_dir / 'summary.json'}")
    if any(item["state"] in {"failed", "invalid"} for item in report["runs"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
