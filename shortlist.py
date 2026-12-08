"""Build per-query training shortlists from the global assets.

Training never searches the gallery online. Each query gets one positive plus M hard
negatives mined with a fixed proxy query (unit(reference) + unit(text)), and the part stage
is then extracted only for the ids that appear here. The proxy is deliberately simple: it
only decides which negatives the rerank head sees, not what the final score is.

Run after `extract.py --stage global --split train`, before `extract.py --stage part`.
"""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm

import assets
from data import load_split
from runtime import distributed, synchronize


def proxy_queries(reference, captions, clip_path, device):
    """CLIP4Cir's own assumption: the query lives near reference + text."""
    from transformers import CLIPTextModelWithProjection, CLIPTokenizer

    encoder = CLIPTextModelWithProjection.from_pretrained(str(clip_path)).to(device).eval()
    tokenizer = CLIPTokenizer.from_pretrained(str(clip_path))
    queries = []
    with torch.inference_mode():
        for start in tqdm(range(0, len(captions), 512), desc="Proxy queries", unit="batch"):
            batch = captions[start:start + 512]
            tokens = tokenizer(batch, padding=True, truncation=True, max_length=77,
                               return_tensors="pt").to(device)
            hidden = encoder(**tokens).last_hidden_state
            word = F.normalize(encoder.text_projection(hidden), dim=-1)
            index = tokens["attention_mask"].sum(-1) - 1
            pooled = word[torch.arange(word.shape[0], device=device), index]
            queries.append(F.normalize(reference[start:start + len(batch)] + pooled, dim=-1).cpu())
    return torch.cat(queries)


def build(args, device):
    bench = load_split(args.data_root, args.dataset, args.split, args.limit, True)
    global_dir = assets.split_dir(args.assets_root, args.dataset, "global", args.split)
    ids = assets.read_index(global_dir)
    row = assets.row_of(ids)
    matrix = assets.open_rows(global_dir, "global", len(ids))[...].astype("float32")
    global_matrix = torch.from_numpy(matrix)

    position, gallery_for = {}, {}
    for category, names in bench.galleries.items():
        missing = [n for n in names if n not in row]
        if missing:
            raise ValueError(f"Gallery of {category} misses {len(missing)} ids in the global assets, "
                             f"e.g. {missing[:3]}. Re-run extract.py --stage global.")
        index = {name: i for i, name in enumerate(names)}
        if len(index) != len(names):
            raise ValueError(f"Duplicate ids in the {category} gallery.")
        position[category] = index
        gallery_for[category] = global_matrix[[row[n] for n in names]]

    reference = torch.stack([global_matrix[row[q.reference]] for q in bench.queries]).to(device)
    print(f"Shortlist | {args.dataset}/{args.split} | {len(bench.queries)} queries | "
          f"{args.negatives} negatives each", flush=True)
    query = proxy_queries(reference, [q.caption for q in bench.queries], args.clip_path, device)

    rows, needed = [], {}
    for start in tqdm(range(0, len(bench.queries), 256), desc="Mine negatives", unit="batch"):
        batch = bench.queries[start:start + 256]
        vectors = query[start:start + len(batch)]
        for category in dict.fromkeys(q.category for q in batch):
            which = [i for i, q in enumerate(batch) if q.category == category]
            scores = vectors[which] @ gallery_for[category].T
            names = bench.galleries[category]
            for offset, i in enumerate(which):
                item = batch[i]
                if item.target is None:
                    raise ValueError("Training shortlists need labeled targets.")
                if len(names) <= args.negatives + 2:
                    raise ValueError(f"Gallery {category} has {len(names)} images, too small for "
                                     f"{args.negatives} negatives.")
                for name in (item.reference, item.target):
                    if name not in position[category]:
                        raise ValueError(f"{name} is not in the {category} gallery.")
                    scores[offset, position[category][name]] = -1e4
                top = torch.topk(scores[offset], args.negatives).indices.cpu().tolist()
                negatives = [names[j] for j in top]
                if item.target in negatives or item.reference in negatives:
                    raise ValueError(f"Blocked id leaked into negatives for {item.key}.")
                rows.append({"key": item.key, "reference": item.reference,
                             "positive": item.target, "negatives": negatives})
                for name in (item.reference, item.target, *negatives):
                    needed[name] = None

    target = Path(args.shortlist_root) / args.dataset / f"{args.split}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {"dataset": args.dataset, "split": args.split, "proxy": "unit(ref)+unit(text)",
               "negatives": args.negatives, "queries": rows, "ids": sorted(needed)}
    with target.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False)
    print(f"Shortlist: {target} | {len(rows)} queries | {len(needed)} unique images\n"
          f"Next: extract.py --stage part --split {args.split} --ids-from {target}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=["fashioniq", "cirr"])
    parser.add_argument("--split", default="train", choices=["train"])
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--assets-root", type=Path, default=assets.DEFAULT_ASSETS)
    parser.add_argument("--shortlist-root", type=Path, default=Path("../CIR_data/shortlists"))
    parser.add_argument("--clip-path", type=Path, default=Path("../CIR_data/pretrained/clip-vit-large-patch14-336"))
    parser.add_argument("--negatives", type=int, default=16)
    parser.add_argument("--limit", type=int, default=0, help="First N queries only (debug).")
    args = parser.parse_args()
    if args.negatives < 1:
        raise ValueError("--negatives must be positive.")
    with distributed() as runtime:
        rank, _, device = runtime
        if rank == 0:
            build(args, device)
        synchronize()


if __name__ == "__main__":
    main()
