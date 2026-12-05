"""Is the edit a displacement that can be predicted, or a query vector that must be composed?

The published readout composes a query vector from the reference image and the instruction,
and the edit only enters as the difference between two prompt wordings of that vector. The
same-reference metric exposes the weakness of that route: within a group the reference is
fixed, so every competing score reduces to ``<composed query, candidate>`` and the whole
decision is carried by one object, the displacement from the reference to the image the
instruction describes.

This script fits that displacement directly and linearly on the training split,

    delta(r, text) = W [V(r); text(caption)]

and evaluates the resulting anchor ``normalize(V(r) + scale * delta)`` on the validation
split with the official ranking code. Two ablations separate what each input contributes:
the reference vector alone, and the edit text alone. The label diagnostic uses the true
displacement and is reported only as headroom.

Nothing here is trained beyond a ridge on frozen vectors, so a positive result means the
direction is linearly recoverable and a trained readout is worth building; a negative one
means the direction is not in the frozen representation and the search has to move.
"""

import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from metrics import PROTOCOL, rank_query, summarize
from runtime import write_json
from sr_lka.platonic.kernel_target import load_frozen


FOLDS = 5
RIDGE = 1e-2
WIDTH = 2048


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("fashioniq", "cirr"))
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    parser.add_argument("--folds", type=int, default=FOLDS)
    parser.add_argument("--ridge", type=float, default=RIDGE)
    parser.add_argument("--batch-size", type=int, default=512)
    return parser.parse_args(argv)


def split_state(args, split, device):
    """Reference vectors, edit-text vectors and true displacements of one split."""
    data = load_frozen(args, split, device)
    bench = data.bench
    if any(q.target is None for q in bench.queries):
        raise ValueError("The displacement is undefined without target images")
    index = {n: i for i, n in enumerate(data.names)}
    images = data.gallery[0].to(device)
    target = torch.tensor([index[q.target] for q in bench.queries], device=device)
    reference = data.refs
    return dict(split=split, bench=bench, images=images, names_index=index,
                reference=reference, target=target,
                reference_vector=images[reference], text=data.keys[1].to(device),
                true=images[target] - images[reference])


def folds_by_reference(reference, folds):
    unique, inverse = reference.unique(return_inverse=True)
    if len(unique) < folds:
        raise ValueError(f"{len(unique)} references cannot be split into {folds} folds")
    assignment = torch.randperm(len(unique), generator=torch.Generator().manual_seed(42)) % folds
    return assignment.to(inverse.device)[inverse]


def ridge(x, y, fit, ridge):
    """Ridge map from the concatenated inputs to the displacement, fitted on one fold."""
    x_fit = x[fit] - x[fit].mean(0, keepdim=True)
    y_fit = y[fit] - y[fit].mean(0, keepdim=True)
    gram = x_fit.T @ x_fit
    gram += torch.eye(gram.size(0), device=gram.device) * (ridge * gram.diagonal().mean())
    weight = torch.linalg.solve(gram, x_fit.T @ y_fit)
    del gram
    return weight, x[fit].mean(0, keepdim=True), y_fit.mean(0, keepdim=True)


def predict_columns(inputs, weight, centre_x, centre_y, batch=4096):
    out = torch.zeros(inputs.size(0), weight.size(1), device=inputs.device)
    for start in range(0, inputs.size(0), batch):
        chunk = inputs[start:start + batch]
        out[start:start + batch] = (chunk - centre_x) @ weight
    return out + centre_y


def direction_quality(delta, true):
    cos = (F.normalize(delta.float(), dim=1) * F.normalize(true.float(), dim=1)).sum(1)
    return float(cos.mean())


def anchored(state, delta, scale):
    moved = state["reference_vector"] + scale * F.normalize(delta, dim=1)
    return F.normalize(moved, dim=1)


def evaluate(args, state, anchors, device, tag):
    bench, images = state["bench"], state["images"]
    records = {}
    for arm, anchor in anchors.items():
        rows = [None] * len(bench.queries)
        for category, gallery in bench.galleries.items():
            index = {n: i for i, n in enumerate(gallery)}
            table = images[torch.tensor([state["names_index"][n] for n in gallery], device=device)]
            local = torch.tensor([i for i, q in enumerate(bench.queries) if q.category == category],
                                 device=device)
            for start in range(0, len(local), args.batch_size):
                chunk = local[start:start + args.batch_size]
                scores = (anchor[chunk] @ table.T).cpu().numpy()
                for j, position in enumerate(chunk.tolist()):
                    rows[position] = rank_query(bench.queries[position], gallery, scores[j], index)
            del table
        records[arm] = rows
    metrics = {arm: summarize(args.dataset, rows)["metrics"] for arm, rows in records.items()}
    print(f"{args.dataset} {tag} metrics", flush=True)
    for arm, values in metrics.items():
        print(f"  {arm:8s} " + "  ".join(f"{k} {v:.2f}" for k, v in values.items()), flush=True)
    return metrics


def main(argv=None):
    args = parse(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = split_state(args, "train", device)
    val = split_state(args, "val", device)
    print(f"{args.dataset}: train {len(train['bench'].queries)} queries / "
          f"{len(train['images'])} images, val {len(val['bench'].queries)} queries / "
          f"{len(val['images'])} images", flush=True)

    fold = folds_by_reference(train["reference"], args.folds)
    x = torch.cat([train["reference_vector"], train["text"]], dim=1)
    val_inputs = {arm: (torch.cat([val["reference_vector"], val["text"]], dim=1)
                        if arm == "probe" else
                        val["reference_vector"] if arm == "image" else val["text"])
                  for arm in ("probe", "image", "text")}

    predicted = {arm: [] for arm in ("probe", "image", "text")}
    for k in range(args.folds):
        fit = (fold != k).nonzero().flatten()
        for arm, inputs in val_inputs.items():
            weight, centre_x, centre_y = ridge(
                x[:, :WIDTH] if arm == "image" else
                x[:, WIDTH:] if arm == "text" else x, train["true"], fit, args.ridge)
            predicted[arm].append(predict_columns(inputs, weight, centre_x, centre_y))
            del weight, centre_x, centre_y
        print(f"fold {k}: fitted {len(fit)} training rows", flush=True)
        del fit
        torch.cuda.empty_cache()
    predicted = {arm: torch.stack(parts).mean(0) for arm, parts in predicted.items()}

    quality = {arm: direction_quality(delta, val["true"])
               for arm, delta in list(predicted.items()) + [("oracle", val["true"])]}
    print("direction quality on val (mean cosine to the true displacement)", flush=True)
    for arm, cos in quality.items():
        print(f"  {arm:8s} {cos:.4f}", flush=True)

    scale = float(train["true"].norm(dim=1).median())
    shuffled = torch.roll(predicted["probe"], shifts=1, dims=0)
    anchors = {"probe": anchored(val, predicted["probe"], scale),
               "image": anchored(val, predicted["image"], scale),
               "text": anchored(val, predicted["text"], scale),
               "shuffled": anchored(val, shuffled, scale),
               "oracle": anchored(val, val["true"], scale)}
    metrics = evaluate(args, val, anchors, device, "val")

    dest = args.runs / "_checks" / "platonic_direction_probe" / args.dataset
    write_json(dest / "summary.json", dict(
        protocol=PROTOCOL, dataset=args.dataset, folds=args.folds, ridge=args.ridge,
        scale=scale, direction_quality=quality, metrics=metrics,
        train_queries=len(train["bench"].queries), val_queries=len(val["bench"].queries)))
    print(f"written {dest}", flush=True)


if __name__ == "__main__":
    main()
