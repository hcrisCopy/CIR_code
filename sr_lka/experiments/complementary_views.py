"""Fit incremental target-location evidence on top of the fixed dual-view scores."""

import argparse
import math
from pathlib import Path

import torch
from torch.nn import functional as F
from tqdm import tqdm

from metrics import scope_signature
from runtime import digest_file, read_json, save_tensor, stage_directory, write_json
from sr_lka.dual_view import TextViewHead
from sr_lka.experiments.conditional_density import ConditionalTarget, image_coordinates
from sr_lka.experiments.gallery_metric import paired_cutoffs
from sr_lka.experiments.replay import load_replay, score_replay
from sr_lka.experiments.text_view import frozen_text
from sr_lka.experiments.vision_view import load_views
from sr_lka.features import load_tensor
from sr_lka.train import plot_loss


def fit_coordinates(train, visual, width):
    center, axes = image_coordinates(train.images, width)
    visual_center, visual_axes = image_coordinates(visual, width // 2)
    x = train.images - center
    v = (visual - visual_center) @ visual_axes
    cov = x.T @ x
    regularizer = .1 * cov.diag().mean()
    w = torch.linalg.solve(cov + regularizer * torch.eye(len(center), device=x.device), x.T @ v)
    residual_std = (v - x @ w).square().mean(0).sqrt().clamp_min(.05)
    return dict(center=center, axes=axes, vcenter=visual_center, vaxes=visual_axes,
                weight=w, std=residual_std)


def coordinates(x, visual, basis, arm):
    d = (x - basis["center"]) @ basis["axes"]
    if arm == "native":
        return d
    v = (visual - basis["vcenter"]) @ basis["vaxes"]
    if arm == "residual":
        v = (v - (x - basis["center"]) @ basis["weight"]) / basis["std"]
    return torch.cat((d[:, d.size(1)//2:], v), 1)


@torch.no_grad()
def base_view(replay, txt, head, beta):
    gallery = head.visual(replay.images)
    edit = F.normalize(replay.edit, dim=1)
    weights = beta * head.weights(edit, txt, gallery[replay.refs])
    return torch.cat((replay.queries, weights), 1), torch.cat((replay.images, gallery), 1)


def run(args):
    check = args.runs / "_checks"
    dataset = args.dataset
    dual = check / "upgrade_text_view" / dataset
    cfg = read_json(dual / "both/config.json")
    dest = check / "upgrade_complement" / dataset
    config = dict(source=digest_file(Path(__file__)), seed=42, width=128, epochs=12, batch=256,
                  lr=.0003, temperature=.05, dual=digest_file(dual / "both/checkpoint.pt"))
    with stage_directory(dest, config, False, 0):
        device = torch.device("cuda:0")
        train, val = replays = [load_replay(dataset, split, args.runs, args.data_root, device)
                                 for split in ("train", "val")]
        if cfg["train_scope"] != scope_signature(train.bench) or cfg["val_scope"] != scope_signature(val.bench):
            raise ValueError("Dual-view checkpoint trained or evaluated on another scope")
        signature = read_json(args.runs / dataset / "sr_lka_tokens/train/sr_lka/config.json")["base_model"]
        head = TextViewHead(2048, cfg["rank"]).to(device).eval()
        head.load_state_dict(load_tensor(dual / "both/checkpoint.pt")["head"])
        text, visual, base = [], [], []
        for replay in replays:
            split = replay.bench.split
            t = frozen_text(args.model_path, replay.bench, dual / "text_cache" / split, signature, device)
            folder = check / "upgrade_vision" / dataset / "features" / split
            vc = read_json(folder / "config.json")
            if vc["scope"] != scope_signature(replay.bench) or vc["base_model"] != signature:
                raise ValueError("Visual merger vectors do not match dataset and backbone")
            mean, regions = load_views(folder, replay)
            del regions
            visual.append(mean.squeeze(1))
            text.append(t * math.sqrt(t.size(1)))
            base.append(base_view(replay, t, head, cfg["beta"]))
        basis = fit_coordinates(train, visual[0], config["width"])
        save_tensor(dest / "axes.pt", {k: v.cpu() for k, v in basis.items()})
        records = []
        control = score_replay(val, lambda ids: base[1][0][ids] @ base[1][1].T, records=records)
        summary = dict(dual=control)
        words = [F.normalize(r.edit, dim=1) * math.sqrt(r.edit.size(1)) for r in replays]
        for arm in ("native", "raw", "residual"):
            folder = dest / arm
            ckpt = folder / "checkpoint.pt"
            torch.manual_seed(42)
            model = ConditionalTarget(2048, config["width"]).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=config["lr"])
            z = [coordinates(r.images, v, basis, arm) for r, v in zip(replays, visual)]
            history = []
            if ckpt.exists():
                state = load_tensor(ckpt)
                model.load_state_dict(state["model"])
                opt.load_state_dict(state["opt"])
                history = state["history"]

            def scores(split, ids):
                replay = replays[split]
                features = torch.cat((words[split][ids], text[split][ids], z[split][replay.refs[ids]]), 1)
                location = model.mean(F.gelu(model.edit(features)))
                old_q, old_i = base[split]
                return old_q[ids] @ old_i.T + (.1 / math.sqrt(config["width"])) * (location @ z[split].T)

            for epoch in range(len(history), config["epochs"]):
                order = torch.randperm(len(train.refs), generator=torch.Generator().manual_seed(42 + epoch))
                total = train.images.new_zeros(())
                for ids in tqdm(order.split(config["batch"]), desc=f"{dataset} {arm} {epoch + 1}", leave=False):
                    ids = ids.to(device)
                    loss = train.objective.loss_from_scores(scores(0, ids), ids, config["temperature"])
                    opt.zero_grad(set_to_none=True)
                    (loss / len(ids)).backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                    opt.step()
                    total += loss.detach()
                history.append(dict(epoch=epoch + 1, loss=float(total / len(order))))
                save_tensor(ckpt, dict(model=model.state_dict(), opt=opt.state_dict(), history=history))
            plot_loss(history, folder / "loss.png")
            ranks = []
            measured = score_replay(val, lambda ids: scores(1, ids), records=ranks)
            summary[arm] = dict(**measured, changes=paired_cutoffs(dataset, records, ranks))
            write_json(folder / "ranks.json", ranks)
            print(dataset, arm, measured["metrics"], flush=True)
        write_json(dest / "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("cirr", "fashioniq"), required=True)
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    run(parser.parse_args())
