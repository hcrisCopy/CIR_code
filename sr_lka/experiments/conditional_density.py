"""Test conditional target location and precision against location-only retrieval."""

import argparse
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm

from metrics import scope_signature
from runtime import digest_file, read_json, save_tensor, stage_directory, write_json
from sr_lka.experiments.gallery_metric import paired_cutoffs
from sr_lka.experiments.replay import load_replay, score_replay
from sr_lka.experiments.text_view import frozen_text
from sr_lka.features import load_tensor
from sr_lka.train import plot_loss


def image_coordinates(train_images, rank):
    mean = train_images.mean(0)
    centered = train_images - mean
    values, axes = torch.linalg.eigh(centered.T @ centered / len(centered))
    return mean, axes[:, -rank:] / values[-rank:].clamp_min(1e-8).sqrt()


class ConditionalTarget(nn.Module):
    def __init__(self, hidden, rank):
        super().__init__()
        self.edit = nn.Linear(hidden * 2 + rank, 192)
        self.mean = nn.Linear(192, rank)
        self.precision = nn.Linear(192, rank)
        for layer in (self.mean, self.precision):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, words, text, reference, use_precision):
        x = torch.cat((words, text, reference), 1)
        edit = F.gelu(self.edit(x))
        mean = self.mean(edit)
        delta = self.precision(edit).tanh() if use_precision else torch.zeros_like(mean)
        # Drop query-only constants in log N(z|mu,1/p) - log N(z|0,1).
        return torch.cat(((1 + delta) * mean, -.5 * delta), 1)


def prepare(replay, text, basis):
    center, transform = basis
    z = (replay.images - center) @ transform
    words = F.normalize(replay.edit, dim=1) * math.sqrt(replay.edit.size(1))
    text = F.normalize(text, dim=1) * math.sqrt(text.size(1))
    return words, text, z[replay.refs], torch.cat((z, z.square()), 1)


def run(args):
    dataset = args.dataset
    device = torch.device("cuda:0")
    root = args.runs / dataset / "sr_lka_tokens"
    teacher = root / "train/sr_lka/adapter.pt"
    signature = read_json(root / "train/sr_lka/config.json")["base_model"]
    dest = args.runs / "_checks/upgrade_density" / dataset
    config = dict(dataset=dataset, seed=42, rank=args.rank, epochs=args.epochs, batch=256, lr=.0003,
                  temperature=.05, weight=.1, head=digest_file(teacher), source=digest_file(Path(__file__)),
                  replay=digest_file(Path(__file__).with_name("replay.py")))
    with stage_directory(dest, config, False, 0):
        splits = [load_replay(dataset, split, args.runs, args.data_root, device) for split in ("train", "val")]
        train, val = splits
        official = read_json(root / "eval/sr_lka/val/all/metrics.json")
        if scope_signature(val.bench) != official["scope_sha256"] or official["partial"]:
            raise ValueError("Mismatch between held-out gallery and formal reference")
        cache = args.runs / "_checks/upgrade_text_view" / dataset / "text_cache"
        basis = image_coordinates(train.images, args.rank)
        save_tensor(dest / "training_axes.pt", dict(mean=basis[0].cpu(), axes=basis[1].cpu()))
        inputs = []
        for replay in splits:
            txt = frozen_text(args.model_path, replay.bench, cache / replay.bench.split, signature, device)
            inputs.append(prepare(replay, txt, basis))
        old = []
        result = {"off": score_replay(val, lambda ids: val.queries[ids] @ val.images.T, records=old),
                  "formal_reference": official["metrics"]}
        for arm in ("location", "location_and_precision"):
            step = dest / arm
            path = step / "checkpoint.pt"
            torch.manual_seed(42)
            head = ConditionalTarget(train.edit.size(1), args.rank).to(device)
            opt = torch.optim.AdamW(head.parameters(), lr=config["lr"])
            history = []
            if path.exists():
                state = load_tensor(path)
                head.load_state_dict(state["head"])
                opt.load_state_dict(state["optimizer"])
                history = state["history"]

            def scores(replay, data, rows, precision):
                words, text, ref, gallery = data
                weights = head(words[rows], text[rows], ref[rows], precision)
                return replay.queries[rows] @ replay.images.T + (.1 / math.sqrt(args.rank)) * (weights @ gallery.T)

            precision = arm == "location_and_precision"
            for epoch in range(len(history), args.epochs):
                order = torch.randperm(len(train.refs), generator=torch.Generator().manual_seed(42 + epoch))
                total = train.images.new_zeros(())
                for ids in tqdm(order.split(256), desc=f"{dataset} {arm} {epoch + 1}", leave=False):
                    ids = ids.to(device)
                    value = train.objective.loss_from_scores(scores(train, inputs[0], ids, precision), ids, .05)
                    opt.zero_grad(set_to_none=True)
                    (value / len(ids)).backward()
                    torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
                    opt.step()
                    total += value.detach()
                history.append(dict(epoch=epoch + 1, loss=float(total / len(order))))
                save_tensor(path, dict(head=head.state_dict(), optimizer=opt.state_dict(), history=history))
            plot_loss(history, step / "loss.png")
            for mode in (["conditional", "disable_precision"] if precision else ["location"]):
                records = []
                stats = score_replay(val, lambda ids: scores(val, inputs[1], ids, mode == "conditional"),
                                     records=records)
                result[mode] = dict(**stats, changes=paired_cutoffs(dataset, old, records))
                write_json(step / (mode + "_ranks.json"), records)
                print(dataset, mode, stats["metrics"], flush=True)
        write_json(dest / "summary.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("fashioniq", "cirr"))
    parser.add_argument("--rank", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    run(parser.parse_args())
