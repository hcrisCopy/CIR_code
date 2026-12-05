"""Train the frozen-backbone SR-LKA readouts and reproduce their full original-image validation."""

import argparse
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from data import load_split
from metrics import scope_signature
from runtime import distributed, inputs_signature, read_json
from sr_lka.features import load_tensor, training_features
from sr_lka.platonic import dual_readout, prompt_agreement, short_readout, task_edit_head
from sr_lka.platonic.assignment_inference import prepare_native
from sr_lka.platonic.raw_verify import official_gallery
from sr_lka.platonic.transfer import load_dino, native_stage
from sr_lka.train_dual_view import train_text


class DualInputs:
    """Use the deployed native training pipeline and validation image index as feature sources."""

    def __init__(self, args, rank, world):
        self.args, self.rank, self.world = args, rank, world
        self.names, self.features = None, None

    def load(self, split, device):
        args = self.args
        bench = load_split(args.data_root, args.dataset, split)
        stage = native_stage(args)
        if split == "train":
            cfg = read_json(stage / "config.json")
            identity = inputs_signature(args, bench)
            if cfg["train_scope"] != scope_signature(bench) or cfg["inputs"] != identity or cfg["limit"] != 0:
                raise ValueError("The native checkpoint does not cover these full training inputs")
            self.names, self.features = training_features(args, bench, identity, cfg["base_model"],
                                                          self.rank, self.world, device)
            names = self.names
            x = F.normalize(self.features.images, dim=1)
            text = train_text(args, bench, cfg["base_model"], self.rank, self.world, device)
            # train_text already applies the official BF16 pooling and FP32 unit normalization.
            keys = (self.features.query, text)
        else:
            self.names, self.features = None, None
            formal, cfg, _ = prepare_native(args, bench, stage, self.rank, self.world, device)
            width = load_tensor(stage / "adapter.pt")["model_args"]["rank"]
            v = official_gallery(bench, formal.parent / "gallery_cache", cfg, 2048 + width + 1)
            x = F.normalize(v[:, :2048].to(device), dim=1)
            keys, names = (), list(bench.image_paths)
        visual = load_dino(args, split, SimpleNamespace(bench=bench, names=names, images=x))
        lookup = {name: i for i, name in enumerate(names)}
        refs = torch.tensor([lookup[q.reference] for q in bench.queries], device=device)
        return SimpleNamespace(bench=bench, names=names, keys=keys, refs=refs, gallery=(x, visual))

    def training_tokens(self, data, split):
        if split != "train" or self.features is None or data.names != self.names:
            raise ValueError("Default-instruction tokens and the active training gallery differ")
        return self.features


def fit_heads(args):
    args.output_root = args.runs
    args.limit, args.cache_batch_size, args.split, args.clean_queries = 0, 4, "val", False
    args.width, args.hidden, args.epochs, args.lr = 96, 128, 6, .0005
    args.global_batch, args.temperature, args.train_limit, args.clean = 128, .05, 0, False
    with distributed() as (rank, world, device):
        args.dual_inputs = DualInputs(args, rank, world)
        task_edit_head.run(args, rank, world, device)
        dual_readout.run(args, rank, world, device)
        if args.method in ("short", "reference"):
            # Only the matched short-prompt cache is needed from the earlier pilot.
            args.references = prompt_agreement.PILOT
            train = load_split(args.data_root, args.dataset, "train", show_progress=rank == 0)
            with torch.inference_mode():
                prompt_agreement.cache(args, train, rank, world)
            short_readout.run(args, rank, world, device)


def rebuild(args):
    launcher = [sys.executable, "-m", "torch.distributed.run", "--standalone",
                f"--nproc_per_node={args.gpus}", "--module"]
    common = ["--dataset", args.dataset, "--data-root", str(args.data_root)]
    qwen = common + ["--model-path", str(args.model_path)]
    shared = qwen + ["--runs", str(args.runs)]
    dino = ["--dino-model", str(args.dino_model)]
    stages = [
        ("sr_lka.train_location", qwen + ["--output-root", str(args.runs), "--variant", "native",
         "--run", "sr_lka_native_location", "--limit", "0", "--epochs", "12", "--global-batch", "256",
         "--cache-batch-size", "4", "--rank", "64", "--width", "128", "--beta", ".1",
         "--weight", ".1", "--lr", ".0003", "--temperature", ".05"]),
        ("sr_lka.platonic.extract", common + ["--split", "train", "val", "--model-path", str(args.dino_model),
         "--output-root", str(args.runs / "../assets/dino/regions"), "--batch-size", "64", "--limit-images", "0"]),
        ("sr_lka.platonic.target_intent", shared + ["--split", "train", "val", "--train-references", "2048",
         "--batch-size", "4", "--cache-only"]),
        ("sr_lka.platonic.intent_examples", shared + ["--batch-size", "4"]),
        ("sr_lka.platonic.task_edit_tokens", shared + ["--split", "train", "val", "--limit", "0", "--batch-size", "4"]),
        ("sr_lka.train_readout", shared + ["--fit-heads", "--method", args.method]),
        ("sr_lka.platonic.dual_inference", shared + dino + ["--pack-only"]),
    ]
    if args.method in ("short", "reference"):
        stages.append(("sr_lka.platonic.short_inference", shared + dino + ["--split", "val"]))
    for module, options in stages:
        print(f"Running {module}", flush=True)
        subprocess.run(launcher + [module] + options, check=True)
    if args.method == "reference":
        module = "sr_lka.platonic.reference_inference"
        subprocess.run([sys.executable, "-m", module, *shared, *dino, "--calibrate"], check=True)
        subprocess.run(launcher + [module, *shared, *dino, "--split", "val"], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("fashioniq", "cirr"))
    parser.add_argument("--method", choices=("short", "dual", "reference"), default="short")
    parser.add_argument("--gpus", type=int, default=2, help="Local GPU count used by each distributed stage.")
    parser.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    parser.add_argument("--dino-model", type=Path, default=Path("../DINO/dinov3-vitl16-pretrain-lvd1689m"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--fit-heads", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.gpus < 1:
        parser.error("--gpus must be positive")
    if args.fit_heads:
        fit_heads(args)
    else:
        rebuild(args)
