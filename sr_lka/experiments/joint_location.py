"""Compare staged, jointly fine-tuned and jointly initialized heads on one fixed raw visual basis."""

import argparse
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm

from metrics import scope_signature
from runtime import digest_file, read_json, save_tensor, stage_directory, write_json
from sr_lka.dual_view import TextViewHead
from sr_lka.experiments.gallery_metric import paired_cutoffs
from sr_lka.experiments.replay import load_replay, score_replay
from sr_lka.experiments.text_view import frozen_text
from sr_lka.experiments.vision_view import load_views
from sr_lka.features import load_tensor
from sr_lka.location import TargetLocation, affine_basis
from sr_lka.model import WeightedPlane
from sr_lka.train import plot_loss


SCHEDULE = {"warm_joint": (3, .00003), "fresh_joint": (12, .0003)}
MODEL_ARGS = dict(architecture="target_location", mode="sr_lka", variant="raw", layer=14,
                  dim=256, score_width=32, rank=64, beta=.1, width=128, weight=.1)


class JointHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.global_head = WeightedPlane(2048, 256, 32)
        self.view_head = TextViewHead(2048, 64)
        self.location_head = TargetLocation(2048, 128)

    def score(self, replay, text, coords, ids):
        features, gallery, refs = replay.features, replay.images, replay.refs[ids]
        x, q0 = gallery[refs], features.query[ids]
        edit = self.global_head.pool_edit(q0, x, *features.batch(ids))
        query = F.normalize(self.global_head.plane(q0, x, edit), dim=1)
        words = F.normalize(edit, dim=1)
        projected = self.view_head.visual(gallery)
        intent = self.view_head.weights(words, text[ids], projected[refs])
        target = self.location_head(words, text[ids], coords[refs])
        # Follow the measured staged computation before adding the location term.
        dual_query = torch.cat((query, .1 * intent), dim=1)
        dual_gallery = torch.cat((gallery, projected), dim=1)
        return dual_query @ dual_gallery.T + (.1 / math.sqrt(128)) * (target @ coords.T)


def train(head, train_replay, text, coords, folder, arm):
    epochs, lr = SCHEDULE[arm]
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=.01)
    checkpoint, history = folder / "checkpoint.pt", []
    if checkpoint.is_file():
        saved = load_tensor(checkpoint)
        head.load_state_dict(saved["head"])
        optimizer.load_state_dict(saved["optimizer"])
        history = saved["history"]
    for epoch in range(len(history), epochs):
        total = coords.new_zeros(())
        rows = torch.randperm(len(train_replay.refs), generator=torch.Generator().manual_seed(42 + epoch))
        for batch in tqdm(rows.split(256), desc=f"{arm} epoch {epoch+1}/{epochs}", leave=False):
            ids = batch.to(coords.device)
            score = head.score(train_replay, text, coords, ids)
            loss = train_replay.objective.loss_from_scores(score, ids, .05)
            optimizer.zero_grad(set_to_none=True)
            (loss / len(ids)).backward()
            nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            total += loss.detach()
        history.append(dict(epoch=epoch + 1, loss=float(total / len(rows))))
        save_tensor(checkpoint, dict(head=head.state_dict(), optimizer=optimizer.state_dict(), history=history))
        print(arm, history[-1], flush=True)
    plot_loss(history, folder / "loss.png")
    write_json(folder / "history.json", history)


def payload(head, basis, signature, dataset):
    weights = {name: mod.state_dict() for name, mod in head.named_children()}
    weights["basis"] = basis
    return dict(dataset=dataset, base_model=signature, model_args=MODEL_ARGS,
                weights={g: {k: v.detach().cpu() for k, v in d.items()} for g, d in weights.items()})


def run(args, folder):
    dataset, device = args.dataset, torch.device("cuda:0")
    root, checks = args.runs / dataset / "sr_lka_tokens/train/sr_lka", args.runs / "_checks"
    dual = checks / "upgrade_text_view" / dataset
    stage = checks / "upgrade_complement" / dataset
    files = dict(global_head=root / "adapter.pt", view_head=dual / "both/checkpoint.pt",
                 location_head=stage / "raw/checkpoint.pt", basis=stage / "axes.pt")
    old_cfg, dcfg, lcfg = [read_json(p) for p in (root/"config.json", dual/"both/config.json", stage/"config.json")]
    signature = old_cfg["base_model"]
    config = dict(dataset=dataset, train_scope=old_cfg["train_scope"], base_model=signature, seed=42,
                  schedule={k: list(v) for k, v in SCHEDULE.items()}, batch=256, temperature=.05, model=MODEL_ARGS,
                  hashes={k: digest_file(v) for k, v in files.items()}, source=digest_file(Path(__file__)))
    if (dcfg["adapter_sha"] != config["hashes"]["global_head"] or lcfg["dual"] != config["hashes"]["view_head"]
            or dcfg["train_scope"] != config["train_scope"] or dcfg["view"] != "both"):
        raise ValueError("The staged heads refer to different frozen query models or training sets")
    with stage_directory(folder, config, args.clean, 0):
        if (folder / "summary.json").is_file():
            return
        replays = [load_replay(dataset, s, args.runs, args.data_root, device, keep_features=True)
                   for s in ("train", "val")]
        train_replay, val = replays
        if (scope_signature(train_replay.bench) != config["train_scope"]
                or scope_signature(val.bench) != dcfg["val_scope"]):
            raise ValueError("Train/validation scopes do not match the staged control")
        basis = affine_basis(load_tensor(files["basis"]), "raw")
        basis = {k: v.to(device) for k, v in basis.items()}
        features = []
        for r in replays:
            directory = checks / "upgrade_vision" / dataset / "features" / r.bench.split
            vc = read_json(directory / "config.json")
            if vc["scope"] != scope_signature(r.bench) or vc["base_model"] != signature:
                raise ValueError("Visual cache mismatch")
            visual, regions = load_views(directory, r)
            del regions
            z = r.images @ basis["native"] + visual.squeeze(1) @ basis["visual"] + basis["offset"]
            text = frozen_text(args.model_path, r.bench, dual / "text_cache" / r.bench.split, signature, device)
            features.append((text, z))
        old = load_tensor(files["global_head"])
        view = load_tensor(files["view_head"])
        loc = load_tensor(files["location_head"])
        if len(loc["history"]) != 12 or len(view["history"]) != 12:
            raise ValueError("The staged initialization must contain the completed fit for both heads")
        baseline_ranks = []
        summary = {}
        for arm in ("staged", "warm_joint", "fresh_joint"):
            torch.manual_seed(42)
            head = JointHead().to(device)
            if arm != "fresh_joint":
                head.global_head.load_state_dict(old["weights"]["adapter"])
                head.view_head.load_state_dict(view["head"])
                head.location_head.load_state_dict({k: v for k, v in loc["model"].items()
                                                    if not k.startswith("precision.")})
            dest = folder / arm
            if arm in SCHEDULE:
                train(head, train_replay, *features[0], dest, arm)
                save_tensor(dest / "adapter.pt", payload(head, basis, signature, dataset))
            head.eval()
            ranked = []
            with torch.no_grad():
                stats = score_replay(val, lambda ids: head.score(val, *features[1], ids), records=ranked)
            if arm == "staged":
                expected = read_json(stage / "summary.json")["raw"]["metrics"]
                if max(abs(stats["metrics"][k] - v) for k, v in expected.items()) > .06:
                    raise ValueError(f"Staged control differs from the preceding evaluation: {stats['metrics']}")
                baseline_ranks = ranked
            summary[arm] = dict(**stats, changes=paired_cutoffs(dataset, baseline_ranks, ranked))
            write_json(dest / "ranks.json", ranked)
            write_json(dest / "metrics.json", summary[arm])
            print(dataset, arm, stats["metrics"], flush=True)
        write_json(folder / "summary.json", summary)


def publish(args, folder):
    if args.run in {"", ".", "..", "sr_lka_tokens"} or Path(args.run).name != args.run:
        raise ValueError("Expected a separate output run name")
    src = folder / args.publish_arm
    training = read_json(folder / "config.json")
    adapter = load_tensor(src / "adapter.pt")
    if adapter["dataset"] != args.dataset or adapter["model_args"] != MODEL_ARGS:
        raise ValueError("Deployment checkpoint is for a different architecture or dataset")
    config = dict(training=training, arm=args.publish_arm, adapter_source=digest_file(src / "adapter.pt"))
    dest = args.runs / args.dataset / args.run / "train/sr_lka"
    with stage_directory(dest, config, args.clean, 0):
        if not (dest / "adapter.pt").exists():
            history = read_json(src / "history.json")
            plot_loss(history, dest / "loss.png")
            write_json(dest / "history.json", history)
            save_tensor(dest / "adapter.pt", adapter)
    print(f"Published {args.publish_arm}: {dest / 'adapter.pt'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("fashioniq", "cirr"), required=True)
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    parser.add_argument("--publish-arm", choices=tuple(SCHEDULE))
    parser.add_argument("--run", default="sr_lka_joint_location")
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()
    folder = args.runs / "_checks/upgrade_joint_location" / args.dataset
    if args.publish_arm:
        publish(args, folder)
    else:
        run(args, folder)
