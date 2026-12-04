"""Replay Qwen's upper decoder on cached image-conditioned edit tokens and learn a retrieval probe."""

import argparse
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm

from gallery_cache import shard_file, shards
from metrics import PROTOCOL, scope_signature, summarize
from model import CIRModel, INSTRUCTION
from runtime import digest_file, distributed, model_signature, read_json, save_tensor, stage_directory, synchronize, write_json
from sr_lka.experiments.gallery_metric import paired_cutoffs
from sr_lka.experiments.plot_location_evidence import effects
from sr_lka.experiments.replay import _validation, score_replay
from sr_lka.features import _legacy, load_tensor
from sr_lka.platonic.full_gallery import complete_query
from sr_lka.platonic.instruction_readout import TrainingRows
from sr_lka.platonic.transfer import dino_cache, load_dino, load_native, native_stage
from sr_lka.train import plot_loss
from sr_lka.train_dual_view import fit_phase


PROMPT = "Represent the target image after applying the requested change to the reference image."
SHARD_ROWS = 64


def packed_batch(bank, offsets, ids):
    starts = offsets[ids]
    counts = offsets[ids + 1] - starts
    width = int(counts.max()) if ids.numel() else 1
    positions = torch.arange(width, device=ids.device)[None, :]
    index = (starts[:, None] + positions).clamp_max(len(bank) - 1)
    return bank[index], positions < counts[:, None]


def layer_inputs(language, x, valid):
    # Text occupies a single linear sequence on all three native rotary axes. The edit
    # prefix and readout have no grid tokens after the L14 cache boundary.
    pos = torch.arange(x.size(1), device=x.device).expand(x.size(0), -1)
    rotary = language.rotary_emb(x, pos.unsqueeze(0).expand(3, -1, -1))
    causal = (pos[:, :, None] >= pos[:, None, :]) & valid[:, None, :]
    mask = x.new_zeros(causal.shape).masked_fill_(~causal, torch.finfo(x.dtype).min)
    return dict(position_embeddings=rotary, attention_mask=mask[:, None], position_ids=pos, use_cache=False)


@torch.no_grad()
def prompt_anchor(model):
    # A real assistant-prefix terminal at the input to block 15 supplies the initial
    # readout token. Its lower-layer context is the same fixed task prompt for every row.
    chat = [dict(role="system", content=[dict(type="text", text=INSTRUCTION)]),
            dict(role="user", content=[dict(type="text", text=PROMPT)])]
    text = model.processor.apply_chat_template([chat], tokenize=False, add_generation_prompt=True)
    batch = model.processor(text=text, padding=True, return_tensors="pt").to(model.backbone.device)
    positions = batch.attention_mask.nonzero()[-1, 1]
    saved = []
    handle = model.backbone.language_model.layers[14].register_forward_pre_hook(
        lambda _module, args: saved.append(args[0][0, positions].detach().clone()))
    try:
        model.backbone(**batch, use_cache=False, return_dict=True)
    finally:
        handle.remove()
    if len(saved) != 1 or saved[0].shape != (2048,) or saved[0].dtype != torch.bfloat16:
        raise ValueError("Qwen block-15 input for the fixed readout prompt was not captured")
    return saved[0]


def original_tokens(args, native, split):
    main = args.runs / args.dataset / "main"
    cfg = read_json(main.parent / "sr_lka_tokens/train/sr_lka/config.json")
    replay = native.replay
    if split == "train":
        feats = _legacy(main / "cache", replay.bench, replay.names, cfg["inputs"], cfg["base_model"], 0)
        if feats is None:
            raise FileNotFoundError("Missing original L14 training edit-token archive")
    else:
        names, feats = _validation(main, replay.bench, cfg["base_model"])
        if names != replay.names:
            raise ValueError("Original validation token archive and gallery differ")
    return feats.early.to(native.coords.device), feats.offsets.to(native.coords.device)


@torch.no_grad()
def prepare(args, native, rows, model, split, dest, rank, world):
    device = rows.device
    language = model.backbone.language_model
    folder = dest / f"block28_input_{split}"
    keys = [native.replay.bench.queries[i].key for i in rows.tolist()]
    with stage_directory(folder, dict(rows=len(rows), scope=scope_signature(native.replay.bench),
                         parent=digest_file(dest / "config.json"), split=split, shard=SHARD_ROWS), False, rank):
        needed = [(a,b) for a,b in shards(len(rows), SHARD_ROWS, rank, world)
                  if not shard_file(folder, a, b, "pt").exists()]
        if needed:
            early, offsets = original_tokens(args, native, split)
            anchor = prompt_anchor(model)
            for a, b in tqdm(needed, desc=f"Replay Qwen blocks 15–27 ({split})", disable=rank != 0):
                ids = rows[a:b]
                lengths = offsets[ids+1] - offsets[ids]
                pos = torch.arange(int(lengths.max())+1, device=device)[None, :]
                valid = pos <= lengths[:, None]
                where = (offsets[ids, None] + pos).clamp_max(len(early)-1)
                x = torch.where((pos < lengths[:, None])[:, :, None], early[where], anchor)
                kwargs = layer_inputs(language, x, valid)
                for block in language.layers[14:27]:
                    x = block(x, **kwargs)
                save_tensor(shard_file(folder, a, b, "pt"), dict(keys=keys[a:b], lengths=(lengths+1).cpu(),
                            tokens=x[valid].cpu().contiguous()))
        synchronize()
        banks, counts = [], []
        for a, b in shards(len(rows), SHARD_ROWS):
            part = load_tensor(shard_file(folder, a, b, "pt"))
            x, n = part["tokens"], part["lengths"]
            if (part["keys"] != keys[a:b] or n.shape != (b-a,) or n.min() < 1 or x.shape != (int(n.sum()), 2048)
                    or x.dtype != torch.bfloat16 or not x.isfinite().all()):
                raise ValueError(f"Invalid {split} Qwen replay shard {a}:{b}")
            banks.append(x.to(device))
            counts.append(n)
    lens = torch.cat(counts).to(device)
    return torch.cat(banks), F.pad(lens.cumsum(0), (1, 0))


class RetrievalProbe(nn.Module):
    def __init__(self, rank):
        super().__init__()
        self.prompt = nn.Parameter(torch.zeros(2048))
        self.down = nn.Linear(2048, rank, bias=False)
        self.up = nn.Linear(rank, 2048, bias=False)
        nn.init.zeros_(self.up.weight)
        self.mix_logit = nn.Parameter(torch.tensor(math.log(.2 / .8) / 4.))

    def forward(self, language, bank, offsets, ids):
        x, valid = packed_batch(bank, offsets, ids)
        last = valid.long().sum(1) - 1
        rr = torch.arange(len(ids), device=ids.device)
        anchor = x[rr, last].float()
        rms = anchor.square().mean(1, keepdim=True).clamp_min(1.e-8).sqrt()
        shift = self.prompt + self.up(F.gelu(self.down(anchor/rms)))
        x = x.clone()
        x[rr, last] = (anchor + rms * shift.tanh()).to(x.dtype)
        out = language.layers[-1](x, **layer_inputs(language, x, valid))
        return F.normalize(language.norm(out[rr, last]).float(), dim=1)


def retrieval_space(args, native, split):
    path = args.runs / "_checks/platonic_full_gallery" / args.dataset
    cfg = read_json(path / "config.json")
    if (cfg["adapter"] != digest_file(native_stage(args)/"adapter.pt") or cfg["protocol"] != PROTOCOL
            or cfg["dino"][split] != digest_file(dino_cache(args, split))):
        raise ValueError("The fixed 4:1 map belongs to different encoders or image features")
    device = native.coords.device
    basis = load_tensor(native_stage(args) / "adapter.pt")["weights"]["basis"]
    base, _ = complete_query(native, {k: v.to(device) for k, v in basis.items()})
    dino = load_dino(args, split, native.replay)
    mapping = load_tensor(path / "maps.pt")
    aligned = (dino - mapping["dcenter"].to(device)) @ mapping["ridge"].to(device)
    index = .8 * native.base_gallery + .2 * mapping["ridge_gain"].to(device) * aligned
    return base, index


def run_split(args, model, split, dest, rank, world):
    native = load_native(args, split)
    replay, device = native.replay, native.coords.device
    rows = torch.arange(len(replay.refs), device=device)
    if split == "train" and args.train_limit:
        if args.train_limit > len(rows):
            raise ValueError("Training limit exceeds this training split")
        rows = torch.randperm(len(rows), generator=torch.Generator().manual_seed(42))[:args.train_limit].sort().values.to(device)
    bank, offsets = prepare(args, native, rows, model, split, dest, rank, world)
    if split == "val" and rank != 0:
        return
    base, index = retrieval_space(args, native, split)
    torch.manual_seed(42)
    head = RetrievalProbe(args.rank).to(device)
    language = model.backbone.language_model

    def scores(local):
        # A short final global batch can assign no rows to one DDP rank. All learned
        # parameters still join fit_phase's explicit gradient sum on that rank.
        if not local.numel():
            zero = sum(p.sum() * 0. for p in head.parameters())
            return index.new_zeros((0, len(index))) + zero
        gtrows = rows[local]
        predicted = head(language, bank, offsets, local)
        base_query = base[gtrows]
        delta = predicted - replay.queries[gtrows]
        query = torch.cat((base_query[:, :2048] + (4. * head.mix_logit).sigmoid() * delta,
                           base_query[:, 2048:]), dim=1)
        return query @ index.T

    if split == "train":
        history = fit_phase(head, scores, TrainingRows(replay.objective, rows), args, dest, "global", rank, world)
        if rank == 0:
            write_json(dest / "history.json", history)
            plot_loss(history, dest / "loss.png")
            save_tensor(dest / "probe.pt", dict(count=len(rows), weights={k: v.cpu() for k,v in head.state_dict().items()}))
    else:
        ckpt = load_tensor(dest/"probe.pt")
        head.load_state_dict(ckpt["weights"])
        head.eval()
        with torch.no_grad():
            ranks = []
            result = score_replay(replay, scores, batch_size=args.eval_batch, records=ranks)
        prior = args.runs / "_checks/platonic_full_gallery" / args.dataset
        old = read_json(prior / "ranks_native_plus_dino_ridge.json")
        if [r["key"] for r in old] != [q.key for q in replay.bench.queries]:
            raise ValueError("The fixed 4:1 comparison uses different validation queries")
        result.update(versus_fixed_fusion=effects(replay.bench, ranks, old), changes=paired_cutoffs(args.dataset, old, ranks))
        write_json(dest/"ranks.json", ranks)
        write_json(dest/"summary.json", dict(probe=result, fixed_fusion=summarize(args.dataset, old)["metrics"],
                   scope=scope_signature(replay.bench), terminal_mix=float((4.*head.mix_logit).sigmoid()),
                   train_queries=ckpt["count"], trainable=sum(p.numel() for p in head.parameters())))
        print(args.dataset, result["metrics"], result["versus_fixed_fusion"], flush=True)


def run(args, rank, world, device):
    split_size = f"sample-{args.train_limit}" if args.train_limit else "all"
    dest = args.runs / "_checks/platonic_latent_reader" / args.dataset / split_size
    cfg = {}
    if rank == 0:
        stage = native_stage(args)
        sig = model_signature(args.model_path)
        if read_json(stage/"config.json")["base_model"] != sig:
            raise ValueError("The decoder checkpoint differs from the one producing cached L14 tokens")
        cfg = {k: getattr(args, k) for k in ("dataset","rank","epochs","lr","temperature","global_batch","train_limit")}
        cfg.update(model=sig, source=digest_file(Path(__file__)), protocol=PROTOCOL, prompt=PROMPT, seed=42,
                   reader_maps=digest_file(args.runs/"_checks/platonic_full_gallery"/args.dataset/"maps.pt"))
    with stage_directory(dest, cfg, args.clean, rank):
        if (dest/"summary.json").exists() or (args.train_only and (dest/"probe.pt").exists()):
            return
        model = CIRModel(args.model_path).to(device).eval()
        if model.depth != 28 or model.hidden_size != 2048:
            raise ValueError("The reader requires the Qwen3-VL-Embedding-2B 28-block checkpoint")
        if not (dest/"probe.pt").exists():
            run_split(args, model, "train", dest, rank, world)
        synchronize()
        if not args.train_only:
            run_split(args, model, "val", dest, rank, world)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset", required=True, choices=("fashioniq","cirr"))
    cli.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    cli.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    cli.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    cli.add_argument("--train-limit", type=int, default=0)
    cli.add_argument("--train-only", action="store_true")
    cli.add_argument("--epochs", type=int, default=12)
    cli.add_argument("--global-batch", type=int, default=96)
    cli.add_argument("--rank", type=int, default=16)
    cli.add_argument("--lr", type=float, default=.001)
    cli.add_argument("--temperature", type=float, default=.05)
    cli.add_argument("--eval-batch", type=int, default=64)
    cli.add_argument("--clean", action="store_true")
    args = cli.parse_args()
    if (args.train_limit < 0 or min(args.epochs,args.global_batch,args.rank,args.eval_batch) < 1
            or not all(math.isfinite(x) and x > 0 for x in (args.lr,args.temperature))):
        cli.error("Invalid training budget or model dimensions")
    with distributed() as (rank, world, device):
        run(args, rank, world, device)
