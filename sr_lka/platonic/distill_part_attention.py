"""Learn the conditional part distribution favored by a training target's retrieval gradient."""
import argparse
from pathlib import Path
import runpy
import time

import torch
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm

from runtime import digest_file, distributed, read_json, save_tensor, stage_directory, write_json
from sr_lka.experiments.witness_transport import describe
from sr_lka.gallery_objective import GalleryObjective
from sr_lka.platonic.attention_binding import ranks, selection
from sr_lka.platonic.attention_influence import features, slope, tilt
from sr_lka.platonic.attention_mass import read_held, split_gate
from sr_lka.platonic.dense_parts import directory, load_parts, summarize_field
from sr_lka.platonic.kernel_target import load_frozen
from sr_lka.platonic.paired_patch_grid import load_grid
from sr_lka.platonic.terminal_attention import read
from sr_lka.train import plot_loss


def part_keys(args, bench, references, device):
    unique = list(dict.fromkeys(references))
    dino, _, _ = load_parts(args, args.split, unique, device)
    names, field, _ = load_grid(args, args.split, {r.reference for r in bench.queries})
    index = {name:i for i,name in enumerate(names)}
    q = field[[index[n] for n in unique]]
    qparts = [summarize_field(F.normalize(z.to(device).float(), dim=-1).reshape(len(z),7,7,-1))["keys"]
              for z in q.split(128)]
    qwen = F.pad(torch.cat(qparts).to(device), (0, dino.size(-1)-q.size(-1)))
    order = torch.rand(dino.shape[:2], generator=torch.Generator().manual_seed(42)).argsort(1).to(device)
    shuffled = dino.gather(1, order[:,:,None].expand_as(dino))
    lookup = {n:i for i,n in enumerate(unique)}
    ids = [lookup[n] for n in references]
    return {k:v[ids] for k,v in dict(dino=dino, qwen=qwen, shuffled=shuffled).items()}


class PartReader(nn.Module):
    def __init__(self, width=24):
        super().__init__()
        self.mass = nn.Sequential(nn.Linear(6144, 48), nn.Tanh(), nn.Linear(48, 16))
        self.context = nn.Linear(6144, 16*width)
        self.region = nn.Linear(1024, width)
        self.value = nn.Linear(128, width)
        self.head = nn.Parameter(torch.zeros(16, width))
        nn.init.zeros_(self.mass[-1].weight)
        nn.init.zeros_(self.mass[-1].bias)

    def forward(self, x, region, p, v):
        # Relative local values describe what each head would actually read at that position.
        cond = p[:,:,1:] / p[:,:,1:].sum(-1,keepdim=True)
        value = v[:,:,1:].float()/p[:,:,1:,None]
        value = F.layer_norm(value-(cond[:,:,:,None]*value).sum(2,keepdim=True), (value.size(-1),))
        x = F.layer_norm(x, (x.size(-1),))
        cue = self.context(x).view(len(x),16,1,-1)
        part = self.region(F.layer_norm(region.float(), (region.size(-1),)))[:,None]
        position = (torch.tanh(self.value(value) + part) * torch.tanh(cue) * self.head[None,:,None]).sum(-1)
        _, spatial = split_gate(p, 6*torch.tanh(position/6))
        return 6*torch.tanh(self.mass(x)/6)[:,:,None], spatial


def teach(decoder, data, obj, rows, stats, count):
    # Only fit rows are differentiated. Held targets are reserved for reporting ranks.
    targets = {k:[] for k in ("aligned", "qwen")}
    for i in tqdm(torch.arange(count, device=rows.device).split(64), desc="Derive supervised part distributions"):
        direction, _ = slope(decoder, stats["residual"][i], obj, rows[i], data.keys[1][rows[i]])
        for k in targets:
            p, v = stats[k+"_p"][i], stats[k+"_v"][i]
            gates, _ = tilt(p, v, direction, k)
            logits = p.log() + F.pad(gates, (1,0))
            targets[k].append(logits.softmax(-1))
    return {k:torch.cat(v) for k,v in targets.items()}


def train_arm(args, dest, mode, x, key, p, v, target, fit_size):
    torch.manual_seed(42)
    model = PartReader().to(x.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    history = []
    if (dest/"last.pt").is_file():
        step = torch.load(dest/"last.pt", map_location=x.device, weights_only=True)
        model.load_state_dict(step["model"])
        optimizer.load_state_dict(step["optimizer"])
        history = step["history"]
    for epoch in range(len(history),args.epochs):
        started, total = time.monotonic(), 0.
        order = torch.randperm(fit_size, generator=torch.Generator().manual_seed(42+epoch)).to(x.device)
        for i in tqdm(order.split(96), desc=f"Learn {mode} part selection {epoch+1}"):
            image, spatial = model(x[i],key[i],p[i],v[i])
            prob = target[i]
            visual = prob[:,:,1:].sum(-1)
            log_odds = p[i,:,1:].sum(-1).log() - p[i,:,0].log()
            mass_loss = F.binary_cross_entropy_with_logits(log_odds + image.squeeze(-1), visual)
            teacher = prob[:,:,1:] / visual.unsqueeze(-1)
            log_conditional = F.log_softmax(p[i,:,1:].log()+spatial, dim=-1)
            loss = mass_loss - (teacher * log_conditional).sum(-1).mean()
            if not loss.isfinite():
                raise ValueError("Non-finite conditional part loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach())*len(i)
        history.append(dict(epoch=epoch+1, loss=total/fit_size, seconds=time.monotonic()-started))
        save_tensor(dest/"last.pt", dict(model=model.state_dict(), optimizer=optimizer.state_dict(), history=history))
    save_tensor(dest/"weights.pt", model.state_dict())
    plot_loss(history, dest/"loss.png")
    return model.eval()


def run(args, device):
    data = load_frozen(args, "train", device)
    fit, held = selection(data.refs,args.fit,args.held)
    rows = fit+held
    root = args.runs/args.dataset/"sr_lka_attention_binding"/f"fit-{args.fit}-held-{args.held}"
    meta = read_json(root/"cache/config.json")
    script = args.model_path/"scripts/qwen3_vl_embedding.py"
    if meta["keys"] != [data.bench.queries[i].key for i in rows] or meta["wrapper"]!=digest_file(script):
        raise ValueError("The part teacher requires matched native queries and reference identities")
    stats = read_held(root, meta, 0, rows, device)
    keys = part_keys(args, data.bench, [data.bench.queries[i].reference for i in rows], device)
    idx = torch.tensor(rows, device=device)
    test = torch.arange(len(fit),len(rows),device=device)
    x = features(stats["native"], data.keys[1][idx], data.gallery[0][data.refs[idx]])
    obj = GalleryObjective(data.bench, data.bench.queries, data.names, data.gallery[0])
    cls = runpy.run_path(str(script))["Qwen3VLEmbedder"]
    wrapper = cls(str(args.model_path), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True)
    wrapper.model.eval().requires_grad_(False)
    decoder = wrapper.model.language_model
    cfg = dict(cache=digest_file(root/"cache/config.json"), dense=digest_file(directory(args,"train")/"complete.json"),
               source=digest_file(Path(__file__)), epochs=args.epochs, seed=42, budget=.02)
    dest = root/"distilled_parts"
    with stage_directory(dest, cfg, args.clean, 0):
        if (dest/"complete.json").exists():
            return
        target = teach(decoder, data, obj, idx, stats, len(fit))
        initial = ranks(obj, stats["native"][test], idx[test])
        saved, results = {}, {}
        for mode,key in keys.items():
            code = "qwen" if mode=="qwen" else "aligned"
            p, v = stats[code+"_p"], stats[code+"_v"]
            (dest/mode).mkdir(exist_ok=True)
            net = train_arm(args, dest/mode, mode, x, key, p, v, target[code], len(fit))
            for position in (False, True):
                preds = []
                with torch.no_grad():
                    for i in test.split(96):
                        image, spatial = net(x[i],key[i],p[i],v[i])
                        gates = image + spatial if position else image.expand_as(spatial)
                        preds.append(read(decoder, stats["residual"][i], p[i], v[i], gates))
                name = mode if position else mode+"_mass"
                after = ranks(obj, torch.cat(preds), idx[test])
                saved[name] = after.cpu()
                results[name] = describe((after.float().reciprocal()-initial.float().reciprocal()).tolist())
            delta = saved[mode].float().reciprocal()-saved[mode+"_mass"].float().reciprocal()
            results[mode+"_position_at_same_mass"] = describe(delta.tolist())
        for other in ("shuffled","qwen"):
            results["dino_minus_"+other] = describe((saved["dino"].float().reciprocal()-
                                                     saved[other].float().reciprocal()).tolist())
        save_tensor(dest/"ranks.pt", dict(rows=idx[test].cpu(), native=initial.cpu(), methods=saved))
        write_json(dest/"complete.json", results)
        print(args.dataset, results["dino"], results["dino_position_at_same_mass"], flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("fashioniq","cirr"), required=True)
    parser.add_argument("--fit", type=int, default=2048)
    parser.add_argument("--held", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    parser.add_argument("--clean", action="store_true")
    parser.set_defaults(pixels=448, split="train")
    args = parser.parse_args()
    with distributed() as (_,world,device):
        if world!=1 or args.epochs<1:
            parser.error("Use one GPU per dataset and at least one epoch")
        run(args,device)
