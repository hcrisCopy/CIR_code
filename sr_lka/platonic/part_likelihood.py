"""Retrieve by the likelihood of matching instructed reference parts to candidate parts."""
import argparse
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm

from metrics import rank_query, scope_signature, summarize
from runtime import digest_file, distributed, read_json, save_tensor, stage_directory, write_json
from sr_lka.experiments.plot_location_evidence import effects
from sr_lka.gallery_objective import GalleryObjective
from sr_lka.platonic.dense_parts import directory, load_parts, summarize_field
from sr_lka.platonic.exchange_readout import endpoint
from sr_lka.platonic.prompt_agreement import legal_rows
from sr_lka.platonic.train_moment_rotation import prepare
from sr_lka.platonic.transfer import native_stage
from sr_lka.train import plot_loss


ARMS = ("aligned", "permuted", "pooled", "qwen", "required")
WIDTH = 32
TEMPERATURE = .035


@torch.no_grad()
def local_views(qwen, dense, footprint, mass, arm):
    blocks = []
    masses = []
    rng = torch.Generator().manual_seed(42)
    for q, d, f, m in zip(qwen.split(128), dense.split(128), footprint.split(128), mass.split(128), strict=True):
        q = F.normalize(q.float(), dim=-1)
        if arm == "qwen":
            # This control derives both its regions and their content solely from Qwen.
            own = summarize_field(q.reshape(len(q), 7, 7, -1))
            region = own["keys"].to(q.device).float()
            d = F.pad(region, (0, d.size(-1) - region.size(-1)))
            m = own["mass"].to(q.device)
        else:
            region = F.normalize(f.float() @ q, dim=-1)
        if arm == "permuted":
            order = torch.rand(d.shape[:2], generator=rng).argsort(1).to(d.device)
            region = region.gather(1, order.unsqueeze(-1).expand_as(region))
        loc = torch.cat((F.normalize(d.float(), dim=-1), region), dim=-1)
        if arm == "pooled":
            loc = (m.unsqueeze(-1) * loc).sum(1, keepdim=True).expand_as(loc)
        blocks.append(loc.half())
        masses.append(m)
    return torch.cat(blocks), torch.cat(masses)


class PartLikelihood(nn.Module):
    def __init__(self, inputs, basis):
        super().__init__()
        self.register_buffer("basis", basis)
        self.visual = nn.Sequential(nn.LayerNorm(inputs), nn.Linear(inputs, 96), nn.GELU(), nn.Linear(96, WIDTH))
        self.edit = nn.Sequential(nn.LayerNorm(2048), nn.Linear(2048, 96), nn.GELU(), nn.Linear(96, WIDTH))
        self.binding = nn.Linear(WIDTH, WIDTH, bias=False)
        self.step = nn.Parameter(torch.tensor(-1.8))

    def tokens(self, x, local, mass, text=None, optional=True):
        chart = x[:, :self.basis.size(0)] @ self.basis
        visual = F.normalize(self.visual(local.float()), dim=-1)
        if text is not None:
            direction = F.normalize(self.edit(text), dim=-1)
            angle = (self.binding(visual) * direction[:, None]).sum(-1) * WIDTH**.5
            visual = F.normalize(visual + angle.sigmoid().unsqueeze(-1) * direction[:, None], dim=-1)
            mass = (mass.log() + angle).softmax(1)
        shift = self.step.exp() * visual
        if optional:
            # The original point can explain an absent counterpart with no local displacement.
            shift = F.pad(shift, (0, 0, 0, 1))
            mass = F.pad(mass, (0, 1), value=1.) / 2
        coords = chart[:, None] + shift
        invnorm = (1 - chart.square().sum(-1, keepdim=True) + coords.square().sum(-1)).rsqrt()
        return coords, chart, invnorm, mass

    @staticmethod
    def compare(query, image, global_cosine, paired):
        a, ac, an, am = query
        b, bc, bn, bm = image
        if paired:
            local = torch.einsum("qir,qgjr->qgij", a, b)
            common = global_cosine - (ac[:, None] * bc).sum(-1)
        else:
            local = (a.flatten(0, 1) @ b.flatten(0, 1).T).reshape(len(a), a.size(1), len(b), b.size(1)).transpose(1, 2)
            common = global_cosine - ac @ bc.T
            bn, bm = bn[None], bm[None]
        # Exact cosines between full lifted unit vectors, computed without materializing them.
        similarity = (local + common[:, :, None, None]) * an[:, None, :, None] * bn.unsqueeze(-2)
        evidence = torch.logsumexp(similarity / TEMPERATURE + bm.log().unsqueeze(-2), dim=-1)
        return TEMPERATURE * (am[:, None] * evidence).sum(-1)


@torch.no_grad()
def fit_basis(gallery):
    # A common chart fitted on training images is shared by every ablation.
    idx = torch.randperm(len(gallery), generator=torch.Generator().manual_seed(42))[:4096]
    sample = gallery[idx, :2048].double()
    centered = sample - sample.mean(0)
    _, vectors = torch.linalg.eigh(centered.T @ centered)
    return vectors[:, -WIDTH:].float().contiguous()


@torch.no_grad()
def training_pools(data, base, gallery):
    obj = GalleryObjective(data.bench, data.bench.queries, data.names, gallery)
    out = []
    for ix in torch.arange(len(base), device=base.device).split(128):
        allowed = legal_rows(obj, ix)
        gold = obj.target[ix, None]
        allowed.scatter_(1, gold, False)
        if allowed.sum(1).min() < 15:
            raise ValueError("Too few valid training competitors")
        hard = (base[ix] @ gallery.T).masked_fill(~allowed, -torch.inf).topk(15, dim=1).indices
        out.append(torch.cat((gold, hard), dim=1))
    return torch.cat(out)


def fit(args, model, data, base, gallery, local, mass, pools, dest, optional):
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.02)
    history = []
    if (dest / "last.pt").is_file():
        old = torch.load(dest / "last.pt", weights_only=True, map_location=base.device)
        model.load_state_dict(old["model"])
        optimizer.load_state_dict(old["opt"])
        history = old["history"]
    n = min(args.limit or len(base), len(base))
    for epoch in range(len(history), args.epochs):
        start = time.monotonic()
        cumulative = 0.
        order = torch.randperm(n, generator=torch.Generator().manual_seed(42 + epoch)).to(base.device)
        for ix in tqdm(order.split(64), desc=f"Fit part correspondences {epoch+1}"):
            src = data.refs[ix]
            ids = pools[ix]
            unique, inverse = ids.unique(return_inverse=True)
            query = model.tokens(base[ix], local[src], mass[src], data.text[ix], optional)
            images = model.tokens(gallery[unique], local[unique], mass[unique], optional=optional)
            native_cosine = torch.einsum("qr,qgr->qg", base[ix], gallery[ids])
            scores = model.compare(query, tuple(v[inverse] for v in images), native_cosine, True)
            loss = F.cross_entropy(scores / .04, torch.zeros_like(ix))
            if not loss.isfinite():
                raise ValueError("Non-finite part likelihood")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            cumulative += len(ix) * float(loss.detach())
        history.append(dict(epoch=epoch+1, loss=cumulative/n, seconds=time.monotonic()-start))
        save_tensor(dest / "last.pt", dict(model=model.state_dict(), opt=optimizer.state_dict(), history=history))
    save_tensor(dest / "weights.pt", model.state_dict())
    plot_loss(history, dest / "loss.png")
    write_json(dest / "complete.json", dict(history=history, training=n, parameters=sum(p.numel() for p in model.parameters())))


@torch.inference_mode()
def evaluate(model, data, base, gallery, local, mass, dest, optional):
    indices = {name:i for i, name in enumerate(data.names)}
    rows = [None] * len(base)
    for cat, names in data.bench.galleries.items():
        gids = torch.tensor([indices[n] for n in names], device=base.device)
        gallery_tokens = [model.tokens(gallery[i], local[i], mass[i], optional=optional) for i in gids.split(512)]
        index = {n:i for i,n in enumerate(names)}
        qids = [i for i, query in enumerate(data.bench.queries) if query.category == cat]
        for ix in tqdm(torch.tensor(qids, device=base.device).split(32), desc=f"Rank full {cat} gallery"):
            path = dest / "rows" / f"{cat}-{int(ix[0]):06d}.json"
            if not path.exists():
                ref = data.refs[ix]
                query = model.tokens(base[ix], local[ref], mass[ref], data.text[ix], optional)
                scores = torch.cat([model.compare(query, tokens, base[ix] @ gallery[i].T, False)
                                    for i,tokens in zip(gids.split(512), gallery_tokens, strict=True)], dim=1).cpu().numpy()
                write_json(path, [rank_query(data.bench.queries[i], names, s, index)
                                  for i,s in zip(ix.tolist(), scores, strict=True)])
            batch = read_json(path)
            for i, row in zip(ix.tolist(), batch, strict=True):
                if row["key"] != data.bench.queries[i].key:
                    raise ValueError("Ranking query identity changed")
                rows[i] = row
    return rows


def run(args, device):
    data, _, qwen, _, _ = prepare(args, device)
    base, gallery = endpoint(args, data)
    dense, footprint, masses = load_parts(args, args.split, data.names, device)
    root = args.runs / args.dataset
    experiment = root / "sr_lka_part_likelihood" / (f"first-{args.limit}" if args.limit else "all")
    cfg = dict(scope=scope_signature(data.bench), source=digest_file(Path(__file__)), epochs=args.epochs,
               dense=digest_file(directory(args, args.split) / "complete.json"),
               native=digest_file(native_stage(args) / "adapter.pt"), seed=42)
    if args.split == "train":
        basis = fit_basis(gallery)
        pools = training_pools(data, base, gallery)
    else:
        basis = torch.empty((2048, WIDTH), device=device)
        parent = read_json(root / "sr_lka_exchange_readout/all/val/parent/rows.json")
        short_root = root / "sr_lka_short_readout/eval/short_readout/val/all/rankings"
        short = [row for path in sorted(short_root.glob("*.json")) for row in read_json(path)]
    for arm in args.arms:
        dest = experiment / args.split / arm
        weights = experiment / "train" / arm / "weights.pt"
        spec = dict(cfg, arm=arm)
        if args.split == "val":
            spec["trained"] = digest_file(weights)
        with stage_directory(dest, spec, args.clean, 0):
            if (dest / "complete.json").exists():
                continue
            local, mass = local_views(qwen, dense, footprint, masses, arm)
            torch.manual_seed(42)
            model = PartLikelihood(local.size(-1), basis).to(device)
            optional = arm != "required"
            if args.split == "train":
                fit(args, model, data, base, gallery, local, mass, pools, dest, optional)
            else:
                model.load_state_dict(torch.load(weights, weights_only=True, map_location=device))
                rows = evaluate(model.eval(), data, base, gallery, local, mass, dest, optional)
                report = summarize(args.dataset, rows)
                report.update(vs_parent=effects(data.bench, rows, parent), vs_short=effects(data.bench, rows, short))
                write_json(dest / "complete.json", report)
                print(args.dataset, arm, report["metrics"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=("fashioniq", "cirr"), required=True)
    p.add_argument("--split", choices=("train", "val"), required=True)
    p.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--pixels", type=int, choices=(224, 448), default=448)
    p.add_argument("--limit", type=int, default=0, help="Training prefix, zero uses all data")
    p.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    p.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    p.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    p.add_argument("--clean", action="store_true")
    args = p.parse_args()
    with distributed() as (_, world, device):
        if world != 1 or args.epochs < 1 or args.limit < 0:
            p.error("Use one GPU per dataset and a valid training budget")
        run(args, device)
