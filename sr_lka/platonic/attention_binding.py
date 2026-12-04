"""Learn which native visual attention should change for the edit, keeping every backbone weight frozen."""
import argparse
from pathlib import Path
import runpy
import time

import torch
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm

from gallery_cache import shard_file, shards
from metrics import scope_signature
from runtime import digest_file, distributed, model_signature, read_json, save_tensor, stage_directory, write_json
from sr_lka.experiments.witness_transport import describe
from sr_lka.gallery_objective import GalleryObjective
from sr_lka.platonic import terminal_attention as attention
from sr_lka.platonic.dense_parts import directory, load_parts, summarize_field
from sr_lka.platonic.prompt_agreement import legal_rows
from sr_lka.platonic.task_edit_head import holdout
from sr_lka.platonic.train_moment_rotation import prepare
from sr_lka.train import plot_loss


def selection(refs, limit_fit, limit_held):
    fit, held = holdout(refs)
    generator = torch.Generator().manual_seed(42)
    fit = fit[torch.randperm(len(fit), generator=generator)[:limit_fit or len(fit)]]
    chosen, seen = [], set()
    for i in held[torch.randperm(len(held), generator=generator)].tolist():
        ref = int(refs[i])
        if ref not in seen:
            chosen.append(i)
            seen.add(ref)
        if limit_held and len(chosen) == limit_held:
            break
    if (limit_fit and len(fit) != limit_fit) or (limit_held and len(chosen) != limit_held):
        raise ValueError("Insufficient reference-disjoint training rows")
    return fit.tolist(), chosen


def cache(args, data, qwen, rows, wrapper, dest):
    device = data.refs.device
    names = [data.bench.queries[i].reference for i in rows]
    unique = list(dict.fromkeys(names))
    by_name = {n:i for i,n in enumerate(unique)}
    dino, footprint, masses = load_parts(args, "train", unique, device)
    lookup = {n:i for i,n in enumerate(data.names)}
    q = qwen[[lookup[n] for n in unique]]
    fields = {"aligned":(footprint, masses)}
    qparts = [summarize_field(F.normalize(v.float(), dim=-1).reshape(len(v),7,7,-1)) for v in q.split(128)]
    qkeys, qfoot, qmass = [torch.cat([r[k] for r in qparts]).to(device) for k in ("keys","footprint","mass")]
    fields["qwen"] = qfoot, qmass
    shared_q = torch.cat([F.normalize(f.float() @ F.normalize(v.float(), dim=-1), dim=-1)
                          for f,v in zip(footprint.split(128), q.split(128), strict=True)])
    permutation = torch.rand(dino.shape[:2], generator=torch.Generator().manual_seed(42)).argsort(1).to(device)
    keys = dict(aligned=torch.cat((dino,shared_q.half()), dim=-1),
                permuted=torch.cat((dino.gather(1,permutation[:,:,None].expand_as(dino)),shared_q.half()), dim=-1),
                qwen=torch.cat((F.pad(qkeys,(0,1024-qkeys.size(-1))),qkeys),dim=-1))
    packed = []
    for a,b in tqdm(list(shards(len(rows), args.batch)), desc="Measure native terminal attention"):
        file = shard_file(dest / "features", a, b, "pt")
        chosen = [data.bench.queries[i] for i in rows[a:b]]
        if not file.exists():
            ids = [by_name[n] for n in names[a:b]]
            group = {k:(p[ids],m[ids]) for k,(p,m) in fields.items()}
            part = attention.extract(wrapper,[data.bench.image_paths[r.reference] for r in chosen],
                                     [r.caption for r in chosen],group)
            save_tensor(file,dict(keys=[r.key for r in chosen],stats=part))
        item = torch.load(file,map_location="cpu",weights_only=True)
        if item["keys"] != [r.key for r in chosen]:
            raise ValueError("Terminal cache query IDs changed")
        packed.append(item["stats"])
    stats = {k:torch.cat([v[k] for v in packed]).to(device) for k in packed[0]}
    ids = [by_name[n] for n in names]
    return stats, {k:v[ids] for k,v in keys.items()}


class Gate(nn.Module):
    def __init__(self, visual_width, heads):
        super().__init__()
        self.text = nn.Sequential(nn.LayerNorm(2048), nn.Linear(2048,64))
        self.visual = nn.Sequential(nn.LayerNorm(visual_width), nn.Linear(visual_width,64))
        self.output = nn.Linear(64,heads)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, text, visual, uniform):
        if uniform:
            visual = visual.mean(1,keepdim=True).expand_as(visual)
        joint = torch.tanh(self.text(text)[:,None] * self.visual(visual.float()))
        return 4 * torch.tanh(self.output(joint).transpose(1,2))


def ranks(obj, vectors, ids):
    result = []
    for j in torch.arange(len(ids),device=ids.device).split(128):
        ix = ids[j]
        scores = vectors[j] @ obj.gallery.T
        gold = obj.target[ix,None]
        value = scores.gather(1,gold)
        ties = scores.eq(value) & (torch.arange(scores.size(1),device=ids.device) < gold)
        result.append(1+((scores.gt(value)|ties)&legal_rows(obj,ix)).sum(1))
    return torch.cat(result)


def run(args, device):
    data, _, qwen, _, _ = prepare(args,device)
    fit, held = selection(data.refs,args.fit,args.held)
    rows = fit + held
    wrapper_file = args.model_path / "scripts/qwen3_vl_embedding.py"
    cls = runpy.run_path(str(wrapper_file))["Qwen3VLEmbedder"]
    wrapper = cls(str(args.model_path), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True)
    wrapper.model.eval().requires_grad_(False)
    decoder = wrapper.model.language_model
    obj = GalleryObjective(data.bench,data.bench.queries,data.names,data.gallery[0])
    root = args.runs / args.dataset / "sr_lka_attention_binding" / f"fit-{args.fit}-held-{args.held}"
    cfg = dict(keys=[data.bench.queries[i].key for i in rows], scope=scope_signature(data.bench), batch=args.batch,
               reader=digest_file(Path(attention.__file__)), model=model_signature(args.model_path),
               dense=digest_file(directory(args,"train")/"complete.json"), wrapper=digest_file(wrapper_file))
    with stage_directory(root/"cache",cfg,args.clean,0) as dest:
        stats, keys = cache(args,data,qwen,rows,wrapper,dest)
    mapping = torch.tensor(rows,device=device)
    test = torch.arange(len(fit),len(rows),device=device)
    before = ranks(obj,stats["native"][test],mapping[test])
    for mode in ("aligned","permuted","uniform","qwen","label_aware"):
        arm = "qwen" if mode=="qwen" else "aligned"
        key = keys["permuted" if mode=="permuted" else arm]
        p, v, residual = stats[arm+"_p"], stats[arm+"_v"], stats["residual"]
        dest = root/mode
        settings = dict(source=digest_file(Path(__file__)), cache=digest_file(root/"cache/config.json"),
                        epochs=args.epochs, mode=mode, seed=42)
        with stage_directory(dest,settings,args.clean,0):
            if (dest/"complete.json").is_file():
                continue
            torch.manual_seed(42)
            network = Gate(key.size(-1),p.size(1)).to(device)
            aware = mode=="label_aware"
            gate = nn.Parameter(torch.zeros(len(test),p.size(1),9,device=device)) if aware else None
            optimizer = torch.optim.AdamW([gate] if aware else network.parameters(),lr=.25 if aware else .002,
                                          weight_decay=0. if aware else .01)
            history = []
            if (dest/"last.pt").is_file():
                state = torch.load(dest/"last.pt",map_location=device,weights_only=True)
                network.load_state_dict(state["net"])
                optimizer.load_state_dict(state["opt"])
                history = state["history"]
                if aware:
                    gate.data.copy_(state["gate"])
            def logits(i):
                return 4*torch.tanh(gate[i-len(fit)]) if aware else network(data.text[mapping[i]],key[i],mode=="uniform")
            for epoch in range(len(history),24 if aware else args.epochs):
                start = time.monotonic()
                order = torch.randperm(len(test) if aware else len(fit),
                                       generator=torch.Generator().manual_seed(42+epoch)).to(device)
                if aware:
                    order = test[order]
                total = 0.
                for i in tqdm(order.split(64),desc=f"{mode} {epoch+1}"):
                    x = attention.read(decoder,residual[i],p[i],v[i],logits(i))
                    loss = obj.loss_from_scores(x@obj.gallery.T,mapping[i],.04)/len(i)
                    if not loss.isfinite():
                        raise ValueError("Invalid native attention retrieval loss")
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                    total += len(i)*float(loss.detach())
                history.append(dict(epoch=epoch+1,loss=total/len(order),seconds=time.monotonic()-start))
                save_tensor(dest/"last.pt",dict(net=network.state_dict(),opt=optimizer.state_dict(),history=history,
                                                gate=gate.detach() if aware else None))
            with torch.no_grad():
                pred = torch.cat([attention.read(decoder,residual[i],p[i],v[i],logits(i)) for i in test.split(128)])
                after = ranks(obj,pred,mapping[test])
                phi = (pred*stats["native"][test]).sum(1).clamp(-1,1).acos().rad2deg()
                report = dict(held=len(test),fit=len(fit),uses_held_target_labels=aware,
                              parameters=sum(p.numel() for p in network.parameters()) if not aware else gate.numel(),
                              mrr_before=describe(before.float().reciprocal().tolist()),mrr=describe(after.float().reciprocal().tolist()),
                              paired_mrr=describe((after.float().reciprocal()-before.float().reciprocal()).tolist()),
                              median_degrees=float(phi.median()),mean_visual_attention=float(p[test,:,1:].sum(-1).mean()))
                save_tensor(dest/"ranks.pt",dict(rows=mapping[test],before=before,after=after,angle=phi))
                if not aware:
                    save_tensor(dest/"weights.pt",network.state_dict())
                plot_loss(history,dest/"loss.png")
                write_json(dest/"complete.json",report)
                print(args.dataset,mode,report["paired_mrr"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=("fashioniq","cirr"),required=True)
    p.add_argument("--fit",type=int,default=2048)
    p.add_argument("--held",type=int,default=256)
    p.add_argument("--epochs",type=int,default=8)
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--runs",type=Path,default=Path("../CIR_data/runs"))
    p.add_argument("--data-root",type=Path,default=Path("../CIR_data/datasets"))
    p.add_argument("--model-path",type=Path,default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    p.add_argument("--clean",action="store_true")
    p.set_defaults(split="train",pixels=448)
    args=p.parse_args()
    with distributed() as (_,world,device):
        if world!=1 or min(args.fit,args.held)<0 or min(args.batch,args.epochs)<1:
            p.error("Assign one GPU per dataset and a valid sampling budget")
        run(args,device)
