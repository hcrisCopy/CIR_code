"""Predict the native retrieval gradient and reallocate its attention at a fixed KL budget."""
import argparse
from pathlib import Path
import runpy

import torch
from torch.nn import functional as F
from tqdm import tqdm

from gallery_cache import shard_file, shards
from runtime import digest_file, distributed, read_json, save_tensor, stage_directory, write_json
from sr_lka.experiments.witness_transport import describe
from sr_lka.gallery_objective import GalleryObjective
from sr_lka.platonic.attention_binding import ranks, selection
from sr_lka.platonic.kernel_target import load_frozen
from sr_lka.platonic.terminal_attention import finish, read


def slope(decoder, residual, obj, ids, text):
    # Differentiate the exact single native retrieval output w.r.t. its pre-projection head values.
    n = len(ids)
    delta = torch.zeros(n,2048,device=residual.device,requires_grad=True)
    z = finish(decoder,residual + decoder.layers[-1].self_attn.o_proj(delta.to(residual.dtype)))
    gold = -.04 * obj.loss_from_scores(z@obj.gallery.T,ids,.04)
    observed = torch.autograd.grad(gold,delta,retain_graph=True)[0]
    semantic = torch.autograd.grad((z*text).sum(),delta)[0]
    return observed.detach(),semantic.detach()


def features(native, edit, reference):
    return torch.cat([F.normalize(v.float(),dim=1) for v in (native,edit,reference)],dim=1) / 3**.5


def fit_map(x, y):
    x, y = x.double(), y.double()
    _, _, right = torch.linalg.svd(y,full_matrices=False)
    basis = right[:32].T.contiguous()
    kernel = x @ x.T
    factors = x.T @ torch.linalg.solve(kernel + .15*torch.eye(len(x),device=x.device,dtype=x.dtype), y @ basis)
    return factors.float(),basis.float()


def tilt(p, v, direction, mode, budget=.02):
    if p.min() <= 0:
        raise ValueError("Expected positive mass in every grouped part")
    mean = v.float()/p.unsqueeze(-1)
    utility = ((mean[:,:,1:] - mean[:,:,:1]) * direction.reshape(-1,16,1,128)).sum(-1)
    if mode=="uniform":
        avg = (utility * p[:,:,1:]).sum(-1,keepdim=True) / p[:,:,1:].sum(-1,keepdim=True)
        utility = avg.expand_as(utility)
    if mode=="shuffled":
        utility = utility.roll(4,dims=-1)
    # A scalar per query fixes the mean KL across its sixteen native attention heads.
    # A common scale preserves the relative sizes of directional derivatives across heads.
    utility = utility / utility.abs().amax((1,2),keepdim=True).clamp_min(1e-12)
    def evaluate(scale):
        s = F.pad(scale * utility,(1,0))
        logz = (p.log()+s).logsumexp(-1,keepdim=True)
        modified = (p.log()+s-logz).exp()
        return (modified*(s-logz)).sum(-1).mean(1,keepdim=True).unsqueeze(-1)
    lo = torch.zeros(len(p),1,1,device=p.device)
    hi = torch.full_like(lo,32.)
    for _ in range(24):
        mid = (lo+hi)*.5
        small = evaluate(mid)<=budget
        lo,hi = torch.where(small,mid,lo),torch.where(small,hi,mid)
    gates = lo*utility
    return gates,evaluate(lo).flatten()


def run(args,device):
    data = load_frozen(args,"train",device)
    fit,held = selection(data.refs,args.fit,args.held)
    rows = fit+held
    root = args.runs/args.dataset/"sr_lka_attention_binding"/f"fit-{args.fit}-held-{args.held}"
    cache = root/"cache"
    meta = read_json(cache/"config.json")
    if meta["keys"] != [data.bench.queries[i].key for i in rows]:
        raise ValueError("Attention cache and independent held references differ")
    obj = GalleryObjective(data.bench,data.bench.queries,data.names,data.gallery[0])
    script = args.model_path/"scripts/qwen3_vl_embedding.py"
    if meta["wrapper"]!=digest_file(script):
        raise ValueError("Wrong frozen embedding wrapper")
    cls = runpy.run_path(str(script))["Qwen3VLEmbedder"]
    wrapper = cls(str(args.model_path),dtype=torch.bfloat16,attn_implementation="sdpa",local_files_only=True)
    wrapper.model.eval().requires_grad_(False)
    dec = wrapper.model.language_model
    cfg = dict(cache=digest_file(cache/"config.json"),source=digest_file(Path(__file__)),budget=.02,rank=32,ridge=.15)
    dest = root/"influence"
    with stage_directory(dest,cfg,args.clean,0):
        if (dest/"complete.json").exists():
            return
        blocks = []
        for a,b in tqdm(list(shards(len(rows),meta["batch"])),desc="Read native attention sufficient statistics"):
            batch = torch.load(shard_file(cache/"features",a,b,"pt"),map_location="cpu",weights_only=True)
            if batch["keys"] != meta["keys"][a:b]:
                raise ValueError("Unexpected input identities")
            blocks.append(batch["stats"])
        stats = {k:torch.cat([v[k] for v in blocks]).to(device) for k in blocks[0]}
        ix = torch.tensor(rows,device=device)
        x = features(stats["native"],data.keys[1][ix],data.gallery[0][data.refs[ix]])
        gold,semantic = [],[]
        for i in tqdm(torch.arange(len(ix),device=device).split(64),desc="Differentiate frozen retrieval decisions"):
            a,b = slope(dec,stats["residual"][i],obj,ix[i],data.keys[1][ix[i]])
            gold.append(a)
            semantic.append(b)
        gradient = torch.cat(gold)
        weight,basis = fit_map(x[:len(fit)],gradient[:len(fit)])
        save_tensor(dest/"map.pt",dict(weight=weight.cpu(),basis=basis.cpu()))
        test = torch.arange(len(fit),len(rows),device=device)
        predicted = x[test] @ weight @ basis.T
        text_grad = torch.cat(semantic)[test]
        initial = ranks(obj,stats["native"][test],ix[test])
        report = dict(native=describe(initial.float().reciprocal().tolist()),
                      predicted_gradient_cosine=describe(F.cosine_similarity(predicted,gradient[test]).tolist()),
                      text_gradient_cosine=describe(F.cosine_similarity(text_grad,gradient[test]).tolist()))
        all_ranks = {}
        for source,direction in (("predicted",predicted),("text",text_grad),("label_aware",gradient[test])):
            for mode in ("dino","qwen","uniform","shuffled"):
                code = "qwen" if mode=="qwen" else "aligned"
                p, v = stats[code+"_p"][test],stats[code+"_v"][test]
                with torch.no_grad():
                    gates,kl = tilt(p,v,direction,mode)
                    y = read(dec,stats["residual"][test],p,v,gates)
                    after = ranks(obj,y,ix[test])
                method = source+"_"+mode
                all_ranks[method] = after
                report[method] = dict(mrr=describe(after.float().reciprocal().tolist()),
                                      paired_mrr=describe((after.float().reciprocal()-initial.float().reciprocal()).tolist()),
                                      mean_kl=float(kl.mean()),label_aware=source=="label_aware")
        for source in ("predicted","text","label_aware"):
            for other in ("qwen","uniform","shuffled"):
                delta = all_ranks[source+"_dino"].float().reciprocal()-all_ranks[source+"_"+other].float().reciprocal()
                report[source+"_dino_minus_"+other] = describe(delta.tolist())
        save_tensor(dest/"ranks.pt",dict(rows=ix[test].cpu(),native=initial.cpu(),
                    methods={k:v.cpu() for k,v in all_ranks.items()}))
        write_json(dest/"complete.json",report)
        print(args.dataset,report["predicted_dino"],report["label_aware_dino_minus_uniform"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=("fashioniq","cirr"),required=True)
    p.add_argument("--fit",type=int,default=2048)
    p.add_argument("--held",type=int,default=256)
    p.add_argument("--runs",type=Path,default=Path("../CIR_data/runs"))
    p.add_argument("--data-root",type=Path,default=Path("../CIR_data/datasets"))
    p.add_argument("--model-path",type=Path,default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    p.add_argument("--clean",action="store_true")
    args=p.parse_args()
    with distributed() as (_,world,device):
        if world!=1:
            p.error("Assign one GPU per dataset")
        run(args,device)
