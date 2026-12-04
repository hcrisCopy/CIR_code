"""Measure one query-candidate angle in a metric induced by their observed part changes."""
import argparse
import math
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm

from metrics import rank_query, scope_signature, summarize
from runtime import digest_file, distributed, read_json, save_tensor, stage_directory, write_json
from sr_lka.experiments.plot_location_evidence import effects
from sr_lka.platonic.dense_parts import directory, load_parts, summarize_field
from sr_lka.platonic.exchange_readout import endpoint
from sr_lka.platonic.part_likelihood import training_pools
from sr_lka.platonic.train_moment_rotation import prepare
from sr_lka.platonic.transfer import native_stage
from sr_lka.train import plot_loss


ARMS = ("shared","misbound","qwen","no_text")


@torch.no_grad()
def image_parts(q, d, dense, foot, mass, weight, mode):
    # The frozen map was learned from differences induced by exchanging original image pixels.
    _,_,vh = torch.linalg.svd(weight.double(),full_matrices=False)
    basis = vh[:16].T.float().contiguous()
    mapping = weight @ basis
    random = torch.Generator().manual_seed(42)
    sketch = torch.linalg.qr(torch.randn(dense.size(-1),64,generator=random)).Q.to(q.device)
    permutation = torch.rand(len(q),9,generator=random).argsort(1).to(q.device)
    keys, physical, masses = [], [], []
    for qb,db,zb,fb,mb in zip(q.split(128),d.split(128),dense.split(128),foot.split(128),mass.split(128),strict=True):
        qb,db = F.normalize(qb.float(),dim=-1),F.normalize(db.float(),dim=-1)
        if mode=="qwen":
            own = summarize_field(qb.reshape(len(qb),7,7,-1))
            fb,mb = own["footprint"].to(q.device),own["mass"].to(q.device)
        local_q = fb.float() @ qb
        if mode=="qwen":
            key = F.pad(F.normalize(local_q,dim=-1),(0,64))
            values = local_q
        else:
            key = torch.cat((F.normalize(local_q,dim=-1),F.normalize(zb.float()@sketch,dim=-1)),dim=-1)/math.sqrt(2)
            values = torch.cat((local_q,fb.float()@db),dim=-1)
        keys.append(key)
        physical.append(values@mapping)
        masses.append(mb)
    return basis,torch.cat(keys),torch.cat(physical),torch.cat(masses),permutation


class ChangeMetric(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.words = nn.Sequential(nn.LayerNorm(2048),nn.Linear(2048,64),nn.Tanh())
        self.region = nn.Sequential(nn.LayerNorm(width),nn.Linear(width,64),nn.Tanh())
        self.output = nn.Linear(64,2)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def coefficients(self, edit, key, mass, mode):
        context = self.words(edit)
        if mode=="no_text":
            context = torch.ones_like(context)
        preference,log_stretch = self.output(self.region(key)*context[:,None]).unbind(-1)
        mixture = (mass.log()+preference).softmax(-1)
        # M is a convex combination of SPD rank-one axial stretches.
        return mixture * torch.expm1(3*torch.tanh(log_stretch/3))


def metric_cosine(cosine, query, candidate, axes, coeff):
    qa = (query[:,None,None]*axes).sum(-1)
    ca = (candidate[:,:,None]*axes).sum(-1)
    k = coeff[:,None]
    qnorm = 1+(k*qa.square()).sum(-1)
    cnorm = 1+(k*ca.square()).sum(-1)
    return (cosine+(k*qa*ca).sum(-1))*(qnorm*cnorm).rsqrt()


def score(data, ref, cols, coeff, cosine, qc, gc, parts, mode):
    _,key,val,mass,perm = parts
    affinity = key[ref][:,None] @ key[cols].transpose(-1,-2)
    prob = (affinity/.075+mass[cols].log().unsqueeze(-2)).softmax(-1)
    receiver = val[cols]
    if mode=="misbound":
        receiver = receiver.gather(-2,perm[cols].unsqueeze(-1).expand_as(receiver))
    # Each displacement compares a real candidate to the same part of the actual reference.
    delta = prob @ receiver - val[ref][:,None]
    axes = F.normalize(delta,dim=-1)
    return metric_cosine(cosine,qc,gc[cols],axes,coeff)


def check_geometry(device):
    gen = torch.Generator().manual_seed(42)
    q,g = [F.normalize(torch.randn(1,20,generator=gen).double().to(device),dim=-1) for _ in range(2)]
    axes = F.normalize(torch.randn(9,16,generator=gen).double().to(device),dim=-1)
    k = (torch.linspace(-2,2,9,device=device,dtype=q.dtype).exp()-1)/9
    full = F.pad(axes,(0,4))
    matrix = torch.eye(20,device=device,dtype=q.dtype)+full.T@(k[:,None]*full)
    if torch.linalg.eigvalsh(matrix).min()<=0:
        raise ValueError("The learned comparison must be positive definite")
    exact = ((q@matrix@g.T)/((q@matrix@q.T)*(g@matrix@g.T)).sqrt())
    calc = metric_cosine(q@g.T,q[:,:16],g[None,:,:16],axes[None,None],k[None])
    torch.testing.assert_close(calc,exact,atol=1e-9,rtol=1e-9)


def run(args,device):
    check_geometry(device)
    data,task,q,d,_ = prepare(args,device)
    base,gallery = endpoint(args,data)
    dense,foot,mass = load_parts(args,args.split,data.names,device)
    root = args.runs/args.dataset
    source = root/"sr_lka_part_exchange/paired-fit-256-held-64/weights.pt"
    physical = torch.load(source,weights_only=True,map_location=device)
    exp = root/"sr_lka_part_change_metric"/("all" if not args.limit else f"first-{args.limit}")
    cfg = dict(scope=scope_signature(data.bench),dense=digest_file(directory(args,args.split)/"complete.json"),
               exchange=digest_file(source),base=digest_file(native_stage(args)/"adapter.pt"),
               code=digest_file(Path(__file__)),epochs=args.epochs,seed=42)
    if args.split=="train":
        pool = training_pools(data,base,gallery)
    else:
        parent = read_json(root/"sr_lka_exchange_readout/all/val/parent/rows.json")
        short_dir = root/"sr_lka_short_readout/eval/short_readout/val/all/rankings"
        short = [r for f in sorted(short_dir.glob("*.json")) for r in read_json(f)]
    for mode in args.arms:
        dest=exp/args.split/mode
        trained=exp/"train"/mode/"weights.pt"
        config=dict(cfg,arm=mode)
        if args.split=="val":
            config["weights"]=digest_file(trained)
        with stage_directory(dest,config,args.clean,0):
            if (dest/"complete.json").is_file():
                continue
            parts=image_parts(q,d,dense,foot,mass,physical["qwen" if mode=="qwen" else "shared"],mode)
            basis,key,_,pm,_=parts
            qc,gc=base[:,:2048]@basis,gallery[:,:2048]@basis
            torch.manual_seed(42)
            net=ChangeMetric(key.size(-1)).to(device)
            if args.split=="train":
                opt=torch.optim.AdamW(net.parameters(),lr=.0008,weight_decay=.01)
                history=[]
                if (dest/"last.pt").exists():
                    resume=torch.load(dest/"last.pt",map_location=device,weights_only=True)
                    net.load_state_dict(resume["net"])
                    opt.load_state_dict(resume["opt"])
                    history=resume["history"]
                n=min(args.limit or len(base),len(base))
                for epoch in range(len(history),args.epochs):
                    order=torch.randperm(n,generator=torch.Generator().manual_seed(42+epoch)).to(device)
                    total,start=0.,time.monotonic()
                    for ix in tqdm(order.split(96),desc=f"{mode} natural competitors {epoch+1}"):
                        ref,cols=data.refs[ix],pool[ix]
                        k=net.coefficients(data.text[ix],key[ref],pm[ref],mode)
                        ordinary=(base[ix,None]*gallery[cols]).sum(-1)
                        measured=score(data,ref,cols,k,ordinary,qc[ix],gc,parts,mode)
                        loss=F.cross_entropy(measured/.04,torch.zeros_like(ix))
                        if not loss.isfinite():
                            raise ValueError("Invalid angular retrieval loss")
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        opt.step()
                        total+=float(loss.detach())*len(ix)
                    history.append(dict(epoch=epoch+1,loss=total/n,seconds=time.monotonic()-start))
                    save_tensor(dest/"last.pt",dict(net=net.state_dict(),opt=opt.state_dict(),history=history))
                save_tensor(trained,net.state_dict())
                plot_loss(history,dest/"loss.png")
                write_json(dest/"complete.json",dict(training=n,parameters=sum(p.numel() for p in net.parameters()),history=history))
            else:
                net.load_state_dict(torch.load(trained,map_location=device,weights_only=True))
                with torch.inference_mode():
                    rows=evaluate(data,base,gallery,qc,gc,net.eval(),parts,mode,dest)
                report=summarize(args.dataset,rows)
                report.update(vs_parent=effects(data.bench,rows,parent),vs_short=effects(data.bench,rows,short))
                write_json(dest/"complete.json",report)
                print(args.dataset,mode,report["metrics"],flush=True)


def evaluate(data,base,gallery,qc,gc,net,parts,mode,dest):
    _,key,_,mass,_=parts
    names={n:i for i,n in enumerate(data.names)}
    records=[None]*len(base)
    for cat,group in data.bench.galleries.items():
        cols=torch.tensor([names[n] for n in group],device=base.device)
        index={n:i for i,n in enumerate(group)}
        selected=[i for i,r in enumerate(data.bench.queries) if r.category==cat]
        for ix in tqdm(torch.tensor(selected,device=base.device).split(16),desc=f"{mode} complete {cat} gallery"):
            f=dest/"rows"/f"{cat}-{int(ix[0]):06d}.json"
            if not f.exists():
                ref=data.refs[ix]
                k=net.coefficients(data.text[ix],key[ref],mass[ref],mode)
                scores=torch.cat([score(data,ref,c[None],k,base[ix]@gallery[c].T,qc[ix],gc,parts,mode)
                                  for c in cols.split(160)],dim=1).cpu().numpy()
                write_json(f,[rank_query(data.bench.queries[i],group,s,index) for i,s in zip(ix.tolist(),scores,strict=True)])
            rows=read_json(f)
            for i,row in zip(ix.tolist(),rows,strict=True):
                if row["key"]!=data.bench.queries[i].key:
                    raise ValueError("Full-gallery result IDs differ")
                records[i]=row
    return records


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=("fashioniq","cirr"),required=True)
    p.add_argument("--split",choices=("train","val"),required=True)
    p.add_argument("--arms",nargs="+",choices=ARMS,default=list(ARMS))
    p.add_argument("--epochs",type=int,default=3)
    p.add_argument("--limit",type=int,default=0)
    p.add_argument("--runs",type=Path,default=Path("../CIR_data/runs"))
    p.add_argument("--data-root",type=Path,default=Path("../CIR_data/datasets"))
    p.add_argument("--model-path",type=Path,default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    p.add_argument("--clean",action="store_true")
    p.set_defaults(pixels=448)
    args=p.parse_args()
    with distributed() as (_,world,device):
        if world!=1 or args.limit<0 or args.epochs<1:
            p.error("Use one GPU per dataset and a valid fit budget")
        run(args,device)
