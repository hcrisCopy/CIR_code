"""Train or transfer the same local rotation head on an unchanged benchmark gallery."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm

from metrics import PROTOCOL, rank_query, scope_signature, summarize
from runtime import digest_file, distributed, read_json, save_tensor, stage_directory, write_json
from sr_lka.experiments.plot_location_evidence import effects
from sr_lka.features import load_tensor
from sr_lka.gallery_objective import GalleryObjective
from sr_lka.platonic import local_rotation as rot
from sr_lka.platonic import shared_rotation as shared
from sr_lka.platonic.intent_composer import intent
from sr_lka.platonic.kernel_target import load_frozen
from sr_lka.platonic.paired_patch_grid import directory, load_grid
from sr_lka.platonic.prompt_agreement import legal_rows
from sr_lka.platonic.train_region_transport import mine
from sr_lka.train import plot_loss


MODES = ("rotation","permuted","qwen","linear")


def output(args,ds):
    run = "sr_lka_shared_rotation" if args.architecture=="shared" else "sr_lka_local_rotation"
    return args.runs/ds/run/(f"first-{args.limit}" if args.limit else "all")


def model(args,frame,mode):
    if args.architecture=="tangent":
        return rot.LocalRotation()
    return shared.SharedRotation(frame["single" if mode=="qwen" else "shared"])


def prepare(args,device):
    data = load_frozen(args,args.split,device)
    task = F.normalize(intent(args,data,device),dim=1)
    references = [q.reference for q in data.bench.queries]
    names,q,d = load_grid(args,args.split,references)
    lookup = {n:i for i,n in enumerate(names)}
    source = torch.tensor([lookup[n] for n in references],device=device)
    valid = torch.tensor([bool(q.caption.strip()) for q in data.bench.queries],device=device)
    return data,task,q.to(device),d.to(device),source,valid


def apply_frame(q,d,frame):
    pairs = [rot.coordinates(i,j,frame) for i,j in zip(q.split(256),d.split(256),strict=True)]
    q,d = (torch.cat(x).half() for x in zip(*pairs,strict=True))
    rng = torch.Generator().manual_seed(42)
    index = torch.rand(d.shape[:2],generator=rng).argsort(1).to(d.device)
    return q,d,d.gather(1,index[:,:,None].expand_as(d))


def inputs(data,task,fields,source,valid,rows,mode):
    q,d,permuted = fields
    return (task[rows],data.gallery[0][data.refs[rows]],q[source[rows]].float(),
            (permuted if mode=="permuted" else d)[source[rows]].float(),mode,valid[rows])


def train(args,device):
    data,task,q,d,source,valid = prepare(args,device)
    rows = torch.arange(len(task),device=device)
    if args.limit:
        rows = rows[:args.limit]
    root = output(args,args.dataset)/"train"
    cfg = dict(dataset=args.dataset,split="train",scope=scope_signature(data.bench),source=digest_file(Path(rot.__file__)),
               trainer=digest_file(Path(__file__)),grid=digest_file(directory(args,"train")/"complete.json"),
               seed=42,epochs=args.epochs,limit=args.limit)
    if args.architecture=="shared":
        cfg["shared_rotation"] = digest_file(Path(shared.__file__))
    with stage_directory(root,cfg,args.clean,0):
        # Equal weight per training reference; sampled once, before any triplet optimization.
        active = source[rows].unique()
        sample = active[torch.randperm(len(active),generator=torch.Generator().manual_seed(42))[:1024].to(device)]
        obj = GalleryObjective(data.bench,data.bench.queries,data.names,data.gallery[0])
        if not (root/"frame.pt").exists():
            frame = rot.bridge(q[sample],d[sample])
            if args.architecture=="shared":
                frame["shared"],frame["single"] = shared.edit_axes(*data.gallery,data.refs[rows],obj.target[rows])
            save_tensor(root/"frame.pt",{k:v.cpu() for k,v in frame.items()})
        else:
            frame = {k:v.to(device) for k,v in load_tensor(root/"frame.pt").items()}
        fields = apply_frame(q,d,frame)
        del q,d
        neg = mine(task,data.gallery[0],obj,rows)
        for mode in args.modes:
            dst = root/mode
            if (dst/"complete.json").exists():
                continue
            torch.manual_seed(42)
            net = model(args,frame,mode).to(device)
            optim = torch.optim.AdamW(net.parameters(),lr=.0005,weight_decay=.02)
            path = dst/"last.pt"
            history = []
            if path.exists():
                last = torch.load(path,map_location=device,weights_only=True)
                net.load_state_dict(last["net"])
                optim.load_state_dict(last["optim"])
                history = last["history"]
            for epoch in range(len(history),args.epochs):
                sample = torch.randperm(len(rows),generator=torch.Generator().manual_seed(42+epoch))
                total = 0.
                start = time.monotonic()
                for ix in tqdm(rows[sample.to(device)].split(128),desc=f"{args.dataset} {mode} epoch {epoch+1}"):
                    gt = obj.target[ix]
                    candidates,inverse = torch.cat((gt,neg[ix].flatten())).unique(return_inverse=True)
                    mask = legal_rows(obj,ix)[:,candidates]
                    optim.zero_grad(set_to_none=True)
                    y = net(*inputs(data,task,fields,source,valid,ix,mode))
                    logits = (y@data.gallery[0][candidates].T)/.035
                    loss = F.cross_entropy(logits.masked_fill(~mask,-torch.inf),inverse[:len(ix)])
                    if not loss.isfinite():
                        raise ValueError("Nonfinite local-edit training objective")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
                    optim.step()
                    total += float(loss.detach())*len(ix)
                history.append(dict(epoch=epoch+1,loss=total/len(rows),seconds=time.monotonic()-start))
                save_tensor(path,dict(history=history,net=net.state_dict(),optim=optim.state_dict()))
            save_tensor(dst/"weights.pt",{k:v.cpu() for k,v in net.state_dict().items()})
            plot_loss(history,dst/"loss.png")
            write_json(dst/"complete.json",dict(history=history,parameters=sum(p.numel() for p in net.parameters()),
                    weights=digest_file(dst/"weights.pt"),frame=digest_file(root/"frame.pt"),queries=len(rows)))
            print(args.dataset,mode,history[-1],flush=True)


def rankings(data,vectors):
    ids = {n:i for i,n in enumerate(data.names)}
    records = [None]*len(vectors)
    for cat,names in data.bench.galleries.items():
        ix = [i for i,q in enumerate(data.bench.queries) if q.category==cat]
        index = {n:i for i,n in enumerate(names)}
        gallery = data.gallery[0][[ids[n] for n in names]]
        for rows in torch.tensor(ix,device=vectors.device).split(128):
            scores = (vectors[rows]@gallery.T).cpu().numpy()
            for i,s in zip(rows.tolist(),scores,strict=True):
                records[i] = rank_query(data.bench.queries[i],names,s,index)
    return records


@torch.inference_mode()
def evaluate(args,device):
    source_ds = args.source or args.dataset
    root = output(args,source_ds)/"train"
    dest = output(args,source_ds)/"eval"/args.dataset
    data,task,q,d,source,valid = prepare(args,device)
    frame = {k:v.to(device) for k,v in load_tensor(root/"frame.pt").items()}
    fields = apply_frame(q,d,frame)
    del q,d
    cfg = dict(source_dataset=source_ds,eval_dataset=args.dataset,protocol=PROTOCOL,scope=scope_signature(data.bench),
               training=digest_file(root/"config.json"),grid=digest_file(directory(args,"val")/"complete.json"),
               frame=digest_file(root/"frame.pt"),source=digest_file(Path(__file__)))
    with stage_directory(dest,cfg,args.clean,0):
        base = rankings(data,task)
        original = args.runs/args.dataset/"sr_lka_short_readout/eval/short_readout/val/all"
        short = [r for file in sorted((original/"rankings").glob("*.json")) for r in read_json(file)]
        if [r["key"] for r in short]!=[q.key for q in data.bench.queries] or read_json(original/"complete.json")["scope"]!=cfg["scope"]:
            raise ValueError("Short-readout benchmark comparison is missing or misaligned")
        report = dict(queries=len(base),base=summarize(args.dataset,base)["metrics"],
                      short=summarize(args.dataset,short)["metrics"],models={})
        q,d,p = fields
        report["patch_cosine"] = dict(matched=float((q.float()*d.float()).sum(-1).mean()),
                                      permuted=float((q.float()*p.float()).sum(-1).mean()))
        for mode in args.modes:
            net = model(args,frame,mode).to(device).eval()
            weights = root/mode/"weights.pt"
            if digest_file(weights)!=read_json(root/mode/"complete.json")["weights"]:
                raise ValueError("Local rotation weights disagree with training")
            net.load_state_dict(load_tensor(weights))
            checks = (mode,"permuted") if mode=="rotation" else (mode,)
            for condition in checks:
                label = mode if mode==condition else "rotation_with_permuted_test_positions"
                vectors = torch.cat([net(*inputs(data,task,fields,source,valid,rows,condition))
                                     for rows in torch.arange(len(task),device=device).split(128)])
                records = rankings(data,vectors)
                write_json(dest/f"{label}.json",records)
                report["models"][label] = dict(metrics=summarize(args.dataset,records)["metrics"],
                        angle_degrees=float(torch.rad2deg(torch.acos((vectors*task).sum(1).clamp(-1,1))).mean()),
                        vs_task=effects(data.bench,records,base),vs_short=effects(data.bench,records,short))
        if "rotation" in args.modes:
            correct = read_json(dest/"rotation.json")
            for k in report["models"]:
                report["models"][k]["rotation_minus_model"] = effects(data.bench,correct,read_json(dest/f"{k}.json"))
        write_json(dest/"complete.json",report)
        print(source_ds,"->",args.dataset,report,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=("fashioniq","cirr"),required=True)
    p.add_argument("--source",choices=("fashioniq","cirr"),help="Training dataset for zero-refit transfer")
    p.add_argument("--split",choices=("train","val"),required=True)
    p.add_argument("--architecture",choices=("tangent","shared"),default="tangent")
    p.add_argument("--modes",nargs="+",choices=(*MODES,"global"))
    p.add_argument("--epochs",type=int,default=8)
    p.add_argument("--limit",type=int,default=0)
    p.add_argument("--runs",type=Path,default=Path("../CIR_data/runs"))
    p.add_argument("--data-root",type=Path,default=Path("../CIR_data/datasets"))
    p.add_argument("--model-path",type=Path,default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    p.add_argument("--clean",action="store_true")
    args=p.parse_args()
    if args.modes is None:
        args.modes = list(MODES)+(["global"] if args.architecture=="shared" else [])
    if args.architecture=="tangent" and "global" in args.modes:
        p.error("Global-plane control belongs to the shared-subspace architecture")
    if args.epochs<1 or args.limit<0 or (args.split=="train" and args.source):
        p.error("Invalid training scope")
    with distributed() as (_,world,device):
        if world!=1:
            p.error("Run one source dataset per GPU")
        (train if args.split=="train" else evaluate)(args,device)
