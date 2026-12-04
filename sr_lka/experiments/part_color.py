"""Does binding measured color to DINO parts help reject plausible but incomplete edits?"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from metrics import scope_signature, summarize
from runtime import digest_file, distributed, read_json, save_tensor, stage_directory, write_json
from sr_lka.experiments.evidence_order import primary, ranking, precedence, train_lists, val_lists
from sr_lka.features import load_tensor
from sr_lka.gallery_objective import GalleryObjective
from sr_lka.platonic.graph_edit_probe import interval
from sr_lka.platonic.intent_composer import intent
from sr_lka.platonic.kernel_target import load_frozen
from sr_lka.platonic.patch_constraints import linear, ridge
from sr_lka.platonic.prompt_agreement import legal_rows
from sr_lka.platonic.task_edit_head import holdout
from sr_lka.platonic.train_patch_constraints import patch_bank


MODES = ("binding","shuffled","independent")
MARGINS = (None,0.,.75,1.5,3.)
PALETTE = ((20,20,20),(118,118,118),(240,240,240),(180,30,35),(240,133,29),(230,211,56),
           (57,139,65),(42,162,167),(52,99,185),(65,46,108),(165,78,154),(226,153,168),(133,91,60))


class Swatches(Dataset):
    def __init__(self,paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self,i):
        with Image.open(self.paths[i]) as raw:
            return torch.from_numpy(np.array(raw.convert("RGB").resize((56,56),Image.Resampling.BOX)))


def lab(rgb):
    rgb = rgb.float()/255
    rgb = torch.where(rgb>.04045,((rgb+.055)/1.055).pow(2.4),rgb/12.92)
    mat = rgb.new_tensor([[.4124564,.3575761,.1804375],[.2126729,.7151522,.072175],
                          [.0193339,.119192,.9503041]])
    xyz = (rgb @ mat.T)/rgb.new_tensor([.95047,1.,1.08883])
    f = torch.where(xyz>(6/29)**3,xyz.clamp_min(1e-12).pow(1/3),xyz/(3*(6/29)**2)+4/29)
    x,y,z = f.unbind(-1)
    return torch.stack((116*y-16,500*(x-y),200*(y-z)),dim=-1)


def descriptors(args,data,path,device):
    if path.exists():
        bank = load_tensor(path)
        if bank["names"]!=data.names:
            raise ValueError("Binding feature IDs differ")
        return {m:bank[m].to(device) for m in MODES}
    patches,basis = patch_bank(args,data.bench,data.names)
    proto = load_tensor(args.runs/args.dataset/"sr_lka_region_transport/train/dense/head.pt")
    if basis!=proto["basis"]:
        raise ValueError("Local visual words use another basis")
    centers = proto["centers"].to(device)
    palette = lab(centers.new_tensor(PALETTE))
    loader = DataLoader(Swatches([data.bench.image_paths[n] for n in data.names]),batch_size=64,
                        num_workers=4,shuffle=False)
    rng = torch.Generator().manual_seed(42)
    out = {m:[] for m in MODES}
    start = 0
    for rgb in tqdm(loader,desc=f"绑定原图颜色与 DINO 区域 {data.bench.split}"):
        n = len(rgb)
        parts = (patches[start:start+n].to(centers) @ centers.T / .07).softmax(-1)
        points = lab(rgb.to(device)).view(n,-1,3)
        color = (-torch.cdist(points,palette.expand(n,-1,-1)).square()/(2*18**2)).softmax(-1)
        color = color.view(n,14,4,14,4,-1).mean((2,4)).reshape(n,196,-1)
        perm = torch.rand(n,196,generator=rng).argsort(1).to(device)
        shuffled = color.gather(1,perm[:,:,None].expand_as(color))
        p,c = parts.mean(1),color.mean(1)
        independent = p[:,:,None]*c[:,None,:]
        for mode,table in zip(MODES,(parts.transpose(1,2)@color/196,parts.transpose(1,2)@shuffled/196,
                                     independent),strict=True):
            # Identical first-order marginals in all three models. The control shuffles within each image.
            residual = (table-independent)/(independent+.001).sqrt()
            out[mode].append(torch.cat((p.sqrt(),c.sqrt(),residual.flatten(1)),dim=1).cpu())
        start += n
    if start!=len(data.names):
        raise ValueError("Incomplete image table")
    all_values = {m:torch.cat(v) for m,v in out.items()}
    save_tensor(path,dict(names=data.names,**all_values))
    return {m:v.to(device) for m,v in all_values.items()}


def projection(x,rows,width):
    x = x[rows]
    center = x.mean(0)
    g = x-center
    eig,v = torch.linalg.eigh((g.T @ g/len(g)).double())
    proj = v[:,-width:]*eig[-width:].clamp_min(eig[-1]*.005).rsqrt()
    return center,proj.float()


def project(x,params):
    return (x-params[0])@params[1]


def fit(data,task,tables):
    keep,_ = holdout(data.refs)
    obj = GalleryObjective(data.bench,data.bench.queries,data.names,data.gallery[0])
    seen = torch.cat((data.refs[keep],obj.target[keep])).unique()
    mask = torch.zeros(len(data.names),device=task.device,dtype=torch.bool)
    mask[seen] = True
    rivals = []
    for rows in keep.split(64):
        legal = legal_rows(obj,rows)&mask
        legal.scatter_(1,obj.target[rows,None],False)
        rivals.append((task[rows]@data.gallery[0].T).masked_fill(~legal,-torch.inf).topk(16,dim=1).indices)
    rivals = torch.cat(rivals)
    edit = task-data.gallery[0][data.refs]
    cue = projection(edit,keep,128)
    h = project(edit[keep],cue)
    state = dict(cue=cue)
    for mode,table in tables.items():
        basis = projection(table,seen,48)
        z = project(table,basis)
        source = z[data.refs[keep]]
        features = torch.cat((h,source),dim=1)
        pos = z[obj.target[keep]]
        neg = z[rivals]
        # Conditional LDA with regressions for the positive and nearest-negative means.
        diff = ridge(features,pos-neg.mean(1),.5)
        a = pos-linear(features,ridge(features,pos,.5))
        b = (neg-linear(features,ridge(features,neg.mean(1),.5))[:,None,:]).flatten(0,1)
        cov = .5*(a.T@a/len(a)+b.T@b/len(b))
        cov.diagonal().add_(.2*cov.diagonal().mean())
        state[mode] = dict(basis=basis,diff=diff,precision=torch.linalg.inv(cov))
    return state


def run(args,device):
    bench,names,cases = train_lists(args,device) if args.split=="train" else val_lists(args,device)
    data = load_frozen(args,args.split,device)
    if names!=data.names:
        raise ValueError("Binding gallery order differs from parent")
    directory = args.runs/"_checks/part_color"/args.dataset/args.split
    training = directory.parent/"train"
    source = args.runs/args.dataset/"sr_lka_region_transport/train/dense/head.pt"
    cfg = dict(source=digest_file(Path(__file__)),scope=scope_signature(bench),dictionary=digest_file(source))
    if args.split=="val":
        cfg.update(lock=digest_file(training/"summary.json"),fit=digest_file(training/"fit.pt"))
    with stage_directory(directory,cfg,args.clean,0):
        tables = descriptors(args,data,directory/"features.pt",device)
        task = intent(args,data,device)
        if args.split=="train" and not (training/"fit.pt").exists():
            save_tensor(training/"fit.pt",fit(data,task,tables))
        state = torch.load(training/"fit.pt",map_location=device,weights_only=True)
        rows = [c["row"] for c in cases]
        h = project(task[rows]-data.gallery[0][data.refs[rows]],state["cue"])
        ids = {n:i for i,n in enumerate(names)}
        top = torch.tensor([[ids[n] for n in c["top"]] for c in cases],device=device)
        catnames = [bench.queries[i].category for i in rows]
        cat = torch.tensor([sorted(set(catnames)).index(c) for c in catnames])
        report = dict(n=len(cases),models={})
        for mode in MODES:
            m = state[mode]
            z = project(tables[mode],m["basis"])
            q = linear(torch.cat((h,z[data.refs[rows]]),dim=1),m["diff"])@m["precision"]
            llr = torch.einsum("bd,bkd->bk",q,z[top]).cpu().numpy()
            llr /= llr.std(1,keepdims=True).clip(min=1e-5)
            grid = MARGINS if args.split=="train" else (None,read_json(training/"summary.json")["models"][mode]["margin"])
            by_margin = [[ranking(c,bench.queries[c["row"]],precedence(s,marg))
                          for c,s in zip(cases,llr,strict=True)] for marg in grid]
            values = torch.stack([primary(args.dataset,r) for r in by_margin],dim=1)
            def choose(mask):
                return int(torch.stack([values[mask&(cat==v)].mean(0) for v in cat.unique()]).mean(0).argmax())
            best = choose(torch.ones_like(cat,dtype=torch.bool)) if args.split=="train" else 1
            detail = dict(margin=grid[best],metrics=summarize(args.dataset,by_margin[best])["metrics"],
                          delta=interval(values[:,best]-values[:,0],cat))
            if args.split=="train":
                folds = torch.randperm(len(rows),generator=torch.Generator().manual_seed(42))%3
                out = values[:,0].clone()
                for k in range(3):
                    out[folds==k] = values[folds==k,choose(folds!=k)]
                detail["oof"] = interval(out-values[:,0],cat)
                detail["active_only"] = summarize(args.dataset,by_margin[1])["metrics"]
            report["models"][mode] = detail
            write_json(directory/f"{mode}.json",by_margin[best])
        report["parent"] = summarize(args.dataset,by_margin[0])["metrics"]
        write_json(directory/"summary.json",report)
        print(args.dataset,report,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=("cirr","fashioniq"),required=True)
    p.add_argument("--split",choices=("train","val"),required=True)
    p.add_argument("--runs",type=Path,default=Path("../CIR_data/runs"))
    p.add_argument("--data-root",type=Path,default=Path("../CIR_data/datasets"))
    p.add_argument("--model-path",type=Path,default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    p.add_argument("--dino-model",type=Path,default=Path("../DINO/dinov3-vitl16-pretrain-lvd1689m"))
    p.add_argument("--clean",action="store_true")
    p.set_defaults(workers=4,clean_queries=False,references=2048,limit=0)
    args=p.parse_args()
    args.depth = 64 if args.dataset=="fashioniq" else 16
    with distributed() as (_,world,device),torch.inference_mode():
        if world!=1:
            p.error("Use one GPU per dataset")
        run(args,device)
