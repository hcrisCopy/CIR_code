"""Test whether a proposed target retains the visual evidence needed by its next annotated edits."""
import argparse
from collections import defaultdict
from pathlib import Path
import runpy

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from tqdm import tqdm

from metrics import scope_signature
from runtime import digest_file, distributed, model_signature, read_json, stage_directory, write_json
from sr_lka.experiments.target_description import load_image
from sr_lka.experiments.witness_transport import describe
from sr_lka.gallery_objective import GalleryObjective
from sr_lka.platonic.dense_parts import directory, load_parts
from sr_lka.platonic.part_exchange import transplant
from sr_lka.platonic.prompt_agreement import legal_rows
from sr_lka.platonic.target_intent import PROMPT
from sr_lka.platonic.task_edit_head import holdout
from sr_lka.platonic.train_moment_rotation import prepare


@torch.no_grad()
def sample(data, fold, count):
    obj = GalleryObjective(data.bench,data.bench.queries,data.names,data.gallery[0])
    fit, held = holdout(data.refs)
    if not torch.equal(fold["held"],held.cpu()) or not torch.equal(fold["fit"],fit.cpu()):
        raise ValueError("The first edit must come from the independent reference fold")
    g = F.normalize(fold["gallery"].to(data.refs.device),dim=1)
    if not torch.allclose(F.normalize(g[:,:2048],dim=1),data.gallery[0],atol=2e-5):
        raise ValueError("Fold gallery identities differ")
    q = F.normalize(fold["query"].to(g.device),dim=1)
    successors = defaultdict(list)
    for j, record in enumerate(data.bench.queries):
        successors[record.reference].append(j)
    used, cases = set(), []
    rng = torch.Generator().manual_seed(42)
    for j in torch.randperm(len(held),generator=rng).tolist():
        first = int(held[j])
        edge = data.bench.queries[first]
        if edge.reference in used or edge.target in used:
            continue
        eligible = {}
        for i in successors[edge.target]:
            second = data.bench.queries[i]
            if second.target not in {edge.reference,edge.target} | used:
                eligible.setdefault(second.target,i)
        choices = list(eligible.values())
        candidates = [choices[i] for i in torch.randperm(len(choices),generator=rng).tolist()]
        if len(candidates)<2:
            continue
        left = data.bench.queries[candidates[0]]
        right = next((i for i in candidates[1:] if data.bench.queries[i].caption!=left.caption),None)
        if right is None:
            continue
        row = held[j:j+1]
        ok = legal_rows(obj,row)[0]
        ok[obj.target[row]] = False
        hard = int((q[j]@g.T).masked_fill(~ok,-torch.inf).argmax())
        rival = data.names[hard]
        nodes = {edge.reference,edge.target,rival,left.target,data.bench.queries[right].target}
        if len(nodes)!=5 or nodes & used:
            continue
        used.update(nodes)
        cases.append(dict(first=first, next=[candidates[0],right], rival=rival))
        if len(cases)==count:
            break
    if len(cases)!=count:
        raise ValueError(f"Only {len(cases)} image-disjoint branched edit paths")
    return cases


def mask_for(footprint, part, size, shifted):
    mask = np.zeros(49,dtype=np.uint8)
    mask[footprint[part].float().cpu().argsort(descending=True,stable=True)[:12].numpy()] = 255
    grid = mask.reshape(7,7)
    if shifted:
        grid = np.roll(grid,(3,3),axis=(0,1))
    return Image.fromarray(grid).resize(size,Image.Resampling.NEAREST)


def repair(anchor, rival, names, index, dense, qw, footprint, mode):
    y, h, a, b = [index[n] for n in names]
    fields = (dense,qw) if mode in ("shared","shifted") else ((dense,) if mode=="dino" else (qw,))
    def similarity(i,j):
        return torch.stack([g[i].float() @ g[j].float().T for g in fields]).mean(0)
    # Pick the intermediate's part with different support in the two subsequent endpoints.
    diff = (similarity(y,a).amax(1) - similarity(y,b).amax(1)).abs()
    part = int(diff.argmax())
    other = int(similarity(y,h)[part].argmax())
    m = mask_for(footprint[y],part,anchor.size,mode=="shifted")
    n = mask_for(footprint[h],other,rival.size,mode=="shifted")
    img, area = transplant(rival,anchor,n,m)
    return img,dict(source=part,receiver=other,area=area)


def run(args,device):
    data, _, qwen, _, _ = prepare(args,device)
    fold = args.runs / "_checks/platonic_dual_readout" / args.dataset / "native_fold.pt"
    cases = sample(data,torch.load(fold,weights_only=True,map_location="cpu"),args.samples)
    ids = {n:i for i,n in enumerate(data.names)}
    names = set()
    for case in cases:
        r = data.bench.queries[case["first"]]
        names.update((r.target,case["rival"],*(data.bench.queries[j].target for j in case["next"])))
    names = sorted(names)
    lookup = {n:i for i,n in enumerate(names)}
    dense, footprint, _ = load_parts(args,"train",names,device)
    dense = F.normalize(dense.float(),dim=-1)
    qw = F.normalize(footprint.float() @ F.normalize(qwen[[ids[n] for n in names]].float(),dim=-1),dim=-1)
    script = args.model_path / "scripts/qwen3_vl_embedding.py"
    dest = args.runs/args.dataset/"sr_lka_next_edit_evidence"/f"held-{args.samples}"
    cfg = dict(scope=scope_signature(data.bench),cases=cases,native=digest_file(fold),source=digest_file(Path(__file__)),
               dense=digest_file(directory(args,"train")/"complete.json"),model=model_signature(args.model_path),
               wrapper=digest_file(script),seed=42)
    with stage_directory(dest,cfg,args.clean,0):
        if (dest/"complete.json").exists():
            return
        model = None
        records = []
        for i,c in enumerate(tqdm(cases,desc="Intervene on two real edits after the same intermediate image")):
            f = dest/"rows"/f"{i:04d}.json"
            start = data.bench.queries[c["first"]]
            next_edits = [data.bench.queries[j] for j in c["next"]]
            if not f.exists():
                if model is None:
                    cls = runpy.run_path(str(script))["Qwen3VLEmbedder"]
                    model = cls(str(args.model_path),dtype=torch.bfloat16,attn_implementation="sdpa",local_files_only=True)
                initial, true, hard = [load_image(data.bench.image_paths[n]) for n in (start.reference,start.target,c["rival"])]
                delta = data.gallery[0][ids[next_edits[0].target]] - data.gallery[0][ids[next_edits[1].target]]
                def gap(im):
                    inputs = [dict(image=im,text=r.caption,instruction=PROMPT) for r in next_edits]
                    vectors = F.normalize(model.process(inputs).float(),dim=1)
                    return (vectors@delta).tolist()
                gaps = {k:gap(im) for k,im in (("true",true),("rival",hard),("initial",initial))}
                prop = {}
                memo = {}
                for mode in ("shared","shifted","qwen","dino"):
                    im,choice = repair(true,hard,[start.target,c["rival"],*(r.target for r in next_edits)],
                                       lookup,dense,qw,footprint,mode)
                    # Identical selected masks imply identical original pixel inputs.
                    identity = choice["source"],choice["receiver"],mode=="shifted"
                    if identity not in memo:
                        memo[identity] = gap(im)
                    gaps[mode] = memo[identity]
                    prop[mode] = choice
                write_json(f,dict(keys=[start.key,*(r.key for r in next_edits)],source=start.reference,middle=start.target,
                                  rival=c["rival"],goals=[r.target for r in next_edits],regions=prop,gaps=gaps))
            row = read_json(f)
            if row["keys"] != [start.key,*(r.key for r in next_edits)]:
                raise ValueError("Intervention path changed")
            records.append(row)
        gaps = {k:torch.tensor([r["gaps"][k] for r in records]) for k in records[0]["gaps"]}
        margin = {k:(v[:,0]-v[:,1])/2 for k,v in gaps.items()}
        summary = {k:dict(assignment=describe((v>0).float().tolist()),margin=describe(v.tolist())) for k,v in margin.items()}
        for a,b in (("true","rival"),("true","initial"),("shared","rival"),("shared","shifted"),("shared","qwen"),("shared","dino")):
            summary[a+"_minus_"+b] = describe((margin[a]-margin[b]).tolist())
        write_json(dest/"complete.json",summary)
        print(args.dataset,summary["true_minus_rival"],summary["shared_minus_shifted"],flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=("fashioniq","cirr"),required=True)
    p.add_argument("--samples",type=int,default=96)
    p.add_argument("--runs",type=Path,default=Path("../CIR_data/runs"))
    p.add_argument("--data-root",type=Path,default=Path("../CIR_data/datasets"))
    p.add_argument("--model-path",type=Path,default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    p.add_argument("--clean",action="store_true")
    p.set_defaults(split="train",pixels=448)
    args = p.parse_args()
    with distributed() as (_,world,device),torch.inference_mode():
        if world!=1 or args.samples<1:
            p.error("Use one GPU per dataset and a positive diagnostic sample")
        run(args,device)
