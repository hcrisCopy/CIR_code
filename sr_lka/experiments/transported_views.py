"""Test instruction-localized original pixels on natural, independently retrieved training shortlists."""
import argparse
from collections import defaultdict
from pathlib import Path
import time

from PIL import Image
import torch
from torch.nn import functional as F
from tqdm import tqdm

from metrics import scope_signature
from runtime import digest_file, distributed, model_signature, read_json, stage_directory, write_json
from sr_lka.experiments.rival_regions import SIDE, tile
from sr_lka.features import load_tensor
from sr_lka.gallery_objective import GalleryObjective
from sr_lka.platonic.edit_correspondence import WordSelector, positions, token_inputs
from sr_lka.platonic.prompt_agreement import legal_rows
from sr_lka.platonic.task_edit_head import holdout
from sr_lka.platonic.teacher_cache import INSTRUCTION, official_model, score_pairs
from sr_lka.platonic.train_moment_rotation import prepare


MODES = ("whole","transport")
WINDOW = 3


def box(mass):
    start = F.avg_pool2d(mass.reshape(-1,1,7,7),WINDOW,stride=1).flatten(1).argmax(1)
    return [list(reversed(divmod(i,8-WINDOW))) for i in start.tolist()]


def canvas(raw, crop):
    whole = tile(raw)
    if crop is None:
        detail = whole
    else:
        x,y = crop
        edges = tuple(round(v*n/7) for v,n in zip((x,y,x+WINDOW,y+WINDOW),raw.size*2))
        detail = tile(raw.crop(edges))
    result = Image.new("RGB",(SIDE*2,SIDE),"white")
    result.paste(whole,(0,0))
    result.paste(detail,(SIDE,0))
    return result


def original(path):
    with Image.open(path) as image:
        return image.convert("RGB")


@torch.inference_mode()
def plan(args,device,selector_path,fold_path):
    data,task,q,d,_=prepare(args,device)
    tokens=token_inputs(args,data,task,device)
    net=WordSelector(tokens.late.size(1)).to(device).eval()
    net.load_state_dict(torch.load(selector_path,map_location=device,weights_only=True))
    fold=load_tensor(fold_path)
    keep,held=holdout(data.refs)
    if not torch.equal(keep.cpu(),fold["fit"]) or not torch.equal(held.cpu(),fold["held"]):
        raise ValueError("The selector and shortlist generator must exclude the same reference images")
    g=F.normalize(fold["gallery"].to(device),dim=1)
    query=F.normalize(fold["query"].to(device),dim=1)
    if len(g)!=len(data.names) or not torch.allclose(F.normalize(g[:,:2048],dim=1),data.gallery[0],atol=2e-5):
        raise ValueError("Fold gallery IDs or native image coordinates differ")
    obj=GalleryObjective(data.bench,data.bench.queries,data.names,data.gallery[0])
    order=torch.randperm(len(held),generator=torch.Generator().manual_seed(42)).tolist()
    selected,seen=[],set()
    for idx in order:
        r=data.bench.queries[int(held[idx])].reference
        if r not in seen:
            seen.add(r)
            selected.append(idx)
            if args.samples and len(selected)==args.samples:
                break
    if len(selected)<args.samples:
        raise ValueError("Too few held references")
    cases=[]
    for n in selected:
        ix=held[n:n+1]
        record=data.bench.queries[int(ix)]
        allowed=legal_rows(obj,ix)[0]
        scores=(query[n]@g.T).masked_fill(~allowed,-torch.inf)
        ids=scores.argsort(descending=True,stable=True)[:int(allowed.sum())]
        ordered=[data.names[j] for j in ids.tolist()]
        gt_rank=ordered.index(record.target)+1
        group=set(record.group) if args.dataset=="cirr" else set()
        group.discard(record.reference)
        # Natural candidates only, even when the labeled target lies outside the prefix.
        cols=ids[:args.depth]
        src=data.refs[ix]
        focus=positions(net,data,(q,d),tokens,ix,"shared").softmax(1)
        def transition(field):
            a=F.normalize(field[src].float(),dim=-1)
            b=F.normalize(field[cols].float(),dim=-1)
            return ((a@b.transpose(1,2))/.07).log_softmax(2)
        transition_joint=(.5*(transition(q)+transition(d))).softmax(2)
        localized=(focus[:,None]@transition_joint).squeeze(1)
        cases.append(dict(key=record.key,ref=record.reference,caption=record.caption,category=record.category,
                          names=ordered[:args.depth],target=record.target,rank=gt_rank,
                          group=[j for j,name in enumerate(ordered) if name in group],
                          complete_group=group.issubset(ordered),source_box=box(focus)[0],boxes=box(localized)))
    return data.bench,cases


def hit(case,order,ds):
    rank=case["rank"]
    if rank<=len(order):
        new=order.index(rank-1)+1
    else:
        new=rank
    if ds=="fashioniq":
        return [.5*(int(new<=10)+int(new<=50)),int(new<=10),int(new<=50)]
    if not case["complete_group"]:
        return None
    inside=set(case["group"])
    after=[i for i in order if i in inside]+[i for i in case["group"] if i>=len(order)]
    sub=after.index(rank-1)+1
    return [.5*(int(new<=5)+int(sub==1)),int(new<=5),int(sub==1)]


def summarize_cases(cases,records,ds):
    hits=defaultdict(list)
    for c,r in zip(cases,records,strict=True):
        result={}
        for m in ("base",*MODES):
            order=list(range(len(c["names"]))) if m=="base" else sorted(range(len(c["names"])),key=lambda i:-r[m][i])
            result[m]=hit(c,order,ds)
        if result["base"] is not None:
            hits[c["category"]].append([result[m] for m in ("base",*MODES)])
    if not hits:
        raise ValueError("No held references have a complete protocol group")
    values=[torch.tensor(x) for x in hits.values()]
    metrics=100*torch.stack([x.mean(0) for x in values]).mean(0)
    rng=torch.Generator().manual_seed(42)
    draws=torch.stack([x[torch.randint(len(x),(3000,len(x)),generator=rng)].mean(1)[:,:,0] for x in values]).mean(0)*100
    def effect(a,b):
        return dict(pp=float(metrics[a,0]-metrics[b,0]),ci95=torch.quantile(draws[:,a]-draws[:,b],torch.tensor([.025,.975])).tolist())
    return dict(references=len(cases),evaluated=sum(map(len,values)),category_counts={c:len(x) for c,x in hits.items()},
                metrics={m:v.tolist() for m,v in zip(("base",*MODES),metrics,strict=True)},
                fraction_in_prefix=sum(c["rank"]<=len(c["names"]) for c in cases)/len(cases),
                whole_vs_base=effect(1,0),transport_vs_base=effect(2,0),transport_vs_whole=effect(2,1))


def run(args,device):
    base=args.runs/args.dataset/"sr_lka_edit_correspondence/all/selector/shared"
    weights=base/"weights.pt"
    fold=args.runs/"_checks/platonic_dual_readout"/args.dataset/"native_fold.pt"
    if digest_file(weights)!=read_json(base/"complete.json")["weights"]:
        raise ValueError("Selector weights changed after training")
    dest=args.runs/args.dataset/"sr_lka_transported_views"/f"held-{args.samples}-top{args.depth}"
    bench,cases=plan(args,device,weights,fold)
    config=dict(scope=scope_signature(bench),selector=digest_file(weights),fold=digest_file(fold),
                reranker=model_signature(args.teacher_path),source=digest_file(Path(__file__)),depth=args.depth,
                side=SIDE,window=WINDOW,seed=42,keys=[c["key"] for c in cases])
    with stage_directory(dest,config,args.clean,0):
        write_json(dest/"plan.json",cases)
        instruction=INSTRUCTION+" Both images show an overview on the left and a second view on the right."
        teacher=None
        for n,c in enumerate(tqdm(cases,desc="Verify naturally retrieved candidates")):
            path=dest/"rows"/f"{n:05d}.json"
            if path.is_file():
                continue
            if teacher is None:
                teacher=official_model(args.teacher_path)
            ref=original(bench.image_paths[c["ref"]])
            refs=(canvas(ref,None),canvas(ref,c["source_box"]))
            images=[original(bench.image_paths[name]) for name in c["names"]]
            row=dict(key=c["key"])
            start=time.monotonic()
            for m,ref_view in zip(MODES,refs,strict=True):
                docs=[canvas(img,None if m=="whole" else b) for img,b in zip(images,c["boxes"],strict=True)]
                pairs=[teacher.format_mm_instruction(c["caption"],ref_view,None,None,img,None,instruction=instruction) for img in docs]
                row[m]=torch.cat([score_pairs(teacher,pairs[i:i+args.batch]) for i in range(0,len(pairs),args.batch)]).tolist()
            row["seconds"]=time.monotonic()-start
            write_json(path,row)
        rows=[read_json(dest/"rows"/f"{n:05d}.json") for n in range(len(cases))]
        if [r["key"] for r in rows]!=[c["key"] for c in cases]:
            raise ValueError("Saved verification rows differ from held sample")
        report=summarize_cases(cases,rows,args.dataset)
        report["forward_seconds"]=sum(r["seconds"] for r in rows)
        write_json(dest/"complete.json",report)
        print(args.dataset,report,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",required=True,choices=("fashioniq","cirr"))
    p.add_argument("--samples",type=int,default=64)
    p.add_argument("--depth",type=int,default=64)
    p.add_argument("--batch",type=int,default=16)
    p.add_argument("--runs",type=Path,default=Path("../CIR_data/runs"))
    p.add_argument("--data-root",type=Path,default=Path("../CIR_data/datasets"))
    p.add_argument("--model-path",type=Path,default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    p.add_argument("--teacher-path",type=Path,default=Path("../Qwen/Qwen3-VL-Reranker-2B"))
    p.add_argument("--clean",action="store_true")
    p.set_defaults(split="train")
    args=p.parse_args()
    if args.samples<0 or min(args.depth,args.batch)<1:
        p.error("Invalid natural shortlist parameters")
    with distributed() as (_,world,device),torch.inference_mode():
        if world!=1:
            p.error("Run one GPU per dataset")
        run(args,device)
