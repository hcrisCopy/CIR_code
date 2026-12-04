"""Calibrate and apply a reference-image prior to the existing short SR-LKA retriever."""

import argparse
from pathlib import Path

import torch

from data import load_split
from evaluate import write_results
from gallery_cache import shard_file, shards
from metrics import PROTOCOL, rank_query, scope_signature, summarize
from report import CIRR_COUNTS
from runtime import digest_file, distributed, read_json, stage_directory, synchronize, write_json
from sr_lka.gallery_objective import GalleryObjective
from sr_lka.platonic import short_inference
from sr_lka.platonic.assignment_inference import verified_test_exports
from sr_lka.platonic.commuting_edits import performance, short_parent
from sr_lka.platonic.eval_patch_constraints import features, score_groups
from sr_lka.platonic.prompt_agreement import legal_rows
from sr_lka.platonic.task_edit_head import holdout, load_inputs
from sr_lka.train_readout import DualInputs


RUN = "sr_lka_reference_readout"
STEPS = (0., .125, .25, .5, 1.)


def calibrate(args, rank, world, device, run):
    # The original training stages create these fold-specific queries, image vectors and heads.
    args.dual_inputs = DualInputs(args,rank,world)
    data,task,tokens = load_inputs(args,"train",device)
    fit,held = holdout(data.refs)
    rows,base = short_parent(args,data,task,tokens,fit,held,device)
    obj = GalleryObjective(data.bench,data.bench.queries,data.names,data.gallery[0])
    allowed = legal_rows(obj,rows)
    image = data.gallery[0]
    values = []
    names = {n:i for i,n in enumerate(data.names)}
    for i,row in enumerate(rows.tolist()):
        cols = torch.where(allowed[i])[0]
        s = base[i,cols]
        ref = image[data.refs[row]] @ image[cols].T
        shift = ref*(s.std()/ref.std().clamp_min(1e-6))
        logits = torch.stack([s-step*shift for step in STEPS])
        target = (cols==obj.target[row]).nonzero().flatten().expand(len(STEPS))
        group = torch.tensor([names[n] for n in data.bench.queries[row].group if n in names],device=device)
        members = torch.isin(cols,group).expand_as(logits)
        values.append(performance(args.dataset,logits,target,members))
    values = torch.stack(values)
    cat = obj.category[rows]
    means = torch.stack([values[cat==c].mean(0) for c in cat.unique()]).mean(0)
    weights = args.runs/args.dataset/short_inference.RUN/"train/sr_lka/manifest.json"
    dest = run/"train/sr_lka"
    cfg = dict(dataset=args.dataset,scope=scope_signature(data.bench),parent=digest_file(weights),
               source=digest_file(Path(__file__)),protocol=PROTOCOL)
    with stage_directory(dest,cfg,args.clean,rank):
        if rank==0:
            cal = dict(**cfg,step=STEPS[int(means.argmax())],grid=list(STEPS),references=len(rows),
                       primary=(100*means).tolist())
            write_json(dest/"calibration.json",cal)
            print("参考图先验校准",cal,flush=True)


def evaluate(args,rank,world,device,run):
    lock = run/"train/sr_lka/calibration.json"
    cal = read_json(lock)
    parent_dir = args.runs/args.dataset/short_inference.RUN
    if (cal["dataset"]!=args.dataset or cal["protocol"]!=PROTOCOL or cal["step"] not in STEPS
            or cal["parent"]!=digest_file(parent_dir/"train/sr_lka/manifest.json")):
        raise ValueError("Reference-prior calibration belongs to different parent weights or dataset")
    bench = load_split(args.data_root,args.dataset,args.split)
    if args.split=="test1" and (len(bench.queries)!=CIRR_COUNTS["test1"] or any(q.target is not None for q in bench.queries)):
        raise ValueError("Expected the original complete blind split")
    f = features(args,bench,device,rank,world)
    dest = run/"eval/reference_readout"/args.split/"all"
    cfg = dict(scope=scope_signature(bench),calibration=digest_file(lock),parent=f.stamp,protocol=PROTOCOL,
               source=digest_file(Path(__file__)))
    step = cal["step"]
    with stage_directory(dest,cfg,args.clean,rank):
        for a,b,qs,groups in score_groups(f,bench,rank,world):
            path = shard_file(dest/"rankings",a,b,"json")
            if path.exists():
                continue
            block = [None]*len(qs)
            for category,ix,cols,index,s in groups:
                if step:
                    score = torch.from_numpy(s).to(device)
                    ref = f.images[f.refs[[a+i for i in ix]]] @ f.images[cols].T
                    shift = ref*(score.std(1,keepdim=True)/ref.std(1,keepdim=True).clamp_min(1e-6))
                    s = (score-step*shift).cpu().numpy()
                for j,i in enumerate(ix):
                    block[i] = rank_query(qs[i],bench.galleries[category],s[j],index)
            write_json(path,block)
        synchronize()
        if rank==0:
            rows = [r for a,b in shards(len(bench.queries),f.batch) for r in read_json(shard_file(dest/"rankings",a,b,"json"))]
            if [r["key"] for r in rows]!=[q.key for q in bench.queries]:
                raise ValueError("Ranking shards do not cover the original ordered queries")
            report = dict(queries=len(rows),scope=cfg["scope"],step=step)
            write_results(bench,"sr_lka",rows,dest,dict(f.ctx,method_label="SR-LKA reference prior"),None)
            if args.split=="val":
                report["metrics"] = summarize(args.dataset,rows)["metrics"]
            else:
                report["submission_sha256"] = verified_test_exports(bench,dest,f.batch,report,rows)
            write_json(dest/"complete.json",report)
            print(dest,report,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",required=True,choices=("fashioniq","cirr"))
    p.add_argument("--split",default="val",choices=("val","test1"))
    p.add_argument("--calibrate",action="store_true")
    p.add_argument("--runs",type=Path,default=Path("../CIR_data/runs"))
    p.add_argument("--data-root",type=Path,default=Path("../CIR_data/datasets"))
    p.add_argument("--model-path",type=Path,default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    p.add_argument("--dino-model",type=Path,default=Path("../DINO/dinov3-vitl16-pretrain-lvd1689m"))
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--clean",action="store_true")
    p.set_defaults(clean_queries=False,limit=0,references=2048,cache_batch_size=4)
    args=p.parse_args()
    if args.split=="test1" and args.dataset!="cirr":
        p.error("Only CIRR has the blind test1 protocol")
    args.output_root=args.runs
    with distributed() as (rank,world,device),torch.inference_mode():
        if args.calibrate and world!=1:
            p.error("Run the small final calibration on one GPU")
        (calibrate if args.calibrate else evaluate)(args,rank,world,device,args.runs/args.dataset/RUN)
