"""Training-only, reference-disjoint reranking of the parent's natural top eight with ordered image pairs."""

import argparse
from collections import defaultdict
from pathlib import Path
import runpy

import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm

from data import load_split
from gallery_cache import shard_file, shards
from metrics import scope_signature
from runtime import atomic_file, digest_file, distributed, model_signature, read_json, save_tensor, stage_directory, synchronize, write_json
from sr_lka.features import load_tensor
from sr_lka.gallery_objective import GalleryObjective
from sr_lka.platonic import paired_image_readout as paired
from sr_lka.platonic.dual_readout import TEMPERATURE, task_vectors
from sr_lka.platonic.kernel_target import group_folds
from sr_lka.platonic.prompt_agreement import fit_weight, legal_rows
from sr_lka.platonic.task_edit_head import holdout, load_inputs
from sr_lka.platonic.transfer import native_stage


TOP = 8
OBSERVE = 2
CHUNK = 4


def natural_plan(args,dest,dual,head,device):
    data,task,tokens = load_inputs(args,"train",device)
    keep,held = holdout(data.refs)
    native,archive = (load_tensor(dual/name) for name in ("native_fold.pt","heldout_ranks.pt"))
    if (not torch.equal(native["fit"],keep.cpu()) or not torch.equal(native["held"],held.cpu())
            or not torch.equal(archive["rows"],held.cpu()) or not torch.equal(archive["refs"],data.refs[held].cpu())
            or not torch.equal(load_tensor(head/"gallery.pt")["held_rows"],held.cpu())
            or torch.isin(data.refs[held],data.refs[keep]).any()):
        raise ValueError("The two parent scorers must exclude the same training references and all sibling edits")
    queries = [data.bench.queries[i] for i in held.tolist()]
    groups = defaultdict(list)
    for i,q in enumerate(queries):
        groups[q.reference].append(i)
    names = sorted(groups)
    if len(names)<args.references:
        raise ValueError("Insufficient held references")
    # Identical reference and edit draw to the earlier forced-choice probe, before reading any candidate scores.
    rng = torch.Generator().manual_seed(42)
    drawn = [groups[names[i]] for i in torch.randperm(len(names),generator=rng)[:args.references].tolist()]
    selected = sorted(g[int(torch.randint(len(g),(),generator=rng))] for g in drawn)
    selected_set = set(selected)
    image = data.gallery[0]
    obj = GalleryObjective(data.bench,queries,data.names,image)
    qn,gn = (F.normalize(native[k].to(device),dim=1) for k in ("query","gallery"))
    qt,gt = (F.normalize(v,dim=1) for v in task_vectors(head,data,task,tokens,held,keep,"calibration_fit"))
    w = read_json(dual/"calibration.json")["task_weight"]
    original = archive["ranks"][list(archive["weights"]).index(w)]
    records,text = [],[]
    for a,b in tqdm(shards(len(held),32),desc="Take the first eight legal candidates in the parent ranking"):
        which = [i for i in range(a,b) if i in selected_set]
        if not which:
            continue
        ids = torch.arange(a,b,device=device)
        s = (1-w)*(qn[ids]@gn.T)+w*(qt[ids]@gt.T)
        allowed = legal_rows(obj,ids)
        # Stable order agrees with the original training-rank tie rule (ascending gallery index).
        ranked = torch.argsort(s.masked_fill(~allowed,-torch.inf),dim=1,descending=True,stable=True)
        for i in which:
            j = i-a
            q = queries[i]
            if allowed[j].sum()<64:
                raise ValueError("The preregistered training candidate pool needs at least 64 legal images")
            observation = sorted((torch.randperm(64-TOP,generator=rng)[:OBSERVE]+TOP).tolist())
            positions = list(range(TOP))+observation
            chosen = ranked[j,positions]
            if not allowed[j,chosen].all():
                raise ValueError("Ineligible shortlisted image")
            # Read the target only after taking the parent-ranking positions; it never changes the selection.
            target = obj.target[i]
            if not allowed[j,target]:
                raise ValueError("Annotated target is ineligible under the existing training mask")
            parent_rank = int(torch.where(ranked[j]==target)[0].item())+1
            if parent_rank!=int(original[i]):
                raise ValueError(f"Parent training rank parity failed for {q.key}")
            row = int(held[i])
            edit = F.normalize(data.keys[1][row],dim=0)
            records.append(dict(row=row,key=q.key,reference=q.reference,edit=q.caption,target=q.target,
                         parent_full_rank=parent_rank,legal_candidates=int(allowed[j].sum()),
                         candidates=[data.names[c] for c in chosen.tolist()],positions=[v+1 for v in positions],
                         parent=s[j,chosen].tolist(),candidate_only=(image[chosen]@edit).tolist()))
            text.append(edit.cpu())
    if len(records)!=args.references or len({r["reference"] for r in records})!=args.references:
        raise ValueError("Incomplete reference sample")
    save_tensor(dest/"plan.pt",dict(dataset=args.dataset,records=records,text=torch.stack(text),
                folds=group_folds(data.refs[held[selected]]).cpu(),parent_task_weight=w))


def observe(args,dest,p,bench,rank,world):
    records,edits = p["records"],p["text"]
    model = None
    for a,b in tqdm(list(shards(len(records),CHUNK,rank,world)),disable=rank!=0,desc="Score ordered image pairs"):
        path = shard_file(dest/"scores",a,b,"json")
        if path.exists():
            continue
        if model is None:
            cls = runpy.run_path(str(args.model_path/"scripts/qwen3_vl_embedding.py"))["Qwen3VLEmbedder"]
            model = cls(str(args.model_path),dtype=torch.bfloat16,attn_implementation="sdpa",local_files_only=True)
            model.model.eval().requires_grad_(False)
        jobs,ids = [],[]
        for i in range(a,b):
            r = records[i]
            q = bench.queries[r["row"]]
            if (q.key,q.reference,q.caption,q.target)!=(r["key"],r["reference"],r["edit"],r["target"]) or len(set(r["candidates"]))!=TOP+OBSERVE:
                raise ValueError("Cached shortlist disagrees with the original training task")
            for name in r["candidates"]:
                ref,c = bench.image_paths[q.reference],bench.image_paths[name]
                jobs.extend(((ref,c),(c,ref)))
                ids.extend((i,i))
        response = []
        for u,v in shards(len(jobs),args.batch_size):
            vectors,_ = paired.encode_pairs(model,jobs[u:v])
            response.extend((vectors*edits[ids[u:v]]).sum(1).tolist())
        values = np.asarray(response).reshape(b-a,TOP+OBSERVE,2)
        write_json(path,dict(keys=[r["key"] for r in records[a:b]],
                   candidates=[r["candidates"] for r in records[a:b]],forward=values[:,:,0].tolist(),reverse=values[:,:,1].tolist()))


def crossfit(parent,aux,full_parent_rank,folds):
    # Only training-fold positives already in the natural shortlist provide an eight-way label.
    combined = torch.empty_like(parent)
    fits = []
    for k in range(3):
        held = folds==k
        fit = (~held) & (full_parent_rank<=TOP)
        if not fit.any() or not held.any():
            raise ValueError(f"Fold {k} cannot calibrate: no reachable training target or no held reference")
        y = full_parent_rank[fit,None]-1
        left,right = [((v[fit]-v[fit].gather(1,y))/TEMPERATURE) for v in (parent,aux)]
        rms = right.square().mean().sqrt()
        if rms<=1e-12:
            alpha,scale=0.,0.
        else:
            scale = float(left.square().mean().sqrt()/rms)
            alpha,_ = fit_weight((left,scale*right,torch.ones_like(left,dtype=torch.bool)),
                                 torch.ones(len(left),dtype=torch.bool))
        combined[held]=(1-alpha)*parent[held]+alpha*scale*aux[held]
        fits.append(dict(fold=k,fit_references=int((~held).sum()),fit_reachable=int(fit.sum()),evaluated=int(held.sum()),
                         auxiliary_fraction=alpha,fit_rms_scale=scale))
    return combined,fits


def reranked(scores, original):
    # Rerank only the supplied eight. Resolve tied reranker scores in parent order.
    result = original.clone()
    inside = original<=TOP
    order = torch.argsort(scores[inside],descending=True,stable=True)
    matches = order.eq(original[inside,None]-1)
    if not matches.sum(1).eq(1).all():
        raise ValueError("In-range target vanished during reordering")
    result[inside]=matches.long().argmax(1)+1
    if not torch.equal(original<=TOP,result<=TOP) or not torch.equal(original[~inside],result[~inside]):
        raise ValueError("Reranking altered shortlist membership or a rank outside the shortlist")
    return result


def summarize_probe(dest,p):
    rec,folds=p["records"],p["folds"]
    chunks=[read_json(shard_file(dest/"scores",a,b,"json")) for a,b in shards(len(rec),CHUNK)]
    if ([k for s in chunks for k in s["keys"]]!=[r["key"] for r in rec] or
            [n for s in chunks for n in s["candidates"]]!=[r["candidates"] for r in rec]):
        raise ValueError("Paired-image scores and shortlist manifest disagree")
    raw = {k:torch.tensor([v for s in chunks for v in s[k]],dtype=torch.float64) for k in ("forward","reverse")}
    raw.update({k:torch.tensor([r[k] for r in rec],dtype=torch.float64) for k in ("parent","candidate_only")})
    raw["direction"] = .5*(raw["forward"]-raw["reverse"])
    if any(v.shape!=(len(rec),TOP+OBSERVE) or not v.isfinite().all() for v in raw.values()):
        raise ValueError("Expected ten finite candidate scores per method and held reference")
    original = torch.tensor([r["parent_full_rank"] for r in rec])
    shortlisted = {k:v[:,:TOP] for k,v in raw.items()}
    if not torch.equal(reranked(shortlisted["parent"],original),original):
        raise ValueError("Parent score rows are not in original descending order")
    ranks = dict(parent=original)
    fits = {}
    for key in ("direction","candidate_only"):
        new,fits[key] = crossfit(shortlisted["parent"],shortlisted[key],original,folds)
        ranks[key]=reranked(new,original)
    rng=np.random.default_rng(42)
    draws=rng.integers(len(rec),size=(4000,len(rec)))
    def ci(values):
        x=values.double().numpy()*100
        return dict(percent=float(x.mean()),ci95=np.quantile(x[draws].mean(1),[.025,.975]).tolist())
    def changes(new,old,k):
        before,after=old<=k,new<=k
        return dict(delta_pp=ci(after.int()-before.int()),gained=int((~before & after).sum()),
                    lost=int((before & ~after).sum()),correct_retained=int((before & after).sum()),
                    original_correct=int(before.sum()))
    report=dict(dataset=p["dataset"],split="train",references=len(rec),parent_task_weight=p["parent_task_weight"],
                end_to_end={name:{f"R@{k}":ci(r<=k) for k in (1,5,8)} for name,r in ranks.items()},
                versus_parent={name:{f"R@{k}":changes(r,original,k) for k in (1,5,8)} for name,r in ranks.items() if name!="parent"},
                directional_versus_candidate_only={f"R@{k}":changes(ranks["direction"],ranks["candidate_only"],k) for k in (1,5)},
                reached=int((original<=TOP).sum()),outside=int((original>TOP).sum()),full_parent_rank_parity=True,
                all_outside_ranks_preserved=True,folds=fits,
                scope="Training diagnostic; reference-weighted recall over every sampled query, including unreachable targets.",
                uncertainty="4000 paired reference bootstrap draws, conditional on fitted fold weights.",
                calibration="Both original heads exclude these references. Published parent scales used this training holdout. "
                            "New scalar fits use only reachable targets in the other two folds.",
                selection_bias="Forced insertion guaranteed target availability even when parent rank exceeded eight. "
                               "Here ranks nine and below remain unchanged, including any sampled for observation.")
    # Two randomly chosen ranks 9–64 are recorded solely to inspect the score distributions, never used in fitting.
    report["observation"] = dict(ranks=[9,64],per_reference=OBSERVE,
        targets_at_sampled_positions=sum(r["parent_full_rank"] in r["positions"][TOP:] for r in rec),
        directional_mean_top8=float(raw["direction"][:,:TOP].mean()),directional_mean_observed=float(raw["direction"][:,TOP:].mean()))
    evidence=[]
    for i,r in enumerate(rec):
        evidence.append(dict(r,fold=int(folds[i]),forward=raw["forward"][i].tolist(),reverse=raw["reverse"][i].tolist(),
                             directional=raw["direction"][i].tolist(),oof_full_ranks={k:int(v[i]) for k,v in ranks.items()}))
    write_json(dest/"references.json",evidence)
    # Relate the two probes on identical references when the earlier completed observations exist.
    prior=dest.parents[2]/"platonic_paired_image_readout"/p["dataset"]/f"train-{len(rec)}"/"references.json"
    if prior.is_file():
        earlier=read_json(prior)
        if [(r["key"],r["full_parent_rank"]) for r in earlier]!=[(r["key"],r["parent_full_rank"]) for r in rec]:
            raise ValueError("Cannot pair the forced and natural runs on different reference draws or parent ranks")
        y=torch.tensor([r["label"] for r in earlier])
        forced={k:paired.accuracy(torch.tensor([r[k] for r in earlier],dtype=torch.float64),y)
                for k in ("parent","oof_parent_plus_direction")}
        gain=forced["oof_parent_plus_direction"]-forced["parent"]
        report["prior_forced_three_way"]=dict(
            forced_gain_pp=ci(gain),forced_gain_from_outside_natural_top8_pp=ci(gain*(original>TOP)),
            forced_gain_from_inside_natural_top8_pp=ci(gain*(original<=TOP)),paired_prior_sha256=digest_file(prior))
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    fig,ax=plt.subplots(figsize=(5,3),layout="constrained")
    for j,key in enumerate(ranks):
        stats=[report["end_to_end"][key][f"R@{k}"] for k in (1,5,8)]
        means=np.array([v["percent"] for v in stats])
        bounds=np.array([v["ci95"] for v in stats]).T
        ax.errorbar(np.arange(3)+.10*j,means,yerr=np.abs(bounds-means),fmt="o",capsize=3,label=key)
    ax.set(xticks=np.arange(3)+.1,xticklabels=["R@1","R@5","R@8"],ylabel="All sampled references (%)")
    ax.legend()
    with atomic_file(dest/"recall.png","wb") as stream:
        fig.savefig(stream,format="png",dpi=150)
    plt.close(fig)
    write_json(dest/"summary.json",report)
    print(p["dataset"],"observed parent coverage",report["reached"],"/",len(rec),
          "R@1",report["versus_parent"]["direction"]["R@1"],"R@5",report["versus_parent"]["direction"]["R@5"],flush=True)


@torch.inference_mode()
def run(args,rank,world,device):
    root=args.runs/"_checks"
    dual,head=(root/k/args.dataset for k in ("platonic_dual_readout","platonic_task_edit_head"))
    dest=root/"platonic_paired_shortlist"/args.dataset/f"train-{args.references}"
    bench=load_split(args.data_root,args.dataset,"train")
    cfg={}
    if rank==0:
        signature=model_signature(args.model_path)
        if signature!=read_json(native_stage(args)/"config.json")["base_model"] or read_json(head/"config.json")["train_limit"]!=0:
            raise ValueError("The complete parent readout and pair encoder must use the same frozen checkpoint")
        cfg=dict(dataset=args.dataset,split="train",scope=scope_signature(bench),source=digest_file(Path(__file__)),
                 encoder_source=digest_file(Path(paired.__file__)),prompt=paired.PAIR_PROMPT,seed=42,
                 model=signature,wrapper=digest_file(args.model_path/"scripts/qwen3_vl_embedding.py"),
                 parent={n:digest_file(dual/n) for n in ("native_fold.pt","calibration.json","heldout_ranks.pt")},
                 head={n:digest_file(head/n) for n in ("gallery.pt","calibration.json","calibration_fit/head.pt")},
                 top=TOP,observe=OBSERVE,batch=args.batch_size,references=args.references,temperature=TEMPERATURE)
    with stage_directory(dest,cfg,args.clean,rank):
        if (dest/"summary.json").is_file():
            if rank==0:
                print(read_json(dest/"summary.json"),flush=True)
            return
        if rank==0 and not (dest/"plan.pt").is_file():
            natural_plan(args,dest,dual,head,device)
        synchronize()
        p=load_tensor(dest/"plan.pt")
        observe(args,dest,p,bench,rank,world)
        synchronize()
        if rank==0:
            summarize_probe(dest,p)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset",choices=("fashioniq","cirr"),required=True)
    cli.add_argument("--runs",type=Path,default=Path("../CIR_data/runs"))
    cli.add_argument("--data-root",type=Path,default=Path("../CIR_data/datasets"))
    cli.add_argument("--model-path",type=Path,default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    cli.add_argument("--references",type=int,default=192)
    cli.add_argument("--batch-size",type=int,default=4)
    cli.add_argument("--clean",action="store_true")
    args=cli.parse_args()
    if args.references<3 or args.batch_size<1:
        cli.error("Specify at least three references and a positive image-pair batch size")
    with distributed() as runtime:
        run(args,*runtime)
