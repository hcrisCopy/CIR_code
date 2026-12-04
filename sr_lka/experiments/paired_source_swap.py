"""Interchange the sources of two real, textually similar edits and test natural competitors."""
import argparse
from dataclasses import replace
from pathlib import Path
import runpy

import torch
from torch.nn import functional as F
from tqdm import tqdm

from metrics import scope_signature
from runtime import digest_file, distributed, model_signature, read_json, stage_directory, write_json
from sr_lka.experiments.edit_intervention import interval
from sr_lka.features import load_tensor
from sr_lka.gallery_objective import GalleryObjective
from sr_lka.platonic.kernel_target import load_frozen
from sr_lka.platonic.prompt_agreement import legal_rows
from sr_lka.platonic.reference_preservation import neighbors
from sr_lka.platonic.target_intent import encode
from sr_lka.platonic.task_edit_head import holdout


def disjoint(data,obj,held,count):
    peers,similarity = neighbors(data.keys[1],obj,held)
    seen,pairs = set(),[]
    rng = torch.Generator().manual_seed(42)
    for u in torch.randperm(len(held),generator=rng).tolist():
        a,b = int(held[u]),int(peers[u])
        refs = {int(data.refs[a]),int(data.refs[b])}
        if not seen.intersection(refs):
            pairs.append((a,b,float(similarity[u])))
            seen.update(refs)
            if count and len(pairs)==count:
                break
    if len(pairs)<count:
        raise ValueError("Not enough held, disjoint near-text reference pairs")
    return pairs


def summarize(records):
    boot = torch.randint(len(records),(3000,len(records)),generator=torch.Generator().manual_seed(42))
    result = dict(pairs=len(records))
    for field in ("same_category_text_cosine","source_contribution","edit_contribution","native_pair_margin",
                  "source_only_pair_margin","text_only_pair_margin","native_vs_natural","source_only_vs_natural"):
        x = torch.tensor([r[field] for r in records]).reshape(len(records),-1)
        result[field] = interval(x.mean(1),boot)
        if field.endswith("margin") or field.endswith("natural"):
            result[field+"_win_pct"] = interval((x>0).float().mean(1)*100,boot)
    return result


def run(args,device):
    data = load_frozen(args,"train",device)
    gallery = data.gallery[0]
    obj = GalleryObjective(data.bench,data.bench.queries,data.names,gallery)
    fit,held = holdout(data.refs)
    root = args.runs/args.dataset/"sr_lka_paired_source_swap"/f"held-{args.samples or 'all'}"
    fold_path = args.runs/"_checks/platonic_dual_readout"/args.dataset/"native_fold.pt"
    fold = load_tensor(fold_path)
    if not (torch.equal(held.cpu(),fold["held"]) and torch.equal(fit.cpu(),fold["fit"])):
        raise ValueError("The natural competitor generator has seen a held reference")
    fold_gallery = F.normalize(fold["gallery"].to(device),dim=1)
    fold_query = F.normalize(fold["query"].to(device),dim=1)
    if not torch.allclose(F.normalize(fold_gallery[:,:2048],dim=1),gallery,atol=2e-5):
        raise ValueError("Natural competitor gallery order differs from native image embeddings")
    source_rows = torch.full_like(data.refs,-1)
    source_rows[held] = torch.arange(len(held),device=device)
    pairs = disjoint(data,obj,held,args.samples)
    script = args.model_path/"scripts/qwen3_vl_embedding.py"
    cfg = dict(scope=scope_signature(data.bench),native_fold=digest_file(fold_path),seed=42,
               rows=[[a,b] for a,b,_ in pairs],model=model_signature(args.model_path),wrapper=digest_file(script),
               source=digest_file(Path(__file__)))
    with stage_directory(root,cfg,args.clean,0):
        wrapper = None
        records = []
        for n,(a,b,sim) in enumerate(tqdm(pairs,desc="Cross reference images and edit texts")):
            path = root/"rows"/f"{n:05d}.json"
            left,right = [data.bench.queries[i] for i in (a,b)]
            keys = [left.key,right.key]
            if not path.is_file():
                if wrapper is None:
                    cls = runpy.run_path(str(script))["Qwen3VLEmbedder"]
                    wrapper = cls(str(args.model_path),dtype=torch.bfloat16,attn_implementation="sdpa",local_files_only=True)
                ix = torch.tensor([a,b],device=device)
                target = obj.target[ix]
                allowed = legal_rows(obj,ix)
                allowed.scatter_(1,target[:,None],False)
                scores = fold_query[source_rows[ix]] @ fold_gallery.T
                rivals = scores.masked_fill(~allowed,-torch.inf).argmax(1)
                if not allowed[torch.arange(2,device=device),rivals].all():
                    raise ValueError("No eligible competitor in held reference fold")
                # The crossed prompts are interventions only; they have no annotated target.
                rows = [left,replace(left,caption=right.caption),replace(right,caption=left.caption),right]
                queries = encode(wrapper,data.bench,rows).to(device)
                diff = gallery[target[0]]-gallery[target[1]]
                s11,s12,s21,s22 = queries@diff
                source = .5*(s11-s21+s12-s22)
                edit = .5*(s11-s12+s21-s22)
                if not torch.allclose(source+edit,s11-s22,atol=1e-6):
                    raise ValueError("Two-variable contribution identity failed")
                source_vec = gallery[data.refs[ix]]
                text = data.keys[1][ix]
                contrast = gallery[target]-gallery[rivals]
                write_json(path,dict(keys=keys,sources=[r.reference for r in (left,right)],
                    captions=[r.caption for r in (left,right)],targets=[r.target for r in (left,right)],
                    rivals=[data.names[i] for i in rivals.tolist()],same_category_text_cosine=sim,
                    source_contribution=float(source),edit_contribution=float(edit),native_pair_margin=float(s11-s22),
                    source_only_pair_margin=float((source_vec[0]-source_vec[1])@diff),
                    text_only_pair_margin=float((text[0]-text[1])@diff),
                    native_vs_natural=(queries[[0,3]]*contrast).sum(1).tolist(),
                    source_only_vs_natural=(source_vec*contrast).sum(1).tolist()))
            item = read_json(path)
            if item["keys"]!=keys:
                raise ValueError("Resumed record and held pair differ")
            records.append(item)
        result = summarize(records)
        write_json(root/"complete.json",result)
        print(args.dataset,result,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=("fashioniq","cirr"),required=True)
    p.add_argument("--samples",type=int,default=192)
    p.add_argument("--runs",type=Path,default=Path("../CIR_data/runs"))
    p.add_argument("--data-root",type=Path,default=Path("../CIR_data/datasets"))
    p.add_argument("--model-path",type=Path,default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    p.add_argument("--clean",action="store_true")
    args=p.parse_args()
    if args.samples<0:
        p.error("Invalid sample count")
    with distributed() as (_,world,device),torch.inference_mode():
        if world!=1:
            p.error("Use one GPU per dataset")
        run(args,device)
