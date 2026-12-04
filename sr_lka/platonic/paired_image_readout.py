"""Training-only test of whether a frozen Qwen image-pair embedding matches the direction of a user's edit."""

import argparse
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path
import runpy

import numpy as np
from PIL import Image
from qwen_vl_utils.vision_process import smart_resize
import torch
from torch.nn import functional as F
from tqdm import tqdm

from data import load_split
from gallery_cache import shard_file, shards
from metrics import scope_signature
from runtime import atomic_file, digest_file, distributed, model_signature, read_json, save_tensor, stage_directory, synchronize, write_json
from sr_lka.features import load_tensor
from sr_lka.gallery_objective import GalleryObjective
from sr_lka.platonic.dual_readout import TEMPERATURE, task_vectors
from sr_lka.platonic.kernel_target import group_folds
from sr_lka.platonic.prompt_agreement import fit_weight, legal_rows
from sr_lka.platonic.task_edit_head import holdout, load_inputs
from sr_lka.platonic.transfer import native_stage


PAIR_PROMPT = ("Represent the visual change from the first image to the second image for retrieval of "
               "a matching text description of that change. Respect the order of the two images.")


def plan(args, dest, dual, head, device):
    data, task, tokens = load_inputs(args,"train",device)
    kept, held = holdout(data.refs)
    raw = load_tensor(dual/"native_fold.pt")
    scored = load_tensor(dual/"heldout_ranks.pt")
    if (not torch.equal(raw["fit"],kept.cpu()) or not torch.equal(raw["held"],held.cpu())
            or not torch.equal(scored["rows"],held.cpu()) or not torch.equal(scored["refs"],data.refs[held].cpu())
            or not torch.equal(load_tensor(head/"gallery.pt")["held_rows"],held.cpu())
            or torch.isin(data.refs[kept],data.refs[held]).any()):
        raise ValueError("The two parent heads must exclude every calibration reference and every sibling edit")
    groups = defaultdict(list)
    held_rows = [data.bench.queries[r] for r in held.tolist()]
    for i,q in enumerate(held_rows):
        groups[q.reference].append(i)
    names = sorted(groups)
    if len(names) < args.references:
        raise ValueError("Not enough independent held training references")
    rng = torch.Generator().manual_seed(42)
    drawn = [groups[names[i]] for i in torch.randperm(len(names),generator=rng)[:args.references].tolist()]
    selected = sorted(g[int(torch.randint(len(g),(),generator=rng))] for g in drawn)
    selected_set = set(selected)
    image = data.gallery[0]
    obj = GalleryObjective(data.bench,held_rows,data.names,image)
    qn,gn = [F.normalize(raw[k].to(device),dim=1) for k in ("query","gallery")]
    qt,gt = [F.normalize(v,dim=1) for v in task_vectors(head,data,task,tokens,held,kept,"calibration_fit")]
    w = read_json(dual/"calibration.json")["task_weight"]
    archived = scored["ranks"][list(scored["weights"]).index(w)]
    columns = torch.arange(len(data.names),device=device)
    records, edit = [], []
    # Keep the parent's original gallery, batch boundaries, cosine arithmetic and tie rule.
    for a,b in tqdm(shards(len(held),32),desc="Reproduce held parent ranks and mine two candidates"):
        which = [i for i in range(a,b) if i in selected_set]
        if not which:
            continue
        ids = torch.arange(a,b,device=device)
        s = (1-w)*(qn[ids]@gn.T) + w*(qt[ids]@gt.T)
        legal = legal_rows(obj,ids)
        target = obj.target[ids,None]
        if not legal.gather(1,target).all():
            raise ValueError("A labeled target is outside the legal training pool")
        legal.scatter_(1,target,False)
        neg = s.masked_fill(~legal,-torch.inf)
        pos = s.gather(1,target)
        ranks = 1 + (neg>pos).sum(1) + ((neg==pos) & (columns[None,:]<target)).sum(1)
        if not torch.equal(ranks.cpu(),archived[a:b].long()):
            raise ValueError(f"Recomputed full-gallery parent target ranks differ in training rows {a}:{b}")
        for i in which:
            j = i-a
            orig = int(held[i])
            q = held_rows[i]
            # Stable index ordering also makes the choice reproducible when two legal negatives tie.
            idx = torch.argsort(neg[j],descending=True,stable=True)[:2]
            if not torch.isfinite(neg[j,idx]).all():
                raise ValueError("Insufficient legal training negatives")
            choices = torch.cat((target[j],idx))
            perm = torch.randperm(3,generator=rng).to(device)
            choices = choices[perm]
            label = int((perm==0).nonzero().item())
            pure_text = F.normalize(data.keys[1][orig],dim=0)
            records.append(dict(row=orig,key=q.key,reference=q.reference,edit=q.caption,
                         target=q.target,candidates=[data.names[c] for c in choices.tolist()],label=label,
                         parent=s[j,choices].tolist(),candidate_only=(image[choices] @ pure_text).tolist(),
                         legal_candidates=int(legal[j].sum())+1,full_parent_rank=int(ranks[j])))
            edit.append(pure_text.cpu())
    fold = group_folds(data.refs[held[selected]]).tolist()
    if len(records)!=args.references or len({r["reference"] for r in records})!=len(records):
        raise ValueError("A sampled reference is missing or repeated")
    save_tensor(dest/"plan.pt",dict(dataset=args.dataset,records=records,text=torch.stack(edit),folds=fold,parent_task_weight=w))


def image_chat(model, first, second):
    # Use the downloaded checkpoint's formatter for each image's pixel limits and URI;
    # the official multi-image chat places both image records in a single ordered user turn.
    # https://github.com/QwenLM/Qwen3-VL-Embedding/blob/main/src/models/qwen3_vl_embedding.py
    paths = [str(p.resolve()) for p in (first,second)]
    one,two = [model.format_model_input(image=p,instruction=PAIR_PROMPT) for p in paths]
    content = [*one[1]["content"],*two[1]["content"]]
    if (one[0]!=two[0] or one[0]["content"][0]["text"]!=PAIR_PROMPT or len(content)!=2
            or any(v["type"]!="image" or v["image"].removeprefix("file://")!=p for v,p in zip(content,paths,strict=True))):
        raise ValueError("Each input must contain only the two requested images in order and the fixed system instruction")
    return [one[0],{"role":"user","content":content}]


def encode_pairs(model,pairs):
    chats = [image_chat(model,*paths) for paths in pairs]
    inputs = model._preprocess_inputs(chats)
    cfg, tok = model.model.config,model.processor.tokenizer
    grid = inputs.get("image_grid_thw")
    if grid is None or grid.shape!=(2*len(pairs),3) or inputs.pixel_values.size(0)!=int(grid.prod(1).sum()):
        raise ValueError("Official Qwen input omitted an image or a portion of its patch array")
    rendered = model.processor.apply_chat_template(chats,add_generation_prompt=True,tokenize=False)
    token_counts = []
    for i,(paths,chat,prompt) in enumerate(zip(pairs,chats,rendered,strict=True)):
        ids = inputs.input_ids[i,inputs.attention_mask[i].bool()]
        starts = ids.eq(cfg.vision_start_token_id).nonzero().flatten().tolist()
        ends = ids.eq(cfg.vision_end_token_id).nonzero().flatten().tolist()
        if len(starts)!=2 or len(ends)!=2 or not (starts[0]<ends[0]<starts[1]<ends[1]):
            raise ValueError("Expected exactly two complete ordered image spans")
        compressed,counts,cursor = [],[],0
        for j,(a,b,path,element) in enumerate(zip(starts,ends,paths,chat[1]["content"],strict=True)):
            with Image.open(path) as im:
                h,w = smart_resize(im.height,im.width,factor=32,min_pixels=element["min_pixels"],max_pixels=element["max_pixels"])
            g = grid[2*i+j]
            expected = (h//32)*(w//32)
            if (g.tolist()!=[1,h//16,w//16] or b-a-1!=expected or not ids[a+1:b].eq(cfg.image_token_id).all()):
                raise ValueError(f"Independent image geometry and unpadded visual span disagree for {path.name}")
            compressed.extend(ids[cursor:a+1].tolist()+[cfg.image_token_id])
            cursor = b
            counts.append(expected)
        compressed.extend(ids[cursor:].tolist())
        if compressed!=tok.encode(prompt,add_special_tokens=True) or not prompt.endswith("<|im_start|>assistant\n"):
            raise ValueError("The complete system instruction and original terminal token must reach the embedding model")
        token_counts.append(counts)
    out = model.forward(inputs.to(model.model.device))
    pooled = model._pooling_last(out["last_hidden_state"],out["attention_mask"])
    vec = F.normalize(F.normalize(pooled,dim=1).float(),dim=1)
    if vec.shape!=(len(pairs),2048) or not vec.isfinite().all():
        raise ValueError("Invalid paired-image terminal embeddings")
    return vec.cpu(),token_counts


def extract(args,dest,p,bench,rank,world):
    records, edits = p["records"],p["text"]
    model = None
    for a,b in tqdm(list(shards(len(records),4,rank,world)),desc="Score both image orders with frozen Qwen",disable=rank!=0):
        path = shard_file(dest/"scores",a,b,"json")
        if path.exists():
            continue
        if model is None:
            cls = runpy.run_path(str(args.model_path/"scripts/qwen3_vl_embedding.py"))["Qwen3VLEmbedder"]
            model = cls(str(args.model_path),dtype=torch.bfloat16,attn_implementation="sdpa",local_files_only=True)
            model.model.eval().requires_grad_(False)
        pairs, rows = [], []
        for i in range(a,b):
            r = records[i]
            q = bench.queries[r["row"]]
            if (q.key,q.reference,q.caption,q.target)!=(r["key"],r["reference"],r["edit"],r["target"]) or r["candidates"][r["label"]]!=q.target:
                raise ValueError("Candidate plan no longer matches the active original training annotations")
            for c in r["candidates"]:
                ref, candidate = bench.image_paths[q.reference],bench.image_paths[c]
                pairs.extend([(ref,candidate),(candidate,ref)])
                rows.extend([i,i])
        values, counts = [], []
        for u,v in shards(len(pairs),args.batch_size):
            vec, sizes = encode_pairs(model,pairs[u:v])
            values.extend((vec*edits[rows[u:v]]).sum(1).tolist())
            counts.extend(sizes)
        values = torch.tensor(values).reshape(b-a,3,2)
        write_json(path,dict(keys=[r["key"] for r in records[a:b]],forward=values[:,:,0].tolist(),
                            reverse=values[:,:,1].tolist(),ordered_visual_token_counts=np.array(counts).reshape(b-a,3,2,2).tolist()))


def accuracy(scores,labels):
    positive = scores.gather(1,labels[:,None])
    tied = scores.eq(positive)
    return (~(scores>positive).any(1)).double()/tied.sum(1)


def summarize_probe(dest,p):
    rec, folds = p["records"],torch.tensor(p["folds"])
    pieces = [read_json(shard_file(dest/"scores",a,b,"json")) for a,b in shards(len(rec),4)]
    if [k for chunk in pieces for k in chunk["keys"]]!=[r["key"] for r in rec]:
        raise ValueError("Missing or reordered paired-image scores")
    val = {k:torch.tensor([r[k] for r in rec],dtype=torch.float64) for k in ("parent","candidate_only")}
    val.update({k:torch.tensor([v for chunk in pieces for v in chunk[k]],dtype=torch.float64) for k in ("forward","reverse")})
    val["direction"] = .5*(val["forward"]-val["reverse"])
    label = torch.tensor([r["label"] for r in rec])
    margins = {k:(v-v.gather(1,label[:,None]))/TEMPERATURE for k,v in val.items()}
    # One nonnegative scalar per specified control. Normalize each signal by the RMS of its within-query
    # margins on the fit folds only, then fit a convex likelihood using the exact same three candidates.
    weights = {}
    for key in ("candidate_only","forward","reverse","direction"):
        combined = torch.empty_like(val[key])
        weights[key] = []
        for f in range(3):
            keep, test = folds!=f,folds==f
            rms = margins[key][keep].square().mean().sqrt()
            if rms <= 1e-12:
                alpha,scale=0.,0.
            else:
                scale = float(margins["parent"][keep].square().mean().sqrt()/rms)
                scaled = scale*margins[key]
                alpha,_ = fit_weight((margins["parent"],scaled,torch.ones_like(scaled,dtype=torch.bool)),keep)
            combined[test] = (1-alpha)*val["parent"][test]+alpha*scale*val[key][test]
            weights[key].append(dict(fold=f,fraction=alpha,fit_rms_scale=scale,fit_references=int(keep.sum())))
        val["parent_plus_"+key] = combined
    scores = {k:accuracy(v,label) for k,v in val.items()}
    # Bootstrap complete references, simultaneously pairing every method, including ties.
    rng = np.random.default_rng(42)
    draws = rng.integers(len(rec),size=(4000,len(rec)))
    def ci(x):
        z = x.numpy()
        return dict(mean=float(z.mean()),ci95=np.quantile(z[draws].mean(1),[.025,.975]).tolist())
    evidence = []
    for i,r in enumerate(rec):
        evidence.append(dict(r,fold=int(folds[i]),forward=val["forward"][i].tolist(),reverse=val["reverse"][i].tolist(),
                             directional=val["direction"][i].tolist(),oof_parent_plus_direction=val["parent_plus_direction"][i].tolist()))
    write_json(dest/"references.json",evidence)
    fgt = val["forward"].gather(1,label[:,None]).flatten()
    rgt = val["reverse"].gather(1,label[:,None]).flatten()
    report = dict(dataset=p["dataset"],split="train",references=len(rec),original_full_parent_rank_parity=True,seed=42,
                  candidates="The annotated target plus the two highest-scoring legal non-targets under the frozen dual readout.",
                  scope="Forced choice among three training images. All fitted word heads exclude these references; "
                        "the published parent mixing/scales had used this training holdout. Only new scale estimates are cross-fitted.",
                  intervals="4000 paired reference bootstrap draws, conditional on the three fitted calibration folds; fractional top ties.",
                  standalone_and_oof_accuracy={k:ci(v) for k,v in scores.items()},
                  paired_vs_parent={k:ci(v-scores["parent"]) for k,v in scores.items() if k.startswith("parent_plus_")},
                  paired_forward_minus_reverse=ci(scores["forward"]-scores["reverse"]),
                  paired_fused_forward_minus_reverse=ci(scores["parent_plus_forward"]-scores["parent_plus_reverse"]),
                  paired_fused_direction_minus_single=ci(scores["parent_plus_direction"]-scores["parent_plus_candidate_only"]),
                  target_forward_minus_reverse_cosine=ci(fgt-rgt),forward_closer_for_target=ci((fgt>rgt).double()+.5*(fgt==rgt)),
                  parent_task_weight=p["parent_task_weight"],folds=weights)
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    fig,ax=plt.subplots(figsize=(6,3),layout="constrained")
    variants = ["parent","parent_plus_candidate_only","parent_plus_reverse","parent_plus_forward","parent_plus_direction"]
    est = [report["standalone_and_oof_accuracy"][k] for k in variants]
    means = np.array([e["mean"] for e in est])
    bounds = np.array([e["ci95"] for e in est]).T
    ax.errorbar(range(5),means,yerr=np.abs(bounds-means),fmt="o",capsize=3)
    ax.set(xticks=range(5),xticklabels=["Parent","+ single","+ reverse","+ forward","+ direction"],ylabel="Three-way target accuracy")
    with atomic_file(dest/"accuracy.png","wb") as stream:
        fig.savefig(stream,format="png",dpi=150)
    plt.close(fig)
    write_json(dest/"summary.json",report)
    print("Parent",ci(scores["parent"]),"directional gain",report["paired_vs_parent"]["parent_plus_direction"],flush=True)


@torch.inference_mode()
def run(args,rank,world,device):
    root = args.runs/"_checks"
    dual,head = (root/k/args.dataset for k in ("platonic_dual_readout","platonic_task_edit_head"))
    dest = root/"platonic_paired_image_readout"/args.dataset/f"train-{args.references}"
    bench = load_split(args.data_root,args.dataset,"train")
    cfg = {}
    if rank==0:
        signature = model_signature(args.model_path)
        if (signature!=read_json(native_stage(args)/"config.json")["base_model"]
                or read_json(head/"config.json")["train_limit"]!=0):
            raise ValueError("Expected the identical frozen Qwen model and complete original training data")
        cfg = dict(dataset=args.dataset,split="train",scope=scope_signature(bench),source=digest_file(Path(__file__)),
                   model=signature,wrapper=digest_file(args.model_path/"scripts/qwen3_vl_embedding.py"),prompt=PAIR_PROMPT,
                   native_fold=digest_file(dual/"native_fold.pt"),parent=digest_file(dual/"calibration.json"),
                   parent_ranks=digest_file(dual/"heldout_ranks.pt"),head=digest_file(head/"calibration_fit/head.pt"),
                   head_geometry=digest_file(head/"gallery.pt"),scales=digest_file(head/"calibration.json"),
                   seed=42,references=args.references,batch_size=args.batch_size,temperature=TEMPERATURE,
                   versions={k:version(k) for k in ("torch","transformers","qwen-vl-utils")})
    with stage_directory(dest,cfg,args.clean,rank):
        if (dest/"summary.json").is_file():
            if rank==0:
                print(read_json(dest/"summary.json"),flush=True)
            return
        if rank==0 and not (dest/"plan.pt").is_file():
            plan(args,dest,dual,head,device)
        synchronize()
        p = load_tensor(dest/"plan.pt")
        extract(args,dest,p,bench,rank,world)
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
        cli.error("Three-fold calibration needs at least three references and a positive batch size")
    with distributed() as runtime:
        run(args,*runtime)
