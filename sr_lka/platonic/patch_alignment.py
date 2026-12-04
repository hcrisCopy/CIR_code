"""Training-split probe of image- and position-centered DINOv3 patches against cached Qwen layer-28 visual states."""

import argparse
from collections import defaultdict
from dataclasses import replace
from importlib.metadata import version
import math
from pathlib import Path

import numpy as np
from PIL import Image
from qwen_vl_utils.vision_process import smart_resize
import torch
from torch.nn import functional as F
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

from data import load_split
from gallery_cache import shard_file, shards
from metrics import scope_signature
from model import MIN_PIXELS, MAX_PIXELS
from runtime import atomic_file, digest_file, distributed, model_signature, read_json, save_tensor, stage_directory, synchronize, write_json
from sr_lka.features import image_names, load_tensor
from sr_lka.platonic import context_lens as lens
from sr_lka.platonic.caption_targets import training_captions


GRID = 7
SIZES = (224, 448)
RIDGE = .1


def overlap_weights(n):
    # Integrate a piecewise constant patch over each normalized 1/7-wide interval.
    # Unlike overlapping adaptive bins, this exactly preserves the source image's spatial mean.
    left = torch.arange(GRID).double()[:,None]/GRID
    old = torch.arange(n).double()[None,:]/n
    return (torch.minimum(left+1/GRID,old+1/n) - torch.maximum(left,old)).clamp_min(0).mul(GRID).float()


def qwen_grid(hs, height, width, name):
    # The Qwen 4.57.1 merged grid enumerates (h,w) with w fastest. See get_rope_index in
    # https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py
    h,w = smart_resize(height,width,factor=32,min_pixels=MIN_PIXELS,max_pixels=MAX_PIXELS)
    h,w = h//32,w//32
    if h*w != len(hs):
        raise ValueError(f"Unverified Qwen coordinates for {name}: raw {height}x{width}, grid {h}x{w}, span {len(hs)}")
    x = hs.float().view(h,w,2048)
    pooled = torch.einsum("ai,ijc,bj->abc",overlap_weights(h),x,overlap_weights(w)).reshape(GRID**2,2048)
    if not ((pooled.mean(0)-x.mean((0,1))).abs() <= 2e-5*x.abs().mean((0,1)).clamp_min(1.)).all():
        raise ValueError(f"Area pooling failed its mean-preservation identity for {name}")
    return pooled, (h,w)


def dino_grid(model, processor, images, size, device):
    # DINOv3 uses CLS, register tokens, then 16-pixel patches in raster order.
    # https://arxiv.org/abs/2508.10104 ; both resolutions use an uncropped view of the original.
    pixels = processor(images=images,size={"height":size,"width":size},do_center_crop=False,return_tensors="pt").pixel_values
    side = size//16
    start = 1+model.config.num_register_tokens
    with torch.autocast("cuda",dtype=torch.bfloat16):
        hidden = model(pixel_values=pixels.to(device)).last_hidden_state
    if pixels.shape[-2:] != (size,size) or hidden.shape != (len(images), start+side**2,1024):
        raise ValueError("DINO processor and model disagree on the uncropped patch grid")
    patches = F.normalize(hidden[:,start:].float(),dim=-1).reshape(len(images),side,side,1024).permute(0,3,1,2)
    pool = F.avg_pool2d(patches,kernel_size=side//GRID).flatten(2).transpose(1,2)
    return pool.half().cpu().contiguous(), F.normalize(hidden[:,0].float(),dim=1).cpu()


def prepare_shards(args, dest, bench, all_names, chosen, raw, width, rank, world, device):
    ranges = [(a,b) for a,b in shards(len(chosen),args.batch_size,rank,world)
              if not shard_file(dest/"features",a,b,"pt").is_file()]
    if not ranges:
        return
    processor = AutoImageProcessor.from_pretrained(args.dino_path,local_files_only=True,use_fast=True)
    model = AutoModel.from_pretrained(args.dino_path,local_files_only=True,dtype=torch.float32,attn_implementation="sdpa").to(device).eval()
    if (model.config.model_type,model.config.patch_size,model.config.hidden_size) != ("dinov3_vit",16,1024):
        raise ValueError("Expected frozen DINOv3 ViT-L/16")
    if processor.size != {"height":224,"width":224} or not processor.do_resize or getattr(processor,"do_center_crop",False):
        raise ValueError("The checkpoint's native DINO image processor is not a 224-square uncropped resize")
    for a,b in tqdm(ranges,desc="Pair existing Qwen grids with DINO at 224 and 448",disable=rank!=0):
        ids = chosen[a:b]
        images, qwen, terminals, grids = [], [], [], []
        by_id = {n:(hs,term) for n,hs,term in lens.visual_rows(raw,width,all_names,ids,False)}
        for n in ids:
            with Image.open(bench.image_paths[n]) as im:
                # Qwen's fetch_image composites RGBA on white; use those same original pixels.
                if im.mode == "RGBA":
                    color = Image.new("RGB",im.size,"white")
                    color.paste(im,mask=im.getchannel("A"))
                else:
                    color = im.convert("RGB")
                images.append(color)
                hs, term = by_id[n]
                y, grid = qwen_grid(hs,im.height,im.width,n)
            qwen.append(y)
            grids.append(grid)
            terminals.append(term)
        values = dict(ids=ids,qwen=torch.stack(qwen),terminal=torch.stack(terminals),qwen_hw=grids)
        for resolution in SIZES:
            values[str(resolution)] = dino_grid(model,processor,images,resolution,device)
        save_tensor(shard_file(dest/"features",a,b,"pt"),values)


def ridge(x,y):
    # Scale the penalty by the mean nonzero Gram eigenvalue, following sr_lka.visual_cache._ridge.
    if x.size(0) <= x.size(1):
        gram = x @ x.T
        gram.diagonal().add_(RIDGE*gram.diagonal().mean())
        return x.T @ torch.linalg.solve(gram,y)
    gram = x.T @ x
    gram.diagonal().add_(RIDGE*gram.diagonal().mean())
    return torch.linalg.solve(gram,x.T @ y)


def learn(x, cls, term, y, fit):
    # All fitted statistics, including the fixed spatial biases, come from fit images only.
    xt, yt = x[fit], y[fit]
    dx = xt-xt.mean(1,keepdim=True)
    dy = yt-yt.mean(1,keepdim=True)
    pos_x,pos_y = dx.mean(0),dy.mean(0)
    local = ridge((dx-pos_x).flatten(0,1),(dy-pos_y).flatten(0,1))
    global_x = torch.cat((cls[fit],term[fit]),1)
    xm, ym = global_x.mean(0), yt.mean((0,1))
    mean_map = ridge(global_x-xm,yt.mean(1)-ym)
    return dict(local=local,pos_x=pos_x,pos_y=pos_y,mean_map=mean_map,xm=xm,ym=ym)


def predict(x,cls,term,model):
    # Deliberately accepts no held-out Qwen visual states. The observed Qwen terminal is a global input.
    residual = (x-x.mean(1,keepdim=True)-model["pos_x"]) @ model["local"]
    mean = (torch.cat((cls,term),1)-model["xm"]) @ model["mean_map"] + model["ym"]
    return residual, mean


def geometry(pred, truth, names):
    # Compute cosine controls in doubly centered coordinates, before adding any image mean or fixed position.
    p,t = F.normalize(pred,dim=-1),F.normalize(truth,dim=-1)
    n, cells = len(t), t.size(1)
    rng = torch.Generator().manual_seed(42)
    perm = torch.randperm(n,generator=rng).to(p.device)
    donors = torch.empty_like(perm)
    donors[perm] = perm.roll(1)
    # A separate, uniformly sampled nonidentity cyclic cell shift per image.
    spatial = (torch.arange(cells,device=p.device)[None,:] +
               torch.randint(1,cells,(n,1),generator=rng).to(p.device)) % cells
    ij = torch.arange(cells,device=p.device)
    rows = []
    for ids in tqdm(torch.arange(n,device=p.device).split(32),desc="Evaluate image-held local correspondence"):
        A,B,other = p[ids],t[ids],t[donors[ids]]
        own, foreign = A @ B.transpose(1,2), A @ other.transpose(1,2)
        diag = own.diagonal(dim1=1,dim2=2)
        shifted = own.gather(2,spatial[ids,:,None]).squeeze(2)
        wrong = foreign.diagonal(dim1=1,dim2=2)
        # Across *different* images, compare the chosen patch with Qwen-to-Qwen neighbors in the same foreign image.
        oracle = B @ other.transpose(1,2)
        selected, teacher = foreign.argmax(-1), oracle.argmax(-1)
        # At a fixed spatial cell, retrieve the correct image among ALL probe images.
        same_position_top = torch.einsum("ipd,jpd->ipj",A,t).argmax(-1)
        metrics = dict(matched_cosine=diag.mean(1),wrong_position_cosine=shifted.mean(1),
                       wrong_image_same_position_cosine=wrong.mean(1),matched_minus_wrong_position=(diag-shifted).mean(1),
                       matched_minus_wrong_image=(diag-wrong).mean(1),
                       within_image_position_top1=(own.argmax(-1)==ij).float().mean(1),
                       fixed_position_image_top1=(same_position_top==ids[:,None]).float().mean(1),
                       foreign_neighbor_top1=(selected==teacher).float().mean(1),
                       foreign_neighbor_top5=(oracle.topk(5).indices==selected[:,:,None]).any(-1).float().mean(1),
                       residual_r2=1-(pred[ids]-truth[ids]).square().sum((1,2))/truth[ids].square().sum((1,2)))
        if not all(v.isfinite().all() for v in metrics.values()):
            raise ValueError("Degenerate held-out visual residual or nonfinite geometry")
        rows.extend(dict(image=names[i],foreign=names[int(donors[i])],**{k:float(v[j]) for k,v in metrics.items()})
                    for j,i in enumerate(ids.tolist()))
    return rows


def label_tests(args, bench, plan, groups, excluded, raw_data, offsets, device):
    # LatentLens motivates contextual token exemplars, cf. https://proceedings.mlr.press/v306/krojer26a.html.
    # Reuse the actual edit-word alignment and eight-context bank from our original training-only screen.
    tokenizer = AutoTokenizer.from_pretrained(args.model_path,local_files_only=True,use_fast=True)
    if not tokenizer.is_fast:
        raise ValueError("Need exact tokenizer offsets to identify named edit tokens")
    lexicon = lens.make_lexicon(bench,tokenizer,offsets,True)
    bank = lens.word_bank(bench.queries,lexicon,excluded)
    source = args.runs/"_checks/platonic_context_lens"/args.dataset/"train-256"
    scale = load_tensor(source/"normalization.pt")
    if set(scale["gallery_ids"]) & excluded or read_json(source/"config.json")["scope"] != scope_signature(bench):
        raise ValueError("ContextLens normalization must exclude all original probe images")
    scale = {k:scale[k].to(device) for k in ("visual","text")}
    names = sorted({n for g in groups for n in g[:2]})
    captions, files = training_captions(args.dqu_root,replace(bench,queries=[replace(bench.queries[plan[0]],target=n) for n in names]))
    if files != read_json(source/"config.json")["dqu_files"]:
        raise ValueError("The labeled word witnesses differ from the archived training captions")
    mentions = {n:lens.mentioned(c) for n,c in captions.items()}
    result = []
    needed = defaultdict(set)
    for r,g in zip(plan,groups,strict=True):
        q = bench.queries[r]
        ref,target = g[:2]
        left,right = mentions[ref],mentions[target]
        target_words = sorted((right-left) & bank.keys() & lexicon[r].keys())
        ref_words = sorted((left-right) & bank.keys() & lexicon[r].keys())
        pair = [lens.stable_word(q.key,i,s & bank.keys()) for i,s in enumerate((left-right,right-left))]
        for n in (ref,target):
            needed[n].update(target_words+ref_words+[w for w in pair if w])
        result.append(dict(key=q.key,reference=ref,target=target,edit=q.caption,target_words=target_words,
                           reference_words=ref_words,matched_positive_words=pair))
    all_words = set().union(*needed.values())
    tokens = raw_data[3]
    bases = {w:lens.zunit(tokens[[j for _,j in bank[w]]].to(device),scale["text"]) for w in all_words}
    return result,needed,bases,scale["visual"]


def behavior(names,tests,needed,bases,visual,views):
    idx = {n:i for i,n in enumerate(names)}
    scores = {}
    for name, words in needed.items():
        if not words:
            continue
        words = sorted(words)
        contexts = torch.cat([bases[w] for w in words]).T
        for tag, v in views.items():
            vectors = lens.zunit(v[idx[name]],visual)
            sims = (vectors @ contexts).reshape(len(vectors),len(words),lens.CONTEXTS).amax(-1)
            pooled = sims.topk(max(1,math.ceil(.05*len(sims))),dim=0).values.mean(0)
            scores[name,tag] = dict(zip(words,pooled.tolist(),strict=True))
    results = []
    for item in tests:
        pair = item["matched_positive_words"]
        row = dict(item)
        for tag in views:
            ref,tgt = (scores.get((item[k],tag),{}) for k in ("reference","target"))
            margins = [tgt[w]-ref[w] for w in item["target_words"]]+[ref[w]-tgt[w] for w in item["reference_words"]]
            score = dict(edit_direction=np.mean([lens.half_win(s) for s in margins]).item() if margins else None)
            score["positive_word_swap"] = (lens.half_win(ref[pair[0]]+tgt[pair[1]]-ref[pair[1]]-tgt[pair[0]])
                                           if all(pair) else None)
            row[tag] = score
        results.append(row)
    summary = {}
    for measure in ("edit_direction","positive_word_swap"):
        rows = [r for r in results if r["global_only"][measure] is not None]
        summary[measure] = {tag:lens.interval([r[tag][measure] for r in rows]) for tag in views}
        summary[measure]["mapped_minus_global_paired"] = lens.interval([r["mapped"][measure]-r["global_only"][measure] for r in rows])
        summary[measure]["true_minus_global_paired"] = lens.interval([r["true_qwen"][measure]-r["global_only"][measure] for r in rows])
    return results,summary


def evaluate(args,dest,bench,plan,groups,protected,chosen,fit_ids,raw_data,offsets,device):
    data = defaultdict(list)
    for a,b in shards(len(chosen),args.batch_size):
        p = load_tensor(shard_file(dest/"features",a,b,"pt"))
        if p["ids"] != chosen[a:b]:
            raise ValueError(f"Probe cache has wrong image identities: {a}:{b}")
        for k in ("qwen","terminal","qwen_hw"):
            data[k].append(torch.as_tensor(p[k]))
        for sz in SIZES:
            x,cls = p[str(sz)]
            data[f"x{sz}"].append(x)
            data[f"cls{sz}"].append(cls)
    fit = torch.tensor([i for i,n in enumerate(chosen) if n in fit_ids],device=device)
    held = torch.tensor([i for i,n in enumerate(chosen) if n not in fit_ids],device=device)
    names = [chosen[i] for i in held.tolist()]
    if set(names)!={n for g in groups for n in g} or fit_ids & protected or len(fit_ids)!=len(fit):
        raise ValueError("Projection fit and original candidate plan are not image-disjoint")
    truth = torch.cat(data.pop("qwen")).to(device)
    terminals = F.normalize(torch.cat(data.pop("terminal")).to(device).float(),dim=1)
    grids = torch.cat(data.pop("qwen_hw"))
    tests,needed,bank,visual = label_tests(args,bench,plan,groups,protected,raw_data,offsets,device)
    report = dict(dataset=bench.dataset,split="train",fit_images=len(fit),probe_images=len(held),
                  references=len(plan),qwen_grids_smaller_than_7_in_one_axis=int((grids[held.cpu()].amin(1)<7).sum()),
                  normalized_cells=49,within_image_chance=1/49,fixed_position_image_chance=1/len(held),
                  foreign_neighbor_chance=[1/49,5/49],ci="4000 bootstrap resamples by probe image for geometry "
                  "and by reference for behavior; conditional on the fitted map and fixed neighbor gallery",
                  labels="Endpoint word witnesses use released training image descriptions; omission does not establish absence.",
                  mean_input="DINO CLS and the frozen Qwen image terminal; held Qwen visual states are only ground truth.",
                  resolutions={})
    for size in SIZES:
        x = torch.cat(data.pop(f"x{size}")).to(device).float()
        cls = torch.cat(data.pop(f"cls{size}")).to(device)
        model = learn(x,cls,terminals,truth,fit)
        save_tensor(dest/f"map_{size}.pt",{k:v.cpu() for k,v in model.items()})
        pred,mu = predict(x[held],cls[held],terminals[held],model)
        observed = truth[held]
        residual = observed-observed.mean(1,keepdim=True)-model["pos_y"]
        rows = geometry(pred,residual,names)
        geom = {k:lens.interval([r[k] for r in rows]) for k in rows[0] if k not in ("image","foreign")}
        template = mu[:,None,:]+model["pos_y"]
        views = dict(true_qwen=observed,global_only=template,mapped=template+pred)
        behaviors, label = behavior(names,tests,needed,bank,visual,views)
        write_json(dest/f"evidence_{size}.json",dict(geometry=rows,behavior=behaviors))
        report["resolutions"][str(size)] = dict(geometry=geom,behavior=label,
                    mean_prediction_cosine=lens.interval(F.cosine_similarity(mu,observed.mean(1)).tolist()))
        del x,cls,residual,views,template,pred,observed,model
    # Both resolutions are paired on identical unseen images and use the identical donor permutation.
    first,second = (read_json(dest/f"evidence_{sz}.json")["geometry"] for sz in SIZES)
    if [(r["image"],r["foreign"]) for r in first] != [(r["image"],r["foreign"]) for r in second]:
        raise ValueError("Image identities differ across DINO resolutions")
    report["delta_448_minus_224"] = {k:lens.interval([b[k]-a[k] for a,b in zip(first,second,strict=True)])
                                     for k in first[0] if k not in ("image","foreign")}
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    fig,ax = plt.subplots(figsize=(6,3),layout="constrained")
    for j,sz in enumerate(SIZES):
        measures = ("matched_cosine","wrong_position_cosine","wrong_image_same_position_cosine")
        g = report["resolutions"][str(sz)]["geometry"]
        v = np.array([g[k]["mean"] for k in measures])
        ci = np.array([g[k]["ci95"] for k in measures]).T
        ax.errorbar(np.arange(3)+.10*j,v,yerr=np.abs(ci-v),fmt="o",capsize=3,label=str(sz))
    ax.set(xticks=range(3),xticklabels=["Correct cell","Wrong cell","Wrong image"],ylabel="Centered cosine")
    ax.legend(title="DINO pixels")
    with atomic_file(dest/"correspondence.png","wb") as out:
        fig.savefig(out,format="png",dpi=150)
    plt.close(fig)
    write_json(dest/"summary.json",report)
    for a,b in shards(len(chosen),args.batch_size):
        shard_file(dest/"features",a,b,"pt").unlink()
    (dest/"features").rmdir()
    for sz in SIZES:
        r = report["resolutions"][str(sz)]
        print(bench.dataset,sz,"matched-minus-wrong-position",r["geometry"]["matched_minus_wrong_position"],
              "edit-direction (paired mapped minus global)",r["behavior"]["edit_direction"]["mapped_minus_global_paired"],flush=True)


@torch.inference_mode()
def run(args,rank,world,device):
    bench = load_split(args.data_root,args.dataset,"train")
    rows,groups,_,plan_sha = lens.read_plan(bench,args.runs)
    protected = {n for g in groups for n in g}
    rng = torch.Generator().manual_seed(42)
    sample = sorted(torch.randperm(len(rows),generator=rng)[:args.references].tolist())
    plan,groups = [rows[i] for i in sample],[groups[i] for i in sample]
    names = image_names(bench.queries)
    available = [n for n in names if n not in protected]
    fit_ids = {available[i] for i in torch.randperm(len(available),generator=rng)[:args.fit_images].tolist()}
    if len(fit_ids)!=args.fit_images:
        raise ValueError("Insufficient independent training images")
    active = fit_ids | {n for g in groups for n in g}
    chosen = [n for n in names if n in active]
    dest = args.runs/"_checks/platonic_patch_alignment"/args.dataset/f"train-{args.fit_images}-probe-{args.references}"
    raw,width,tokens,offsets,packed,tokenizer = lens.read_inputs(args,bench)
    ctx_dir = args.runs/"_checks/platonic_context_lens"/args.dataset/"train-256"
    cfg = {}
    if rank==0:
        nc = read_json(raw/"config.json")
        original = read_json(ctx_dir/"config.json")
        if (original["plan"]!=plan_sha or original["packed"]!=packed or original["raw"]!=digest_file(raw/"config.json")
                or original["tokenizer"]!=tokenizer or nc["layer"]!=28 or nc["base_model"]["config.json"]!=digest_file(args.model_path/"config.json")):
            raise ValueError("The original plan, text anchors and visual cache disagree on the frozen model or training inputs")
        cfg = dict(dataset=args.dataset,scope=scope_signature(bench),source=digest_file(Path(__file__)),plan=plan_sha,
                   raw=original["raw"],packed=packed,context=original,normalization=digest_file(ctx_dir/"normalization.pt"),
                   fit_ids=sorted(fit_ids),probe_rows=plan,dino=model_signature(args.dino_path),resolutions=list(SIZES),
                   patch_size=16,pooled=GRID,batch=args.batch_size,ridge=RIDGE,seed=42,
                   versions={k:version(k) for k in ("torch","transformers","qwen-vl-utils","Pillow")})
    with stage_directory(dest,cfg,args.clean,rank):
        if (dest/"summary.json").exists():
            if rank==0:
                print("Completed probe",dest/"summary.json",flush=True)
            return
        prepare_shards(args,dest,bench,names,chosen,raw,width,rank,world,device)
        synchronize()
        if rank==0:
            evaluate(args,dest,bench,plan,groups,protected,chosen,fit_ids,(raw,width,names,tokens),offsets,device)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset",required=True,choices=("fashioniq","cirr"))
    cli.add_argument("--data-root",type=Path,default=Path("../CIR_data/datasets"))
    cli.add_argument("--runs",type=Path,default=Path("../CIR_data/runs"))
    cli.add_argument("--dqu-root",type=Path,default=Path("../CIR_data/auxiliary/dqu_train_image_captions"))
    cli.add_argument("--model-path",type=Path,default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    cli.add_argument("--dino-path",type=Path,default=Path("../DINO/dinov3-vitl16-pretrain-lvd1689m"))
    cli.add_argument("--fit-images",type=int,default=768)
    cli.add_argument("--references",type=int,default=256)
    cli.add_argument("--batch-size",type=int,default=12)
    cli.add_argument("--clean",action="store_true")
    args = cli.parse_args()
    if not 2<=args.references<=256 or args.fit_images<2 or args.batch_size<1:
        cli.error("Need 2–256 probe references, at least two independent fit images and a positive batch size")
    with distributed() as runtime:
        run(args,*runtime)
