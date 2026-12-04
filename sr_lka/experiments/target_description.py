"""Describe the edited target, resolve obsolete source evidence, and retrieve with one native vector."""
import argparse
from pathlib import Path
import runpy

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps, ImageStat
import torch
from torch.nn import functional as F
from tqdm import tqdm
from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor

from metrics import rank_query, scope_signature, summarize
from runtime import digest_file, distributed, model_signature, read_json, stage_directory, write_json
from sr_lka.experiments.witness_transport import describe, transport
from sr_lka.gallery_objective import GalleryObjective
from sr_lka.platonic.paired_patch_grid import directory
from sr_lka.platonic.prompt_agreement import legal_rows
from sr_lka.platonic.task_edit_head import holdout
from sr_lka.platonic.train_moment_rotation import prepare


CAPTION = ("The user wants to retrieve a real photograph after applying an edit to the reference photograph. "
           "Write a concise, standalone description of the desired target photograph, as one sentence. "
           "Include explicitly requested details and still relevant visible details. Describe the desired "
           "appearance directly. Do not mention the process, the reference, or invent extra details. Edit: ")
PICK = ("The first photo is the reference. The second shows four numbered region proposals on that same photo. "
        "Which region contains the existing visual detail that the edit most clearly replaces or removes? "
        "Choose 0 if nothing should be hidden, if it is an addition, or if no single region is appropriate. "
        "Answer with one digit from 0 through 4. Edit: ")
DESCRIBED = ("Retrieve the target photograph described by the text. If a reference photograph is present, "
             "use it to preserve visual details that the request leaves unchanged.")
ARMS = ("native","raw_reprompt","caption_only","caption_image","shifted","shared")
COLORS = ((255,70,80),(30,180,255),(95,230,65),(255,169,20))


class Instruct:
    def __init__(self,path,device):
        self.device = device
        self.proc = Qwen3VLProcessor.from_pretrained(path,local_files_only=True)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            path,dtype=torch.bfloat16,attn_implementation="sdpa",local_files_only=True).eval().to(device)

    def inputs(self,images,text):
        # Match the official multi-image structure; retain the native aspect ratio in every view.
        content = [{"type":"image","image":ImageOps.contain(im,(512,512))} for im in images]
        chat = [{"role":"user","content":[*content,{"type":"text","text":text}]}]
        batch = self.proc.apply_chat_template(chat,add_generation_prompt=True,tokenize=True,return_dict=True,
                                               return_tensors="pt").to(self.device)
        cfg = self.model.config
        lengths = batch.image_grid_thw.prod(1)//cfg.vision_config.spatial_merge_size**2
        if len(lengths)!=len(images) or batch.input_ids.eq(cfg.image_token_id).sum()!=lengths.sum():
            raise ValueError("Official generation template lost an image")
        return batch

    def caption(self,image,edit):
        batch = self.inputs([image],CAPTION+edit)
        ids = self.model.generate(**batch,do_sample=False,max_new_tokens=96)
        added = ids[0,batch.input_ids.size(1):]
        text = self.proc.tokenizer.decode(added,skip_special_tokens=True).strip()
        if not text:
            raise ValueError("Empty target description")
        return text,int(len(added)),bool(int(added[-1]) in self.model.generation_config.eos_token_id
                    if isinstance(self.model.generation_config.eos_token_id,list)
                    else int(added[-1])==self.model.generation_config.eos_token_id)

    def choice(self,images,text,answers):
        batch = self.inputs(images,text)
        ids = [self.proc.tokenizer.encode(x,add_special_tokens=False) for x in answers]
        if any(len(i)!=1 for i in ids) or len({i[0] for i in ids})!=len(ids):
            raise ValueError("Choices must have distinct single token IDs")
        logits = self.model(**batch,use_cache=False,logits_to_keep=1).logits[0,-1].float()
        return logits[[i[0] for i in ids]].tolist()


def partition(q,d):
    kernel = .5*(transport(q,q)+transport(d,d))
    kernel.fill_diagonal_(-torch.inf)
    edge = kernel.softmax(1)
    edge = .5*(edge+edge.T)
    scale = edge.sum(1).rsqrt()
    _,vec = torch.linalg.eigh((edge*scale[:,None]*scale[None]).double())
    features = F.normalize(vec[:,-4:],dim=1)
    # Deterministic farthest-point initialization in the normalized-cut embedding.
    centers = [features[0]]
    for _ in range(3):
        far = torch.cdist(features,torch.stack(centers)).amin(1).argmax()
        centers.append(features[far])
    c = torch.stack(centers)
    for _ in range(15):
        labels = torch.cdist(features,c).argmin(1)
        if len(labels.unique())!=4:
            raise ValueError("Degenerate spectral region partition")
        c = torch.stack([features[labels==i].mean(0) for i in range(4)])
    return labels.reshape(7,7).cpu().numpy()


def masks(labels,size):
    image = Image.fromarray(labels.astype(np.uint8)).resize(size,Image.Resampling.NEAREST)
    return [Image.fromarray(np.uint8(np.asarray(image)==k)*255) for k in range(4)]


def numbered(image,labels):
    raw = ImageOps.contain(image,(512,512))
    result = raw.copy()
    draw = ImageDraw.Draw(result)
    font = ImageFont.truetype("DejaVuSans-Bold.ttf",max(14,round(min(raw.size)*.07)))
    for k,m in enumerate(masks(labels,raw.size)):
        tint = Image.blend(raw,Image.new("RGB",raw.size,COLORS[k]),.35)
        result.paste(tint,mask=m)
    for k in range(4):
        cells = np.argwhere(labels==k)
        y,x = cells[((cells-cells.mean(0))**2).sum(1).argmin()]
        xy = ((x+.5)*raw.width/7,(y+.5)*raw.height/7)
        draw.text(xy,str(k+1),font=font,fill="white",stroke_width=2,stroke_fill="black",anchor="mm")
    return result


def suppressed(im,selection):
    m = Image.fromarray(selection.astype(np.uint8)*255).resize(im.size,Image.Resampling.NEAREST)
    mean = tuple(round(v) for v in ImageStat.Stat(im,mask=m).mean)
    copy = im.copy()
    copy.paste(mean,(0,0,*im.size),m)
    return copy


def load_image(path):
    with Image.open(path) as raw:
        im = raw.convert("RGBA")
    return Image.alpha_composite(Image.new("RGBA",im.size,"white"),im).convert("RGB")


def pick_rows(data,args):
    if args.split=="val" and args.samples==0:
        return list(range(len(data.refs)))
    rows = holdout(data.refs)[1].tolist() if args.split=="train" else list(range(len(data.refs)))
    rng = torch.Generator().manual_seed(42)
    seen,out = set(),[]
    for u in torch.randperm(len(rows),generator=rng):
        i = rows[int(u)]
        src = data.bench.queries[i].reference
        if src not in seen:
            out.append(i)
            seen.add(src)
            if args.samples and len(out)==args.samples:
                break
    if len(out)<args.samples:
        raise ValueError("Too few independent references")
    return out


def embedded(model,items):
    chats = [model.format_model_input(instruction=DESCRIBED,**x) for x in items]
    batch = model._preprocess_inputs(chats)
    expected = sum("image" in x for x in items)
    cfg = model.model.config
    if len(batch.image_grid_thw)!=expected or batch.input_ids.eq(cfg.image_token_id).sum()!=(
            batch.image_grid_thw.prod(1)//cfg.vision_config.spatial_merge_size**2).sum():
        raise ValueError("The native embedding processor lost a reference view")
    out = model.forward(batch.to(model.model.device))
    z = model._pooling_last(out["last_hidden_state"],out["attention_mask"])
    return F.normalize(F.normalize(z,dim=1).float(),dim=1)


def run(args,device):
    data,task,q,d,_ = prepare(args,device)
    rows = pick_rows(data,args)
    dest = args.runs/args.dataset/"sr_lka_target_description"/args.split/(f"sample-{args.samples}" if args.samples else "all")
    script = args.model_path/"scripts/qwen3_vl_embedding.py"
    cfg = dict(scope=scope_signature(data.bench),rows=rows,seed=42,caption=CAPTION,pick=PICK,described=DESCRIBED,
               generator=model_signature(args.generator),embedding=model_signature(args.model_path),wrapper=digest_file(script),
               grids=digest_file(directory(args,args.split)/"complete.json"),source=digest_file(Path(__file__)))
    gallery = data.gallery[0]
    index = {n:i for i,n in enumerate(data.names)}
    obj = GalleryObjective(data.bench,data.bench.queries,data.names,gallery) if args.split=="train" else None
    with stage_directory(dest,cfg,args.clean,0):
        gen = model = None
        records = []
        for ix in tqdm(rows,desc="Compose targets from the reference and edit"):
            row = data.bench.queries[ix]
            file = dest/"rows"/f"{ix:06d}.json"
            if not file.is_file():
                if gen is None:
                    gen = Instruct(args.generator,device)
                    cls = runpy.run_path(str(script))["Qwen3VLEmbedder"]
                    model = cls(str(args.model_path),dtype=torch.bfloat16,attn_implementation="sdpa",local_files_only=True)
                ref = load_image(data.bench.image_paths[row.reference])
                src = data.refs[ix]
                labels = partition(q[src],d[src])
                caption,length,ended = gen.caption(ref,row.caption)
                scores = gen.choice([ref,numbered(ref,labels)],PICK+row.caption,list("01234"))
                region = int(np.argmax(scores))
                actual = shifted = ref
                if region:
                    mask = labels==(region-1)
                    actual = suppressed(ref,mask)
                    shifted = suppressed(ref,np.roll(mask,(3,3),axis=(0,1)))
                items = [dict(image=ref,text=row.caption),dict(text=caption),dict(image=ref,text=caption),
                         dict(image=shifted,text=caption),dict(image=actual,text=caption)]
                vectors = torch.cat((task[ix:ix+1],embedded(model,items)))
                all_scores = vectors @ gallery.T
                ranks = {}
                if obj is not None:
                    allowed = legal_rows(obj,torch.tensor([ix],device=device))
                    target = obj.target[ix]
                    gold = all_scores[:,target,None]
                    tied = all_scores.eq(gold) & (torch.arange(len(gallery),device=device)<target)
                    rank = 1+((all_scores.gt(gold)|tied)&allowed).sum(1)
                    ranks = {arm:dict(global_rank=r) for arm,r in zip(ARMS,rank.tolist(),strict=True)}
                else:
                    names = data.bench.galleries[row.category]
                    cols = [index[n] for n in names]
                    for arm,s in zip(ARMS,all_scores[:,cols],strict=True):
                        ranks[arm] = rank_query(row,names,s)
                write_json(file,dict(key=row.key,reference=row.reference,original=row.caption,description=caption,
                                     tokens=length,ended=ended,region=region,choice=scores,labels=labels.tolist(),ranks=ranks))
            rec = read_json(file)
            if rec["key"]!=row.key:
                raise ValueError("Resumed query changed")
            records.append(rec)
        report = dict(queries=len(rows),chosen=sum(r["region"]!=0 for r in records),truncated=sum(not r["ended"] for r in records))
        if args.split=="val":
            report["metrics"] = {arm:summarize(args.dataset,[r["ranks"][arm] for r in records]) for arm in ARMS}
        else:
            rr = {a:[1/r["ranks"][a]["global_rank"] for r in records] for a in ARMS}
            report["mrr"] = {a:describe(v) for a,v in rr.items()}
            report["contrasts"] = {a+"-"+b:describe([u-v for u,v in zip(rr[a],rr[b])]) for a,b in (
                ("caption_image","native"),("caption_image","raw_reprompt"),("shared","caption_image"),
                ("shared","shifted"),("shared","native"))}
        write_json(dest/"complete.json",report)
        print(args.dataset,report,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",required=True,choices=("fashioniq","cirr"))
    p.add_argument("--split",required=True,choices=("train","val"))
    p.add_argument("--samples",type=int,default=64,help="Independent sample; zero for all validation queries")
    p.add_argument("--generator",type=Path,default=Path("../Qwen/Qwen3-VL-4B-Instruct"))
    p.add_argument("--model-path",type=Path,default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    p.add_argument("--runs",type=Path,default=Path("../CIR_data/runs"))
    p.add_argument("--data-root",type=Path,default=Path("../CIR_data/datasets"))
    p.add_argument("--clean",action="store_true")
    args=p.parse_args()
    if args.samples<0:
        p.error("Invalid query count")
    with distributed() as (_,world,device),torch.inference_mode():
        if world!=1:
            p.error("Assign one dataset per GPU")
        run(args,device)
