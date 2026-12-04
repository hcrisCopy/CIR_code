"""Register frozen Qwen and DINOv3 patch fields to the same uncropped image coordinates."""
import argparse
from pathlib import Path

from PIL import Image
import torch
from torch.nn import functional as F
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModel
from qwen_vl_utils.vision_process import smart_resize

from data import load_split
from gallery_cache import shard_file, shards
from metrics import scope_signature
from model import MAX_PIXELS, MIN_PIXELS
from runtime import digest_file, distributed, inputs_signature, model_signature, read_json, save_tensor, stage_directory, synchronize, write_json
from sr_lka.encoder import FrozenReadout
from sr_lka.features import image_names, load_tensor
from sr_lka.platonic.context_lens import visual_rows
from sr_lka.platonic.dense_cache import patch_grid
from sr_lka.platonic.patch_alignment import overlap_weights


WIDTH = 96
GRID = 7
BATCH = 16


def directory(args,split):
    return args.runs/"_checks/paired_patch_grid"/args.dataset/split


def projection(width,generator,device):
    # Fixed orthonormal sketches put all datasets in the same coordinates before learning the bridge.
    q,_ = torch.linalg.qr(torch.randn(width,WIDTH,generator=generator))
    return q.to(device)


def qwen_grid(hidden,image,frame):
    h,w = smart_resize(image.height,image.width,factor=32,min_pixels=MIN_PIXELS,max_pixels=MAX_PIXELS)
    h,w = h//32,w//32
    if h*w!=len(hidden):
        raise ValueError("Qwen pixel grid differs from the official token layout")
    z = F.normalize(hidden.to(frame).float(),dim=-1) @ frame
    return torch.einsum("ai,ijc,bj->abc",overlap_weights(h).to(frame),z.reshape(h,w,WIDTH),
                        overlap_weights(w).to(frame)).flatten(0,1)


def run(args,rank,world,device):
    bench = load_split(args.data_root,args.dataset,args.split)
    references = {q.reference for q in bench.queries}
    # Use training cache order so nearby raw readouts share an I/O shard.
    names = image_names(bench.queries) if args.split=="train" else list(bench.image_paths)
    complement = getattr(args,"complement",False)
    required = set(names) if args.split=="train" else {n for gallery in bench.galleries.values() for n in gallery}
    chosen = [n for n in names if (n in required and n not in references if complement else n in references)]
    raw = args.runs/args.dataset/"main/cache/sr_lka/layer-28/all"
    legacy = args.split=="train" and (raw/"raw/images").is_dir()
    cfg = dict(scope=scope_signature(bench),inputs=inputs_signature(args,bench),source=digest_file(Path(__file__)),
               qwen=model_signature(args.model_path),dino=model_signature(args.dino_model),width=WIDTH,grid=GRID)
    if legacy:
        rc = read_json(raw/"config.json")
        if rc["base_model"]!=cfg["qwen"] or rc["layer"]!=28 or rc["inputs"]!=cfg["inputs"]:
            raise ValueError("Native training image cache belongs to different inputs or Qwen checkpoint")
    dest = directory(args,args.split+("-gallery" if complement else ""))
    if complement:
        cfg["selection"] = "gallery minus reference images"
    elif (dest/"config.json").exists():
        old_source = read_json(dest/"config.json")["source"]
        if old_source=="0966fcfeaf1af4f14a89684b671ad6a1ee5d3719bf6331256c185f7c83cc3a49":
            # The first extractor had identical pixel and projection operations for reference images.
            cfg["source"] = old_source
    with stage_directory(dest,cfg,args.clean,rank):
        if (dest/"complete.json").exists():
            return
        rng = torch.Generator().manual_seed(42)
        qf,df = projection(2048,rng,device),projection(1024,rng,device)
        proc = AutoImageProcessor.from_pretrained(args.dino_model,local_files_only=True,use_fast=True)
        if proc.size!={"height":224,"width":224} or getattr(proc,"do_center_crop",False):
            raise ValueError("DINO crop/resize does not preserve normalized coordinates")
        dino = AutoModel.from_pretrained(args.dino_model,local_files_only=True,dtype=torch.float32,
                                         attn_implementation="sdpa").eval().to(device)
        qwen = None if legacy else FrozenReadout(args.model_path).eval().to(device)
        for a,b in tqdm(list(shards(len(chosen),BATCH,rank,world)),desc=f"对齐同图位置 {args.dataset}/{args.split}",disable=rank!=0):
            file = shard_file(dest/"parts",a,b,"pt")
            if file.exists():
                continue
            ids = chosen[a:b]
            paths = [bench.image_paths[n] for n in ids]
            images = []
            for path in paths:
                with Image.open(path) as raw_image:
                    im = raw_image.convert("RGBA")
                    bg = Image.new("RGBA",im.size,"white")
                    images.append(Image.alpha_composite(bg,im).convert("RGB"))
            pixels = proc(images=images,return_tensors="pt").pixel_values
            d = patch_grid(dino,pixels,device) @ df
            d = F.avg_pool2d(d.permute(0,3,1,2),2).flatten(2).transpose(1,2)
            if legacy:
                hs = {n:z for n,z,_ in visual_rows(raw,rc["batch_size"],names,ids,False)}
                hidden = [hs[n] for n in ids]
            else:
                hidden = []
                for j in range(0,len(paths),4):
                    _,v,valid = qwen.read_gallery_tokens(paths[j:j+4])
                    hidden.extend([s[m] for s,m in zip(v,valid,strict=True)])
            q = torch.stack([qwen_grid(v,im,qf) for v,im in zip(hidden,images,strict=True)])
            if q.shape!=d.shape or q.shape!=(len(ids),GRID**2,WIDTH) or not (q.isfinite().all() and d.isfinite().all()):
                raise ValueError("Invalid paired patch grid")
            save_tensor(file,dict(ids=ids,q=q.half().cpu(),d=d.half().cpu()))
        synchronize()
        if rank==0:
            records = []
            for a,b in shards(len(chosen),BATCH):
                file = shard_file(dest/"parts",a,b,"pt")
                part = load_tensor(file)
                if part["ids"]!=chosen[a:b]:
                    raise ValueError("Incomplete reference patch cache")
                records.append(digest_file(file))
            write_json(dest/"complete.json",dict(ids=chosen,parts=records,config=digest_file(dest/"config.json")))


def load_grid(args,split,refs):
    path = directory(args,split)
    meta = read_json(path/"complete.json")
    ids = meta["ids"]
    if meta["config"]!=digest_file(path/"config.json") or set(ids)!=set(refs):
        raise ValueError("Reference grid scope differs from this retriever")
    q,d = [],[]
    for (a,b),sha in zip(shards(len(ids),BATCH),meta["parts"],strict=True):
        file = shard_file(path/"parts",a,b,"pt")
        if digest_file(file)!=sha:
            raise ValueError("Damaged patch grid")
        part = load_tensor(file)
        q.append(part["q"])
        d.append(part["d"])
    return ids,torch.cat(q),torch.cat(d)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=("fashioniq","cirr"),required=True)
    p.add_argument("--split",choices=("train","val","test1"),required=True)
    p.add_argument("--runs",type=Path,default=Path("../CIR_data/runs"))
    p.add_argument("--data-root",type=Path,default=Path("../CIR_data/datasets"))
    p.add_argument("--model-path",type=Path,default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    p.add_argument("--dino-model",type=Path,default=Path("../DINO/dinov3-vitl16-pretrain-lvd1689m"))
    p.add_argument("--clean",action="store_true")
    p.add_argument("--complement",action="store_true",help="Cache remaining gallery images for two-endpoint rotation")
    args=p.parse_args()
    with distributed() as setup,torch.inference_mode():
        run(args,*setup)
