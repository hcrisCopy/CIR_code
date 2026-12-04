"""Exchange the mean and centered RGB field of blindly localized competing parts."""
import argparse
from pathlib import Path
import runpy

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from tqdm import tqdm

from runtime import digest_file, distributed, model_signature, read_json, stage_directory, write_json
from sr_lka.experiments.candidate_witness import plan, root
from sr_lka.experiments.target_description import load_image
from sr_lka.experiments.witness_transport import describe
from sr_lka.platonic.train_moment_rotation import prepare


ARMS = ("original", "mean", "texture", "whole", "shifted")


def cut(image, box):
    x0,y0,x1,y1 = [round(v*s/100) for v,s in zip(box,image.size*2,strict=True)]
    if not (0 <= x0 < x1 <= image.width and 0 <= y0 < y1 <= image.height):
        raise ValueError("Invalid reviewed box")
    return (x0,y0,x1,y1)


def shifted(box,size):
    # Translate the box to the opposite side without changing area or aspect.
    x0,y0,x1,y1 = box
    return (size[0]-x1,size[1]-y1,size[0]-x0,size[1]-y0)


def exchanged(base,other,box,donor,arm):
    if arm == "original":
        return base,0.
    if arm == "shifted":
        box = shifted(box,base.size)
        donor = shifted(donor,other.size)
    raw = np.asarray(base.crop(box),dtype=np.float32)
    other_crop = other.crop(donor).resize((raw.shape[1],raw.shape[0]),Image.Resampling.BILINEAR)
    supplied = np.asarray(other_crop,dtype=np.float32)
    delta = supplied.mean((0,1))-raw.mean((0,1))
    if arm == "mean":
        rgb = raw + delta
    elif arm == "texture":
        rgb = supplied - delta
    else:
        rgb = supplied
    clipped = np.mean((rgb < 0) | (rgb > 255))
    result = base.copy()
    result.paste(Image.fromarray(rgb.round().clip(0,255).astype(np.uint8)),box)
    return result,float(clipped)


def run(args,device):
    data,task,_,_,_ = prepare(args,device)
    rows = {x.key:i for i,x in enumerate(data.bench.queries)}
    ids = {name:i for i,name in enumerate(data.names)}
    cases = plan(args)
    review = root(args)/"blind_review.json"
    labels = read_json(review)
    dest = root(args)/"attribute_exchange"
    script = args.model_path/"scripts/qwen3_vl_embedding.py"
    cfg = dict(source=digest_file(Path(__file__)),review=digest_file(review),cases=cases,
               model=model_signature(args.model_path),wrapper=digest_file(script))
    with stage_directory(dest,cfg,args.clean,0):
        model = None
        records = []
        for i,(c,label) in enumerate(tqdm(zip(cases,labels,strict=True),total=len(cases),desc="Exchange visible attributes")):
            if label["id"] != i+1:
                raise ValueError("Review order changed")
            if label["a"] is None and label["b"] is None:
                continue
            path = dest/"rows"/f"{i+1:03d}.json"
            if not path.is_file():
                if model is None:
                    cls = runpy.run_path(str(script))["Qwen3VLEmbedder"]
                    model = cls(str(args.model_path),dtype=torch.bfloat16,attn_implementation="sdpa",local_files_only=True)
                images = [load_image(data.bench.image_paths[n]) for n in c["pair"]]
                boxes = [cut(im,label[side]) for im,side in zip(images,("a","b"),strict=True)]
                native = data.gallery[0][[ids[n] for n in c["pair"]]]
                probe = torch.stack([task[rows[c["key"]]], task[rows[cases[(i+1)%len(cases)]["key"]]],
                                     data.gallery[0][ids[c["ref"]]]])
                obs = {}
                for arm in ARMS:
                    parts = [exchanged(images[j],images[1-j],boxes[j],boxes[1-j],arm) for j in range(2)]
                    v = F.normalize(model.process([dict(image=im) for im,_ in parts]).float(),dim=1)
                    if arm == "original" and (v*native).sum(1).min() < .995:
                        raise ValueError("Original view does not reproduce the native gallery")
                    obs[arm] = dict(gap=(probe @ (v[0]-v[1])).tolist(),clipped=[x for _,x in parts])
                write_json(path,dict(key=c["key"],choice=label["choice"],target=c["target"],arms=obs))
            rec = read_json(path)
            if rec["key"] != c["key"]:
                raise ValueError("Resumed pair identity changed")
            records.append(rec)
        report = {}
        for label_type in ("review","benchmark"):
            subset = [r for r in records if label_type=="benchmark" or r["choice"] in ("A","B")]
            sign = torch.tensor([1 if (r["choice"]=="A" if label_type=="review" else r["target"]==0) else -1
                                 for r in subset])[:,None]
            stats = {}
            before = torch.tensor([r["arms"]["original"]["gap"] for r in subset])*sign
            for arm in ARMS:
                after = torch.tensor([r["arms"][arm]["gap"] for r in subset])*sign
                loss = before-after
                wrong = before[:,1:]-after[:,1:]
                stats[arm] = dict(preference=describe(((after[:,0].sign()+1)/2).tolist()),
                                  margin_removed=describe(loss[:,0].tolist()),
                                  extra_vs_wrong_query=describe((loss[:,0]-wrong[:,0]).tolist()),
                                  extra_vs_source=describe((loss[:,0]-wrong[:,1]).tolist()))
            aligned = torch.tensor([r["arms"]["whole"]["gap"][0] for r in subset])
            wrong_site = torch.tensor([r["arms"]["shifted"]["gap"][0] for r in subset])
            stats["extra_margin_removed_at_marked_site"] = describe(((wrong_site-aligned)*sign[:,0]).tolist())
            report[label_type] = stats
        write_json(dest/"complete.json",report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",required=True,choices=("fashioniq","cirr"))
    p.add_argument("--samples",type=int,default=24)
    p.add_argument("--runs",type=Path,default=Path("../CIR_data/runs"))
    p.add_argument("--data-root",type=Path,default=Path("../CIR_data/datasets"))
    p.add_argument("--model-path",type=Path,default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    p.add_argument("--clean",action="store_true")
    p.set_defaults(split="train")
    args = p.parse_args()
    with distributed() as (_,world,device), torch.inference_mode():
        if world != 1:
            p.error("Use one GPU per dataset")
        run(args,device)
