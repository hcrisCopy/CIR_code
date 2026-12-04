"""Blind visual comparison of a stratified sample of the released short readout's top-one misses."""

import argparse
from collections import defaultdict
from pathlib import Path
import random
import textwrap

from PIL import Image, ImageDraw, ImageFont, ImageOps
from tqdm import tqdm

from data import load_split
from metrics import scope_signature, summarize
from runtime import atomic_file, digest_file, read_json, stage_directory, write_json


def stratum(ds, record):
    r = record["global_rank"]
    if ds == "fashioniq":
        return record["category"] + ("_2-10" if r<=10 else "_11-50" if r<=50 else "_51+")
    if record["subset_rank"] > 1:
        return "group_miss"
    return "group_hit_global_2-5" if r<=5 else "group_hit_global_6+"


def sheet(bench, cases, path):
    img = Image.new("RGB",(750,255*len(cases)),"white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype("DejaVuSans.ttf",16)
    for j,(i,q,left,right) in enumerate(cases):
        y = 255*j
        label = f"{i:02d}  {q.caption}"
        lines = textwrap.wrap(label,83)
        draw.multiline_text((6,y+2),"\n".join(lines),font=font,fill="black",spacing=1)
        top = y + 4 + 20*len(lines)
        for col,(role,name) in enumerate(zip(("Ref","A","B"),(q.reference,left,right),strict=True)):
            with Image.open(bench.image_paths[name]) as original:
                thumb = ImageOps.exif_transpose(original).convert("RGB")
                thumb.thumbnail((242, y+231-top),Image.Resampling.LANCZOS)
            img.paste(thumb,(col*250+(250-thumb.width)//2,top))
            draw.text((col*250+8,y+232),role,font=font,fill="black")
    with atomic_file(path,"wb") as file:
        img.save(file,format="JPEG",quality=93)


def run(args):
    for ds in ("fashioniq","cirr"):
        bench = load_split(args.data_root,ds,"val")
        base = args.runs/ds/"sr_lka_short_readout/eval/short_readout/val/all"
        archive = read_json(base/"complete.json")
        records = [r for f in sorted((base/"rankings").glob("*.json")) for r in read_json(f)]
        if ([r["key"] for r in records]!=[q.key for q in bench.queries] or
            archive["scope"]!=scope_signature(bench) or summarize(ds,records)["metrics"]!=archive["metrics"]):
            raise ValueError("Ranking archive and original labeled split disagree")
        population = defaultdict(list)
        for q,r in zip(bench.queries,records,strict=True):
            if r["global_rank"]>1:
                if r["global_top1"] in (q.target,q.reference):
                    raise ValueError("Invalid top-one miss")
                population[stratum(ds,r)].append((q,r))
        rng = random.Random(42)
        count = args.per_cell*(3 if ds=="cirr" else 1)
        selected = [v for key in sorted(population) for v in rng.sample(population[key],count)]
        rng.shuffle(selected)
        dest = args.runs/"_checks/short_error_audit"/ds/f"per-cell-{args.per_cell}"
        cfg = dict(split="val",scope=archive["scope"],source=digest_file(Path(__file__)),seed=42,
                   population={k:len(v) for k,v in population.items()},total=len(records),per_cell=args.per_cell)
        with stage_directory(dest,cfg,args.clean,0):
            key, cases = [], []
            for i,(q,r) in enumerate(selected,1):
                is_a = rng.getrandbits(1)
                a,b = (q.target,r["global_top1"]) if is_a else (r["global_top1"],q.target)
                cases.append((i,q,a,b))
                key.append(dict(case=i,query=q.key,caption=q.caption,reference=q.reference,A=a,B=b,
                                target="A" if is_a else "B",stratum=stratum(ds,r),ranking=r))
            for start in tqdm(range(0,len(cases),3),desc=f"Blind contact sheets {ds}"):
                sheet(bench,cases[start:start+3],dest/f"sheet_{start//3+1:02d}.jpg")
            write_json(dest/"answer_key.json",key)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path,default=Path("../CIR_data/runs"))
    p.add_argument("--data-root",type=Path,default=Path("../CIR_data/datasets"))
    p.add_argument("--per-cell",type=int,default=2)
    p.add_argument("--clean",action="store_true")
    args=p.parse_args()
    if args.per_cell<1:
        p.error("Use at least one case per stratum.")
    run(args)
