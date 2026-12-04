"""Render the first six presampled training queries without selecting cases by score or target rank."""
import argparse
from pathlib import Path
from textwrap import wrap

from PIL import Image, ImageDraw, ImageOps

from data import load_split
from runtime import read_json
from sr_lka.experiments.transported_views import WINDOW, original


def marked(path,xy):
    im=original(path)
    x,y=xy
    bounds=[round(v*s/7) for v,s in zip((x,y,x+WINDOW,y+WINDOW),im.size*2)]
    ImageDraw.Draw(im).rectangle(bounds,outline="yellow",width=max(2,round(im.width/85)))
    return ImageOps.contain(im,(145,110),method=Image.Resampling.LANCZOS)


def source_swap_preview(args):
    base=args.runs/args.dataset/"sr_lka_paired_source_swap"/f"held-{args.samples}"
    paths=load_split(args.data_root,args.dataset,"train",show_progress=False).image_paths
    cases=[read_json(base/"rows"/f"{i:05d}.json") for i in range(3)]
    result=Image.new("RGB",(900,6*145+25),"white")
    draw=ImageDraw.Draw(result)
    for col,label in enumerate(("Reference","Annotated target","Top unannotated competitor","Edit")):
        draw.text((col*185+5,5),label,fill="black")
    for i,c in enumerate(cases):
        for j in range(2):
            y=25+(2*i+j)*145
            for k,field in enumerate(("sources","targets","rivals")):
                image=ImageOps.contain(original(paths[c[field][j]]),(180,138),method=Image.Resampling.LANCZOS)
                result.paste(image,(k*185+(180-image.width)//2,y))
            draw.multiline_text((560,y+5),"\n".join(wrap(c["captions"][j],49)),fill="black",spacing=4)
            draw.text((560,y+104),f'{c["keys"][j]}   target minus competitor {c["native_vs_natural"][j]:+.3f}',fill="gray")
    result.save(base/"first_three_pairs.jpg",quality=93)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",required=True,choices=("fashioniq","cirr"))
    p.add_argument("--samples",type=int,default=64)
    p.add_argument("--depth",type=int,default=64)
    p.add_argument("--source-swap",action="store_true",help="Render six queries from the paired source-swap study")
    p.add_argument("--runs",type=Path,default=Path("../CIR_data/runs"))
    p.add_argument("--data-root",type=Path,default=Path("../CIR_data/datasets"))
    args=p.parse_args()
    if args.source_swap:
        source_swap_preview(args)
        raise SystemExit(0)
    base=args.runs/args.dataset/"sr_lka_transported_views"/f"held-{args.samples}-top{args.depth}"
    cases=read_json(base/"plan.json")[:6]
    paths=load_split(args.data_root,args.dataset,"train",show_progress=False).image_paths
    result=Image.new("RGB",(720,124*len(cases)+24),"white")
    draw=ImageDraw.Draw(result)
    draw.text((7,4),"Reference                    Candidate 1                   Candidate 2                      Edit",fill="black")
    for i,c in enumerate(cases):
        y=24+i*124
        for k,(name,xy) in enumerate(zip([c["ref"],*c["names"][:2]],[c["source_box"],*c["boxes"][:2]],strict=True)):
            im=marked(paths[name],xy)
            result.paste(im,(k*151+(147-im.width)//2,y))
        draw.multiline_text((456,y+5),"\n".join(wrap(c["caption"],39)),fill="black",spacing=4)
        draw.text((456,y+90),str(c["key"]),fill="gray")
    result.save(base/"first_six.jpg",quality=92)
