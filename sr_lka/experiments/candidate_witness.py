"""Blindly compare two natural candidates and test instruction-specific relative evidence."""
import argparse
from pathlib import Path
from textwrap import wrap

from PIL import Image, ImageDraw, ImageFont
import torch
from tqdm import tqdm

from data import load_split
from metrics import scope_signature
from runtime import digest_file, distributed, model_signature, read_json, stage_directory, write_json
from sr_lka.experiments.rival_regions import tile
from sr_lka.experiments.transported_views import original
from sr_lka.platonic.teacher_cache import INSTRUCTION, official_model, score_pairs


QUESTION = ("Compare the two candidate images side by side in the document. Answer yes if the LEFT candidate "
            "better satisfies the requested change and preserves the relevant reference details than the RIGHT "
            "candidate. Answer no if the right candidate is better.")
NEUTRAL = "Choose the candidate which best preserves the visible content of the reference."


def plan(args):
    bank = args.runs/args.dataset/"sr_lka_paired_source_swap/held-192"
    if read_json(bank/"complete.json")["pairs"]!=192:
        raise ValueError("Expected the complete natural competitor study")
    rng = torch.Generator().manual_seed(42)
    order = torch.randperm(189,generator=rng)[:args.samples].tolist()
    cases = []
    for i in order:
        row = read_json(bank/"rows"/f"{i+3:05d}.json")
        j,swap = torch.randint(2,(2,),generator=rng).tolist()
        pair = [row["targets"][j],row["rivals"][j]]
        if swap:
            pair.reverse()
        cases.append(dict(key=row["keys"][j],ref=row["sources"][j],caption=row["captions"][j],
                          pair=pair,target=swap))
    if len({c["ref"] for c in cases})!=len(cases):
        raise ValueError("Reference sampling is not independent")
    return cases


def root(args):
    return args.runs/args.dataset/"sr_lka_candidate_witness"/f"held-{args.samples}"


def render(folder,paths,cases):
    folder.mkdir(parents=True,exist_ok=True)
    font = ImageFont.truetype("DejaVuSans.ttf",15)
    for start in range(0,len(cases),6):
        rows = cases[start:start+6]
        sheet = Image.new("RGB",(976,28+205*len(rows)),"white")
        draw = ImageDraw.Draw(sheet)
        for x,label in ((5,"Reference"),(230,"A"),(455,"B"),(683,"Edit")):
            draw.text((x,4),label,font=font,fill="black")
        for i,c in enumerate(rows):
            y = 28+205*i
            for k,name in enumerate((c["ref"],*c["pair"])):
                image = original(paths[name]).resize((218,195),Image.Resampling.LANCZOS)
                sheet.paste(image,(5+225*k,y))
            draw.multiline_text((683,y+9),"\n".join(wrap(c["caption"],34)),font=font,fill="black",spacing=4)
            draw.text((683,y+158),f"{start+i+1:02d}",font=font,fill="gray")
        sheet.save(folder/f"sheet_{start//6+1}.jpg",quality=93)


def joint(a,b):
    result = Image.new("RGB",(a.width+b.width,a.height),"white")
    result.paste(a,(0,0))
    result.paste(b,(a.width,0))
    return result


def infer(teacher,paths,c,other_edit):
    ref,a,b = [tile(original(paths[k])) for k in (c["ref"],*c["pair"])]
    left,right = joint(a,b),joint(b,a)
    inputs = [(c["caption"],doc,INSTRUCTION) for doc in (a,b)]
    for edit in (c["caption"],NEUTRAL,other_edit):
        inputs.extend((edit,doc,QUESTION) for doc in (left,right))
    pairs = [teacher.format_mm_instruction(edit,ref,None,None,doc,None,instruction=prompt)
             for edit,doc,prompt in inputs]
    logits = score_pairs(teacher,pairs).reshape(4,2)
    return {arm:score.tolist() for arm,score in zip(("independent","paired","no_edit","wrong_edit"),logits,strict=True)}


def run(args,device):
    bench = load_split(args.data_root,args.dataset,"train",show_progress=False)
    cases = plan(args)
    dest = root(args)
    if args.mode=="sheets":
        render(dest/"blind",bench.image_paths,cases)
        return
    cfg = dict(scope=scope_signature(bench),cases=cases,seed=42,question=QUESTION,neutral=NEUTRAL,
               source=digest_file(Path(__file__)),teacher=model_signature(args.teacher_path))
    with stage_directory(dest/"verifier",cfg,args.clean,0):
        teacher = None
        for i,c in enumerate(tqdm(cases,desc="Compare natural candidates in both orders")):
            path = dest/"verifier"/"rows"/f"{i+1:03d}.json"
            if not path.is_file():
                if teacher is None:
                    teacher = official_model(args.teacher_path)
                scores = infer(teacher,bench.image_paths,c,cases[(i+1)%len(cases)]["caption"])
                write_json(path,dict(key=c["key"],scores=scores))
            if read_json(path)["key"]!=c["key"]:
                raise ValueError("Candidate order or query identity changed")
        write_json(dest/"verifier"/"complete.json",dict(count=len(cases)))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=("fashioniq","cirr"),required=True)
    p.add_argument("--mode",choices=("sheets","verify"),required=True)
    p.add_argument("--samples",type=int,default=24)
    p.add_argument("--runs",type=Path,default=Path("../CIR_data/runs"))
    p.add_argument("--data-root",type=Path,default=Path("../CIR_data/datasets"))
    p.add_argument("--teacher-path",type=Path,default=Path("../Qwen/Qwen3-VL-Reranker-2B"))
    p.add_argument("--clean",action="store_true")
    args=p.parse_args()
    if not 2<=args.samples<=189:
        p.error("Choose 2 to 189 untouched reference pairs")
    with distributed() as (_,world,device),torch.inference_mode():
        if world!=1:
            p.error("Use one GPU per dataset")
        run(args,device)
