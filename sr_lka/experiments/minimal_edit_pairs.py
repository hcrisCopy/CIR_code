"""Eight inspected validation mistakes with one contrasting request each. Diagnostic only."""
import argparse
from pathlib import Path

from PIL import Image
import torch

from data import load_split
from runtime import digest_file, distributed, read_json, stage_directory, write_json
from sr_lka.experiments.evidence_order import PROMPT
from sr_lka.experiments.rival_regions import SIDE, tile
from sr_lka.platonic.teacher_cache import official_model, score_pairs


# The alternative requests describe the visible original top-one rival. Boxes are manually specified
# normalized regions for candidates A and B in the blind audit; they never enter training or retrieval.
CASES = {
    "fashioniq": {
        "toptee/1107": ("wider straps","thin straps",[(.21,.02,.8,.48),(.19,.03,.83,.48)]),
        "toptee/83": ("white shiny","white and sheer",[(.12,.13,.87,.88),(.13,.13,.87,.88)]),
        "shirt/1969": ("orange and blue graphics","red and white graphics",[(.13,.13,.85,.80),(.18,.19,.85,.77)]),
        "shirt/362": ("not for sale","regenerate and carry on",[(.14,.12,.87,.76),(.14,.12,.88,.76)]),
    },
    "cirr": {
        "29347": ("a green vest","a green short-sleeved T-shirt",[(.22,.29,.42,.72),(.24,.21,.62,.76)]),
        "13121": ("three tom and jerry","two tom and jerry",[(0.,0.,1.,1.),(0.,0.,1.,1.)]),
        "36808": ("beak higher","beak pointing downward",[(.02,.08,.64,.65),(.43,.02,.98,.74)]),
        "13514": ("in turquoise","in dark blue",[(.04,.58,.95,.98),(.06,.45,.96,.97)]),
    }}


def run(args):
    bench = load_split(args.data_root,args.dataset,"val")
    source = args.runs/"_checks/short_error_audit"/args.dataset/"per-cell-2/answer_key.json"
    audit = {r["query"]:r for r in read_json(source)}
    model = official_model(args.teacher_path)
    directory = args.runs/"_checks/minimal_edit_pairs"/args.dataset
    cfg = dict(source=digest_file(Path(__file__)),audit=digest_file(source),model=str(args.teacher_path))
    with stage_directory(directory,cfg,args.clean,0):
        result = []
        for key,(old,new,boxes) in CASES[args.dataset].items():
            case = audit[key]
            text = case["caption"]
            if text.count(old)!=1:
                raise ValueError(f"Ambiguous or missing edit in {key}")
            rival_text = text.replace(old,new)
            with Image.open(bench.image_paths[case["reference"]]) as raw:
                ref = tile(raw.convert("RGB"))
            docs = []
            for name,box in zip((case["A"],case["B"]),boxes,strict=True):
                with Image.open(bench.image_paths[name]) as raw:
                    img = raw.convert("RGB")
                local = tile(img.crop(tuple(round(v*s) for v,s in zip(box,img.size*2))))
                full = tile(img)
                for zoom in (full,local):
                    canvas = Image.new("RGB",(2*SIDE,SIDE))
                    canvas.paste(full,(0,0))
                    canvas.paste(zoom,(SIDE,0))
                    docs.append(canvas)
            inputs = [model.format_mm_instruction(s,ref,None,None,doc,None,instruction=PROMPT)
                      for s in (text,rival_text) for doc in docs]
            logits = score_pairs(model,inputs).reshape(2,2,2)
            tgt = ("A","B").index(case["target"])
            gap = logits[:,tgt]-logits[:,1-tgt]
            entry = dict(key=key,original=text,alternative=rival_text,target=case["target"],scores=logits.tolist())
            for j,mode in enumerate(("whole","inspected_crop")):
                orig,swap = gap[:,j].tolist()
                entry[mode] = dict(original_margin=orig,opposite_margin=swap,interaction=orig-swap,
                                   both_correct=orig>0 and swap<0)
            result.append(entry)
        write_json(directory/"results.json",result)
        print(args.dataset,[(r["key"],r["whole"]["both_correct"],r["inspected_crop"]["both_correct"])
                            for r in result],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",required=True,choices=("fashioniq","cirr"))
    p.add_argument("--data-root",type=Path,default=Path("../CIR_data/datasets"))
    p.add_argument("--runs",type=Path,default=Path("../CIR_data/runs"))
    p.add_argument("--teacher-path",type=Path,default=Path("../Qwen/Qwen3-VL-Reranker-2B"))
    p.add_argument("--clean",action="store_true")
    args=p.parse_args()
    with distributed() as (_,world,_),torch.inference_mode():
        if world!=1:
            p.error("Use one GPU per dataset")
        run(args)
