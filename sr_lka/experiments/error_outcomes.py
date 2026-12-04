"""Measure shortlist ceilings and paired full-validation changes using the original SR-LKA ranks."""
import argparse
from pathlib import Path

from data import load_split
from metrics import scope_signature, summarize
from runtime import read_json, write_json
from sr_lka.experiments.plot_location_evidence import effects


def report(args,ds):
    bench = load_split(args.data_root,ds,"val")
    root = args.runs/"_checks"
    original = args.runs/ds/"sr_lka_short_readout/eval/short_readout/val/all"
    base = [r for file in sorted((original/"rankings").glob("*.json")) for r in read_json(file)]
    if [r["key"] for r in base]!=[q.key for q in bench.queries] or read_json(original/"complete.json")["scope"]!=scope_signature(bench):
        raise ValueError("Archived rankings do not match the current validation split")
    def ceiling(depth):
        best = [dict(r,global_rank=1,**({"subset_rank":1} if ds=="cirr" else {}))
                if r["global_rank"]<=depth else r for r in base]
        return summarize(ds,best)["metrics"]
    result = dict(n=len(base),base=summarize(ds,base)["metrics"],
                  oracle={d:ceiling(d) for d in (8,16,32,50,64,80,128)},models={})
    if ds=="fashioniq":
        for key,threshold in (("R@10",63.26),("R@50",82.27)):
            result.setdefault("minimum_oracle_depth",{})[key] = next(
                d for d in range(1,max(r["global_rank"] for r in base)+1) if ceiling(d)[key]>threshold)
    for experiment, folder, files in (
        ("clause_dominance",root/"clause_dominance"/ds/"val",("local_clauses","all_clauses","local_mean","local_full")),
        ("part_color",root/"part_color"/ds/"val",("binding","shuffled","independent")),
        ("full_gallery_conditions",root/"full_gallery_conditions"/ds/"val",("clauses","binding","shuffled")),
        ("edit_prior",root/"edit_prior"/ds/"val",("dino","qwen","category","reference")),
        *((p.parent.name,p,("rankings",)) for p in sorted((root/"evidence_order"/ds).glob("*/val")))):
        if not (folder/"summary.json").exists():
            continue
        for f in files:
            rows = read_json(folder/f"{f}.json")
            if [(r["key"],r["category"]) for r in rows]!=[(r["key"],r["category"]) for r in base]:
                raise ValueError("Compared rankings use different rows")
            changes = {}
            cuts = [("global_rank",10),("global_rank",50)] if ds=="fashioniq" else [
                ("global_rank",1),("global_rank",5),("subset_rank",1)]
            for field,cut in cuts:
                changes[f"{field}@{cut}"] = dict(
                    rescued=sum(a[field]>cut>=b[field] for a,b in zip(base,rows,strict=True)),
                    lost=sum(b[field]>cut>=a[field] for a,b in zip(base,rows,strict=True)))
            result["models"][f"{experiment}/{f}"] = dict(metrics=summarize(ds,rows)["metrics"],
                    changes=changes,paired_reference_bootstrap=effects(bench,rows,base))
    out = root/"short_error_audit"/ds/"outcomes.json"
    write_json(out,result)
    print(ds,"ceilings",result["oracle"],"results",list(result["models"]),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path,default=Path("../CIR_data/runs"))
    p.add_argument("--data-root",type=Path,default=Path("../CIR_data/datasets"))
    args=p.parse_args()
    for ds in ("fashioniq","cirr"):
        report(args,ds)
