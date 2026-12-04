"""Collect paper-format metrics from complete validation rankings and official CIRR receipts."""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import re

from tqdm import tqdm

from data import load_split
from metrics import scope_signature, summarize
from runtime import read_json, write_json


def rank_lists(value, key=""):
    if isinstance(value,list):
        if value and isinstance(value[0],dict) and {"key","category","global_rank"} <= value[0].keys():
            yield key,value
    elif isinstance(value,dict):
        for name,child in value.items():
            yield from rank_lists(child,(key+"."+name).strip("."))


def collect(roots, runs, scopes):
    results = {}
    skip = {"raw","train","test1","features","cache","images","crops","figures","logs","checkpoints",
            "__pycache__","archive","handoff","gallery","queries","val_statistics","train-gallery","val-gallery"}
    def add(path, branch, rows):
        dataset = "cirr" if rows[0]["category"]=="cirr" else "fashioniq"
        refs = scopes[dataset]
        if len(rows)!=len(refs) or {r["key"] for r in rows}!=refs.keys():
            return
        if any(r["category"]!=refs[r["key"]][0] or not 1<=r["global_rank"]<=refs[r["key"]][1] or
               (dataset=="cirr" and not 1<=r["subset_rank"]<=refs[r["key"]][2]) for r in rows):
            raise ValueError(f"Invalid complete validation ranking at {path}")
        fingerprint = hashlib.sha256()
        for r in sorted(rows,key=lambda item:item["key"]):
            fingerprint.update(json.dumps([r["key"],r["global_rank"],r.get("subset_rank")]).encode())
        source = str(path.relative_to(runs))+("#"+branch if branch else "")
        results[source] = dict(dataset=dataset, split="val", **summarize(dataset,rows), rank_sha256=fingerprint.hexdigest())
    for root in tqdm(roots,desc="Audit completed validation ranks"):
        for folder,dirs,files in os.walk(root):
            path = Path(folder)
            dirs[:] = [d for d in dirs if d not in skip and not d.startswith(".") and
                       not (d.startswith(("train-","held-","first-","paired-fit-","pixels-")))]
            groups = defaultdict(list)
            for name in sorted(files):
                if not name.endswith(".json") or name in {"config.json","summary.json","complete.json","metrics.json"}:
                    continue
                item = path/name
                with item.open("rb") as stream:
                    prefix = stream.read(4096)
                if b'"global_rank"' not in prefix or b'"category"' not in prefix:
                    continue
                for branch,rows in rank_lists(read_json(item)):
                    if re.fullmatch(r"(?:(?:dress|shirt|toptee|cirr)[-_])?\d+(?:[-_]\d+)?\.json",name):
                        groups[branch].extend(rows)
                    else:
                        add(item,branch,rows)
            for branch,rows in groups.items():
                if rows:
                    add(path,branch,rows)
    return results


def archived_reports(runs, signatures):
    found = {}
    for ds, scope in signatures.items():
        for path in sorted((runs/"archive/math_1203"/ds).glob("*/eval/*/val/all/metrics.json")):
            item = read_json(path)
            if item.get("dataset")!=ds or item.get("split")!="val" or item.get("scope_sha256")!=scope or item.get("partial"):
                continue
            found[str(path.relative_to(runs))] = dict(dataset=ds, split="val", queries=item["queries"],
                metrics=item["metrics"], categories=item.get("categories",{}), method=item.get("method_label"))
    return found


def run(args):
    runs = args.runs
    scopes, signatures = {}, {}
    for ds in ("fashioniq","cirr"):
        bench = load_split(args.data_root,ds,"val",show_progress=False)
        scopes[ds] = {r.key:(r.category,len(bench.galleries[r.category])-1,len(r.group)-1 if ds=="cirr" else 0)
                      for r in bench.queries}
        signatures[ds] = scope_signature(bench)
    roots = [d for group in ("fashioniq","cirr","_checks") for d in sorted((runs/group).iterdir())
             if d.is_dir() and not d.name.startswith(".") and d.name!="handoff"]
    ranked = collect(roots,runs,scopes)
    official = {}
    for path in sorted((runs/"cirr").glob("*/eval/*/test1/all/official_metrics.json")):
        receipt = read_json(path)
        if receipt.get("dataset")=="cirr" and receipt.get("split")=="test1" and receipt.get("queries")==4148 and not receipt.get("partial"):
            official[str(path.relative_to(runs))] = receipt
    dest = runs/"_checks/handoff/verified_metrics.json"
    reported = archived_reports(runs,signatures)
    write_json(dest,dict(validation_scopes=signatures,ranked=ranked,reported=reported,official=official))
    print(f"{len(ranked)} complete ranking sources; {len(official)} official test receipts; {dest}",flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs",type=Path,default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root",type=Path,default=Path("../CIR_data/datasets"))
    run(parser.parse_args())
