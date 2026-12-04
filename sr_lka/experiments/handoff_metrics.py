"""Collect paper-format metrics from complete validation rankings and official CIRR receipts."""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
from datetime import datetime
from decimal import Decimal, ROUND_HALF_UP
from zoneinfo import ZoneInfo

from tqdm import tqdm

from data import load_split
from metrics import scope_signature, summarize
from runtime import atomic_file, read_json, write_json


def display(value, places=2):
    return format(Decimal(str(value)).quantize(Decimal(1).scaleb(-places),rounding=ROUND_HALF_UP),"f")


def render_document(path, inventory):
    document = path.read_text(encoding="utf-8-sig")
    catalog = document.split("<!-- sources:start -->",1)[1].split("<!-- sources:end -->",1)[0]
    methods = re.findall(r"^\| ([^|]+?) \| `([^`]+)` \|$",catalog,re.MULTILINE)
    if not methods or len({name for name,_ in methods}) != len(methods):
        raise ValueError("Missing or duplicate method rows in handoff")
    all_scores = {**inventory["reported"],**inventory["ranked"]}
    lines = ["分数索引刷新于 "+datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d %H:%M")+"（北京时间）。"
             +f"核对了 {len(inventory['ranked'])} 份完整验证排名、{len(inventory['reported'])} 份同划分的历史指标文件和 "
             +f"{len(inventory['official'])} 份官方 test1 回执。不同入口和消融分别计数，同一方法可能有多份排名。"]
    def table(title, headers):
        lines.extend(["","### "+title,"","| 方法 | "+" | ".join(headers)+" |","|---|"+"---:|"*len(headers)])
    def row(name, values):
        lines.append("| "+name+" | "+" | ".join(values)+" |")
    fkeys = ["Dress 10 / 50","Shirt 10 / 50","Tops & Tees 10 / 50","宏 R@10","宏 R@50","两项均值"]
    ckeys = ["R@1","R@5","R@10","R@50","Rs@1","Rs@2","Rs@3","Avg"]
    metrics = ckeys[:-1] + ["mean(R@5,Rs@1)"]
    table("CIRR 官方 test1 · 4,148 条",ckeys)
    row("COMBINER 论文表 III",["52.60","82.51","90.12","98.17","81.33","93.06","97.23","81.92"])
    labels = {"main/eval/base":"冻结 2B","main/eval/sr_lka":"原始 SR-LKA",
              "sr_lka_tokens":"双层逐词","sr_lka_short_readout":"第三节短指令"}
    for key, receipt in inventory["official"].items():
        label = next((name for part,name in labels.items() if "/"+part+"/" in key),receipt["method_label"])
        row(label,[display(receipt["metrics"][k],3) for k in metrics])
    for ds in ("fashioniq","cirr"):
        is_f = ds=="fashioniq"
        table("FashionIQ val · 6,016 条" if is_f else "CIRR val · 4,181 条",fkeys if is_f else ckeys)
        if is_f:
            row("COMBINER 论文表 II",["57.96 / 79.08","63.64 / 81.84","68.18 / 85.87","63.26","82.27","72.77"])
        for name,template in methods:
            key = template.replace("{库}",ds)
            result = all_scores.get(key)
            if result is None:
                row(name,["—"]*(len(fkeys) if is_f else len(ckeys)))
                continue
            if result["dataset"]!=ds or result["split"]!="val":
                raise ValueError(f"Wrong dataset or split for {key}")
            m = result["metrics"]
            if is_f:
                by = result["categories"]
                numbers = [" / ".join(display(by[c][k]) for k in ("R@10","R@50")) for c in ("dress","shirt","toptee")]
                numbers += [display(m[k]) for k in ("R@10","R@50","mean(R@10,R@50)")]
            else:
                numbers = [display(m[k]) for k in metrics]
            row(name,numbers)
    start,end = "<!-- scores:start -->","<!-- scores:end -->"
    if document.count(start)!=1 or document.count(end)!=1:
        raise ValueError("Expected one machine-maintained score block")
    before,old = document.split(start)
    _,after = old.split(end)
    with atomic_file(path,"w") as out:
        out.write(before+start+"\n\n"+"\n".join(lines)+"\n\n"+end+after)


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
    inventory = dict(validation_scopes=signatures,ranked=ranked,reported=reported,official=official)
    write_json(dest,inventory)
    if args.document is not None:
        render_document(args.document,inventory)
    print(f"{len(ranked)} complete ranking sources; {len(official)} official test receipts; {dest}",flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs",type=Path,default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root",type=Path,default=Path("../CIR_data/datasets"))
    parser.add_argument("--document",type=Path,help="Refresh the score tables inside the maintained Markdown handoff")
    run(parser.parse_args())
