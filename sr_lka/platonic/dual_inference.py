"""Publish the fitted dual readout and replay identical labeled or blind retrieval."""

import argparse
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm

from data import load_split
from evaluate import evaluate, write_results
from gallery_cache import shard_file, shards
from metrics import PROTOCOL, normalized_features, rank_query, scope_signature, summarize
from report import CIRR_COUNTS
from runtime import (atomic_file, digest_file, distributed, inputs_signature, model_signature, read_json,
                     stage_directory, synchronize, write_json)
from sr_lka.features import load_tensor
from sr_lka.platonic import dual_readout, extract, target_intent, task_edit_tokens
from sr_lka.platonic.assignment_inference import prepare_native, verified_test_exports
from sr_lka.platonic.raw_verify import official_gallery, query_cache
from sr_lka.platonic.target_intent import PROMPT, cache_dir, read_vectors
from sr_lka.platonic.task_edit_head import token_path
from sr_lka.platonic.transfer import dino_cache, load_dino, native_stage


VAL_ROWS = {"fashioniq": 6016, "cirr": CIRR_COUNTS["val"]}


def run_root(args, dataset):
    return args.runs / dataset / "sr_lka_dual_readout"


def historical_terminals(args):
    # Optional provenance shipped with the weights. A clean deployment can always encode test inputs independently.
    records = {}
    for dataset,n in VAL_ROWS.items():
        d = args.runs/"../assets/qwen/edit_tokens"/dataset/"val"
        if not (d/"complete.json").is_file() or not (d/"config.json").is_file():
            continue
        receipt, cfg = read_json(d/"complete.json"), read_json(d/"config.json")
        check = receipt["terminal_check"]
        if (receipt["queries"] == n and receipt["config_sha256"] == digest_file(d/"config.json")
                and check["published_rows"] == n and check["source"] == "val" and check["max_abs"] == 0
                and check["exact_rows"] == n):
            fields = ("wrapper","source","microbatch","model","projection_sha256","prompt")
            records[dataset] = dict(rows=n, exact_rows=n, receipt=digest_file(d/"complete.json"),
                                    encoder={k:cfg[k] for k in fields})
    return records


def package(args, rank):
    task = args.runs / "_checks/platonic_task_edit_head" / args.dataset
    fused = args.runs / "_checks/platonic_dual_readout" / args.dataset
    dest = run_root(args, args.dataset) / "train/sr_lka"
    sources = {"adapter.pt": native_stage(args) / "adapter.pt", "gallery.pt": task / "gallery.pt",
               "full_fit/head.pt": task / "full_fit/head.pt", "calibration.json": task / "calibration.json"}
    if rank == 0 and not (dest / "complete.json").is_file():
        model, trained, mix = (read_json(p) for p in (fused/"config.json", task/"config.json", fused/"calibration.json"))
        checksums = {name: digest_file(path) for name, path in sources.items()}
        scales = read_json(sources["calibration.json"])
        if (model["dataset"] != args.dataset or model["protocol"] != PROTOCOL or trained["train_limit"] != 0
                or model["source"] != digest_file(Path(dual_readout.__file__))
                or checksums["adapter.pt"] != model["native"] or model["native"] != trained["native"]
                or any(checksums[n] != model["task"][n] for n in sources if n != "adapter.pt")
                or mix["task_scales"] != {k: scales[k] for k in ("qwen","location")}
                or mix["task_weight"] not in dual_readout.GRID):
            raise ValueError("The training heads or calibration no longer match the published dual readout")
        dino = read_json(dino_cache(args,"train").parent/"config.json")
        training = read_json(token_path(args,"train")/"config.json")
        metadata = dict(dataset=args.dataset, protocol=PROTOCOL, task_weight=mix["task_weight"],
                        task_scales=mix["task_scales"], train_rows=mix["train_rows"], instruction=PROMPT,
                        projection=load_tensor(sources["gallery.pt"])["projection"], files=checksums,
                        qwen_model=read_json(native_stage(args)/"config.json")["base_model"],
                        dino={k:dino[k] for k in ("model","batch_size","source","precision","packages")},
                        task_microbatch=training["microbatch"], native_microbatch=args.native_batch,
                        terminal_evidence=historical_terminals(args),
                        scoring_code=model["source"], calibration_source=digest_file(fused/"calibration.json"))
        for name, path in sources.items():
            with path.open("rb") as src, atomic_file(dest/name,"wb") as out:
                shutil.copyfileobj(src,out)
        write_json(dest/"manifest.json",metadata)
        write_json(dest/"complete.json",dict(manifest_sha256=digest_file(dest/"manifest.json")))
    synchronize()
    manifest = read_json(dest/"manifest.json")
    if (read_json(dest/"complete.json") != dict(manifest_sha256=digest_file(dest/"manifest.json"))
            or manifest["protocol"] != PROTOCOL or manifest["dataset"] != args.dataset
            or manifest["scoring_code"] != digest_file(Path(dual_readout.__file__))
            or set(manifest["files"]) != set(sources)
            or any(digest_file(dest/k) != v for k,v in manifest["files"].items())):
        raise ValueError(f"Deployment weights or manifest changed: {dest}")
    return dest, manifest


def terminal_evidence(args, bench, native, manifest, rank, world, device):
    directory = token_path(args, args.split)
    root = cache_dir(args,bench.split)
    independent = SimpleNamespace(**(vars(args) | dict(split=[args.split],batch_size=manifest["task_microbatch"],
                                                        train_references=2048,clean=False)))
    if bench.split == "val" and not (root/"complete.json").is_file():
        target_intent.cache(independent,rank,world,device)
    if not (directory/"complete.json").is_file():
        if not (root/"config.json").is_file():
            target_intent.cache(independent,rank,world,device)
        opts = SimpleNamespace(**(vars(args) | dict(split=[args.split], limit=0, batch_size=None, clean=False)))
        task_edit_tokens.run(opts,rank,world,device)
    cfg = read_json(directory/"config.json")
    wrapper = digest_file(args.model_path/"scripts/qwen3_vl_embedding.py")
    if (cfg["dataset"] != bench.dataset or cfg["split"] != bench.split or cfg["limit"]
            or cfg["scope"] != scope_signature(bench) or cfg["queries"] != len(bench.queries)
            or cfg["model"] != native["base_model"] or cfg["wrapper"] != wrapper
            or cfg["inputs"] != inputs_signature(args,bench)):
        raise ValueError("Task tokens belong to different model inputs or rows")
    keys = [q.key for q in bench.queries]
    tokens = task_edit_tokens.load_task_edit_tokens(directory,keys,device)
    report = dict(tokens=digest_file(directory/"complete.json"))
    audits = manifest["terminal_evidence"]
    adequate = set(audits)==set(VAL_ROWS) and all(
        record["exact_rows"] == VAL_ROWS[ds] and all(cfg[k]==v for k,v in record["encoder"].items())
        for ds,record in audits.items())
    stamp = read_json(directory/"complete.json")["terminal_check"]
    witness = stamp.get("standalone",{})
    tested = (stamp.get("standalone_rows",0) == min(cfg["microbatch"],len(keys))
              and witness.get("rows",0)==stamp.get("standalone_rows")
              and witness.get("min_cosine",0)>=task_edit_tokens.MIN_COSINE
              and witness.get("max_abs",1)<=task_edit_tokens.MAX_ABS)
    if bench.split=="test1" and not (root/"complete.json").is_file() and not (adequate and tested):
        target_intent.cache(independent,rank,world,device)
    if bench.split == "val" or (root/"complete.json").is_file():
        source = read_json(root/"config.json")
        if (source["model"] != cfg["model"] or source["official_wrapper"] != wrapper or source["prompt"] != PROMPT
                or source["scope"] != cfg["scope"] or source["inputs"] != cfg["inputs"]
                or source["selection"] != "all" or source["batch"] != cfg["microbatch"]):
            raise ValueError("The independent task-terminal archive differs from the original input")
        task = read_vectors(root,bench,list(range(len(keys)))).to(device)
        report.update(source="independent target_intent", archive=digest_file(root/"complete.json"),
                      compared=len(keys), **task_edit_tokens.audit(tokens.terminal,task))
        return tokens,task,report
    report.update(source="same-forward task terminal", exact_validation={
        ds: {k:r[k] for k in ("rows","exact_rows","receipt")} for ds,r in audits.items()}, test_witness=witness)
    return tokens,tokens.terminal,report


def native_queries(args, bench, formal, cfg, weights, rank, world, device):
    cached = args.runs/"../assets/qwen/native_queries"/args.dataset/"queries"
    if bench.split == "val" and (cached/"config.json").is_file() and (
            read_json(cached/"config.json")["adapter"] != cfg["adapter_sha256"]):
        cached = run_root(args,args.dataset)/"cache/val/native_queries"
    if bench.split == "test1":
        directory = args.runs/args.dataset/"sr_lka_edit_assignment/eval/sr_lka/test1/all"
        shared = directory/"query_features"
        if (directory/"complete.json").is_file() and (directory/"config.json").is_file():
            identity = read_json(directory/"config.json")
            if (identity["official"] != digest_file(formal/"config.json") or identity["query_source"] != "raw images"
                    or identity["scope"] != scope_signature(bench) or identity["split"] != "test1"):
                raise ValueError("The existing assignment query archive has different native inputs")
            if all(shard_file(shared,a,b,"pt").is_file() for a,b in shards(len(bench.queries),cfg["batch_size"])):
                return shared, dict(source="original image features in edit-assignment shards",
                                    config=digest_file(directory/"config.json"))
        cached = run_root(args,args.dataset)/"cache/test1/native_queries"
    query_cache(args,bench,cfg,weights/"adapter.pt",cached,rank,world,device)
    return cached, dict(source="raw image native query cache", config=digest_file(cached/"config.json"))


def score(bench, dest, native_dir, native_gallery, task, task_gallery, weight, batch, formal, released, rank, world):
    # Preserve both FP32 matrix multiplies, per-row normalization, category order and exact-tie policy.
    pos = {n:i for i,n in enumerate(bench.image_paths)}
    galleries, index = {}, {}
    for c,names in bench.galleries.items():
        ix = [pos[n] for n in names]
        galleries[c] = normalized_features(native_gallery[ix]), normalized_features(task_gallery[ix])
        index[c] = {n:i for i,n in enumerate(names)}
    for a,b in tqdm(list(shards(len(task),batch,rank,world)),disable=rank!=0,desc="Rank complete original gallery"):
        out = shard_file(dest/"rankings",a,b,"json")
        if out.exists():
            continue
        rows = bench.queries[a:b]
        part = load_tensor(shard_file(native_dir,a,b,"pt"))
        if (part["ids"] != [q.key for q in rows] or part["features"].shape != (b-a,native_gallery.size(1))
                or part["features"][:,-1].ne(0).any()):
            raise ValueError(f"Native query feature identity changed at {a}:{b}")
        nq,tq = normalized_features(part["features"]),normalized_features(task[a:b])
        published = read_json(shard_file(formal/"rankings",a,b,"json"))
        reference = read_json(shard_file(released/"rankings",a,b,"json")) if bench.split=="val" and released is not None else None
        results = [None]*len(rows)
        for c in dict.fromkeys(q.category for q in rows):
            ixs = [i for i,q in enumerate(rows) if q.category==c]
            s,t = nq[ixs] @ galleries[c][0].T, tq[ixs] @ galleries[c][1].T
            fused = s if weight==0 else t if weight==1 else np.float32(1-weight)*s + np.float32(weight)*t
            for j,i in enumerate(ixs):
                def ranking(v):
                    return rank_query(rows[i],bench.galleries[c],v,index[c])
                results[i] = ranking(fused[j])
                if ranking(s[j]) != published[i] or (reference is not None and
                        (ranking(t[j]) != reference["task"][i] or results[i] != reference["fused"][i])):
                    raise ValueError(f"Published per-query output differs at {rows[i].key}")
        write_json(out,results)
    synchronize()


def native_inputs(args, bench, weights, manifest, rank, world, device):
    native = native_stage(args)
    if (native/"adapter.pt").is_file() and digest_file(native/"adapter.pt") == manifest["files"]["adapter.pt"]:
        result = prepare_native(args,bench,native,rank,world,device)
    else:
        # A deployment with only the portable checkpoint uses the same official evaluator and microbatch size.
        formal = run_root(args,args.dataset)/"eval/sr_lka"/args.split/"all"
        options = SimpleNamespace(dataset=args.dataset, data_root=args.data_root, model_path=args.model_path,
                                  output_root=args.runs, run="sr_lka_dual_readout", limit=0, clean=False,
                                  mode="sr_lka", split=args.split, batch_size=manifest["native_microbatch"],
                                  combiner_metrics=None, clean_gallery=False)
        evaluate(options,rank,world,device)
        result = formal,read_json(formal/"config.json"),read_json(formal/"report_context.json")
    formal,cfg,context = result
    if (cfg["base_model"] != manifest["qwen_model"] or cfg["adapter_sha256"] != manifest["files"]["adapter.pt"]
            or context["partial"] or context["scope_sha256"] != scope_signature(bench)):
        raise ValueError("The native evaluator must use the exact packaged model and complete input split")
    queries, source = native_queries(args,bench,formal,cfg,weights,rank,world,device)
    width = load_tensor(weights/"adapter.pt")["model_args"]["rank"]
    image = official_gallery(bench,formal.parent/"gallery_cache",cfg,2048+width+1)
    return formal,cfg,context,queries,source,image


def dino_images(args, bench, images, settings, rank, world, device):
    cache = dino_cache(args,bench.split)
    if not (cache.parent/"complete.json").is_file():
        from transformers import AutoImageProcessor, AutoModel
        checkpoint = model_signature(args.dino_model) if rank==0 else None
        if rank==0 and checkpoint != settings["model"]:
            raise ValueError("Supplied DINO weights differ from the packaged training configuration")
        processor = AutoImageProcessor.from_pretrained(args.dino_model,local_files_only=True,use_fast=True)
        model = AutoModel.from_pretrained(args.dino_model,local_files_only=True,dtype=torch.float32,
                                         attn_implementation="sdpa").to(device).eval()
        opts = SimpleNamespace(dataset=args.dataset,data_root=args.data_root,output_root=cache.parents[2],
                               batch_size=settings["batch_size"],workers=args.workers,limit_images=0,clean=False)
        extract.extract(opts,bench.split,rank,world,device,checkpoint,processor,model)
        del model
    cfg = read_json(cache.parent/"config.json")
    if any(cfg[k]!=v for k,v in settings.items()):
        raise ValueError("DINO model, preprocessing, precision or microbatch differs from training")
    stub = SimpleNamespace(bench=bench,names=list(bench.image_paths),images=images)
    return load_dino(args,bench.split,stub,trained_config=settings)


@torch.inference_mode()
def run(args, rank, world, device):
    if args.weights_only and not (run_root(args,args.dataset)/"train/sr_lka/complete.json").is_file():
        raise FileNotFoundError("Install the complete dataset-specific dual-readout weight package first")
    weights, manifest = package(args,rank)
    if args.pack_only:
        if rank==0:
            print("Deployment weights:",weights,flush=True)
        return
    bench = load_split(args.data_root,args.dataset,args.split)
    formal,cfg,context,cached,query_source,gallery = native_inputs(args,bench,weights,manifest,rank,world,device)
    tokens,task,certificate = terminal_evidence(args,bench,cfg,manifest,rank,world,device)
    x = gallery[:,:2048]
    images = F.normalize(x.to(device),dim=1)
    names = {n:i for i,n in enumerate(bench.image_paths)}
    refs = torch.tensor([names[q.reference] for q in bench.queries],device=device)
    visual = dino_images(args,bench,images,manifest["dino"],rank,world,device)
    data = SimpleNamespace(gallery=(images,visual),refs=refs)
    queries,task_gallery = dual_readout.task_vectors(weights,data,task,tokens,torch.arange(len(refs),device=device),
                                                     torch.arange(manifest["train_rows"]),"full_fit")
    if all(v==0 for v in manifest["task_scales"].values()):
        task_gallery = x
    original = run_root(args,args.dataset)/"eval/dual_readout"/args.split/"all"
    dest = original
    released = args.runs/"_checks/platonic_dual_readout"/args.dataset
    setup = dict(dataset=bench.dataset,split=bench.split,mode="dual_readout",protocol=PROTOCOL,
                 scope=scope_signature(bench),native=digest_file(formal/"config.json"),native_queries=query_source,
                 weights=digest_file(weights/"manifest.json"),task=certificate,
                 dino=digest_file(dino_cache(args,bench.split).parent/"complete.json"),code=digest_file(Path(__file__)))
    if args.weights_only:
        dest = original.with_name("from_weights")
        released = None
    elif (original/"config.json").is_file() and read_json(original/"config.json")["code"] != setup["code"]:
        # Keep previously certified rankings and their real source signature untouched.
        dest = original.with_name("replay")
    if bench.split=="val" and released is not None:
        setup["published"]=digest_file(released/"summary.json")
        baseline = read_json(released/"summary.json")
        if (baseline["queries"] != VAL_ROWS[bench.dataset] or len(refs)!=baseline["queries"]
                or baseline["scope"]!=setup["scope"] or baseline["task_weight"]!=manifest["task_weight"]
                or not baseline["native_parity"] or not baseline["task_parity"]):
            raise ValueError("Expected full published validation on the same protocol and trained fusion weight")
    with stage_directory(dest,setup,args.clean,rank):
        batch = cfg["batch_size"]
        if bench.split=="test1" and (dest/"complete.json").is_file():
            if rank==0:
                verified_test_exports(bench,dest,batch,read_json(dest/"complete.json"))
                print("Verified blind submissions:",dest,flush=True)
            return
        score(bench,dest,cached,gallery,queries.cpu(),task_gallery.cpu(),manifest["task_weight"],
              batch,formal,released,rank,world)
        if rank!=0:
            return
        prior = None
        if original != dest and (original/"complete.json").is_file():
            history = read_json(original/"config.json")
            if all(history[k] == setup[k] for k in ("dataset","split","protocol","scope","weights")):
                prior = original
        records = []
        for a,b in shards(len(refs),batch):
            part = read_json(shard_file(dest/"rankings",a,b,"json"))
            if [r["key"] for r in part] != [q.key for q in bench.queries[a:b]]:
                raise ValueError(f"Incomplete fused ranking shard at row {a}")
            if bench.split=="val" and released is not None and part != read_json(shard_file(released/"rankings",a,b,"json"))["fused"]:
                raise ValueError(f"Published fused validation records differ at {a}:{b}")
            if prior is not None and part != read_json(shard_file(prior/"rankings",a,b,"json")):
                raise ValueError(f"Original same-weight records differ at {a}:{b}")
            records.extend(part)
        summary = dict(scope=setup["scope"],queries=len(records),task_weight=manifest["task_weight"],terminal=certificate)
        if prior is not None:
            summary.update(original_exact_rows=len(records),original_config=digest_file(prior/"config.json"))
        if bench.split=="val":
            metrics = summarize(bench.dataset,records)["metrics"]
            if released is not None:
                if metrics!=baseline["metrics"]["fused"]:
                    raise ValueError("The validation metrics differ from the published fused readout")
                summary["exact_rows"] = len(records)
            summary["metrics"] = metrics
        else:
            report = {k:context[k] for k in ("dataset","split","partial","protocol","scope_sha256","queries")}
            report["method_label"] = "SR-LKA dual readout"
            write_results(bench,"sr_lka",records,dest,report,None)
            summary["submission_sha256"] = verified_test_exports(bench,dest,batch,summary,records)
        write_json(dest/"complete.json",summary)
        print(dest,summary,flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset",required=True,choices=("fashioniq","cirr"))
    cli.add_argument("--split",default="val",choices=("val","test1"))
    cli.add_argument("--runs",type=Path,default=Path("../CIR_data/runs"))
    cli.add_argument("--data-root",type=Path,default=Path("../CIR_data/datasets"))
    cli.add_argument("--model-path",type=Path,default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    cli.add_argument("--dino-model",type=Path,default=Path("../DINO/dinov3-vitl16-pretrain-lvd1689m"))
    cli.add_argument("--workers",type=int,default=4)
    cli.add_argument("--pack-only",action="store_true")
    cli.add_argument("--weights-only",action="store_true",help="Evaluate val with an installed package and original images.")
    cli.add_argument("--clean",action="store_true",help="Rebuild this split's fused rankings and exports.")
    cli.set_defaults(native_batch=8,clean_queries=False)
    args = cli.parse_args()
    if args.workers<0 or (args.dataset=="fashioniq" and args.split=="test1"):
        cli.error("Blind test1 is available for CIRR; workers must be nonnegative")
    if args.weights_only and (args.split != "val" or args.pack_only):
        cli.error("--weights-only accepts a labeled val split and an installed weight package")
    with distributed() as setup:
        run(args,*setup)
