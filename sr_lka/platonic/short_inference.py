"""Package the train-calibrated short readout, reproduce validation and export blind CIRR rc2 rankings."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy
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
                     save_tensor, stage_directory, synchronize, write_json)
from sr_lka.features import load_tensor
from sr_lka.platonic import dual_inference as dual, dual_readout, extract, prompt_agreement, short_readout
from sr_lka.platonic.assignment_inference import prepare_native, verified_test_exports
from sr_lka.platonic.intent_examples import check_vectors
from sr_lka.platonic.raw_verify import official_gallery, query_cache
from sr_lka.platonic.target_intent import read_vectors
from sr_lka.platonic.transfer import dino_cache, native_stage


RUN = "sr_lka_short_readout"
PARENT_FILES = {"adapter.pt","gallery.pt","full_fit/head.pt","calibration.json"}


def fingerprint(parent, new):
    payload = json.dumps([parent,new],sort_keys=True,separators=(",",":"),ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def package(args, run, rank):
    dest = run/"train/sr_lka"
    if rank==0 and not (dest/"complete.json").is_file():
        prior = dual.run_root(args,args.dataset)/"train/sr_lka"
        parent = read_json(prior/"manifest.json")
        source = args.runs/"_checks/platonic_short_readout"/args.dataset
        config,cal,report = [read_json(source/f) for f in ("config.json","calibration.json","summary.json")]
        long = read_json(prior/"complete.json")
        if (long != {"manifest_sha256":digest_file(prior/"manifest.json")} or set(parent["files"])!=PARENT_FILES
                or parent["dataset"]!=args.dataset or parent["protocol"]!=PROTOCOL
                or parent["scoring_code"]!=digest_file(Path(dual_readout.__file__))
                or any(digest_file(prior/n)!=h for n,h in parent["files"].items())
                or config["protocol"]!=PROTOCOL or config["source"]!=digest_file(Path(short_readout.__file__))
                or config["parent"]["native"]!=parent["files"]["adapter.pt"] or config["mix"]!=parent["calibration_source"]
                or any(config["parent"]["task"][n]!=parent["files"][n] for n in PARENT_FILES-{"adapter.pt"})
                or cal["task_weight"]!=parent["task_weight"] or not math.isfinite(cal["short_fraction"])
                or not 0<=cal["short_fraction"]<=1 or cal["references"]<=0
                or (report["short_fraction"],report["task_weight"])!=(cal["short_fraction"],cal["task_weight"])
                or report["split"]!="val" or report["dataset"]!=args.dataset or not report["parent_parity"]
                or report["protocol"]!=PROTOCOL or report["queries"]!=dual.VAL_ROWS[args.dataset]):
            raise ValueError("Published train-only prompt calibration, parent weights or validation identity changed")
        pilot = args.runs/"_checks/platonic_prompt_agreement/short_queries"/args.dataset
        val_cache = pilot/"val"
        short_cfg = read_json(val_cache/"config.json")
        validation_stamp = read_json(source/"val/config.json")
        if (short_cfg["prompt"]!=prompt_agreement.SHORT or short_cfg["code"]!=digest_file(Path(prompt_agreement.__file__))
                or short_cfg["original"]["model"]!=parent["qwen_model"] or short_cfg["original"]["split"]!="val"
                or validation_stamp["short"]!=digest_file(val_cache/"complete.json")
                or validation_stamp["calibration"]!=digest_file(source/"calibration.json")
                or validation_stamp["scope"]!=report["scope"]):
            raise ValueError("Short prompt/checkpoint does not match the published experiment")
        rows = load_tensor(source/"calibration_rows.pt")
        if len(rows["keys"])!=cal["references"] or len(set(rows["keys"]))!=cal["references"]:
            raise ValueError("Incomplete training calibration record")
        witness = []
        for a,b in shards(report["queries"],parent["native_microbatch"]):
            p = read_json(shard_file(source/"val/rankings",a,b,"json"))
            if len(p["parent"])!=b-a or [x["key"] for x in p["parent"]]!=[x["key"] for x in p["new"]]:
                raise ValueError("Incomplete original per-query reference data")
            witness.extend([[x["key"],fingerprint(x,y)] for x,y in zip(p["parent"],p["new"],strict=True)])
        if len({key for key,_ in witness})!=report["queries"]:
            raise ValueError("Incorrect validation reference set")
        # Validation hashes are used after scoring only; the fitted scalar is read from the training artifact.
        write_json(dest/"validation_reference.json",dict(rows=witness,scope=report["scope"],metrics=report["metrics"],
                   parent_metrics=report["parent"],published_summary_sha256=digest_file(source/"summary.json")))
        for name,path in {**{n:prior/n for n in PARENT_FILES},"short_calibration.json":source/"calibration.json"}.items():
            with path.open("rb") as src, atomic_file(dest/name,"wb") as out:
                shutil.copyfileobj(src,out)
        files = set(PARENT_FILES)|{"short_calibration.json","validation_reference.json"}
        manifest = dict(dataset=args.dataset,protocol=PROTOCOL,format=1,parent=parent,
                        short_prompt=prompt_agreement.SHORT,short_fraction=cal["short_fraction"],
                        microbatch=short_cfg["original"]["batch"],wrapper=short_cfg["original"]["official_wrapper"],
                        parent_manifest_sha256=long["manifest_sha256"],train_calibration_sha256=digest_file(source/"calibration_rows.pt"),
                        short_val_config=digest_file(val_cache/"config.json"),short_val_receipt=validation_stamp["short"],
                        original_scoring=config["source"],short_encoder=short_cfg["code"],
                        files={n:digest_file(dest/n) for n in sorted(files)})
        write_json(dest/"manifest.json",manifest)
        write_json(dest/"complete.json",dict(manifest_sha256=digest_file(dest/"manifest.json")))
    synchronize()
    m = read_json(dest/"manifest.json")
    if (read_json(dest/"complete.json")!={"manifest_sha256":digest_file(dest/"manifest.json")}
            or m["format"]!=1 or m["dataset"]!=args.dataset or m["protocol"]!=PROTOCOL
            or m["short_prompt"]!=prompt_agreement.SHORT or m["short_encoder"]!=digest_file(Path(prompt_agreement.__file__))
            or m["original_scoring"]!=digest_file(Path(short_readout.__file__))
            or m["parent"]["scoring_code"]!=digest_file(Path(dual_readout.__file__))
            or m["microbatch"]<1 or set(m["files"])!=PARENT_FILES|{"short_calibration.json","validation_reference.json"}
            or any(digest_file(dest/n)!=h for n,h in m["files"].items())
            or any(m["files"][n]!=m["parent"]["files"][n] for n in PARENT_FILES)
            or read_json(dest/"short_calibration.json")["short_fraction"]!=m["short_fraction"]):
        raise ValueError("Independent short-readout package is incomplete or differs from the released weights")
    return dest,m


def native(args, run, weights, parent, bench, rank, world, device):
    stage = native_stage(args)
    historical = stage.parents[1]/"eval/sr_lka"/bench.split/"all"
    if (stage/"adapter.pt").is_file() and (historical/"report_context.json").is_file():
        formal,cfg,ctx = prepare_native(args,bench,stage,rank,world,device)
    else:
        formal = run/"eval/sr_lka"/bench.split/"all"
        opts = SimpleNamespace(dataset=bench.dataset,data_root=args.data_root,model_path=args.model_path,output_root=args.runs,
                               run=RUN,limit=0,clean=False,mode="sr_lka",split=bench.split,batch_size=parent["native_microbatch"],
                               combiner_metrics=None,clean_gallery=False)
        evaluate(opts,rank,world,device)
        cfg,ctx = read_json(formal/"config.json"),read_json(formal/"report_context.json")
    if (ctx["scope_sha256"]!=scope_signature(bench) or ctx["partial"] or ctx["protocol"]!=PROTOCOL
            or cfg["base_model"]!=parent["qwen_model"] or cfg["adapter_sha256"]!=parent["files"]["adapter.pt"]
            or cfg["batch_size"]!=parent["native_microbatch"]):
        raise ValueError("Official native images or native model differ from the packaged readout")
    batch = cfg["batch_size"]
    cache = run/"cache/native_queries"/bench.split
    previous = (args.runs/"_checks/platonic_raw"/args.dataset/"queries" if bench.split=="val"
                else dual.run_root(args,args.dataset)/"cache/test1/native_queries")
    assignment = args.runs/args.dataset/"sr_lka_edit_assignment/eval/sr_lka/test1/all"
    shared = assignment/"query_features"
    if (bench.split=="test1" and (assignment/"complete.json").is_file() and (assignment/"config.json").is_file()
            and all(shard_file(shared,a,b,"pt").exists() for a,b in shards(len(bench.queries),batch))):
        cache,identity = dual.native_queries(args,bench,formal,cfg,weights,rank,world,device)
    else:
        if (previous/"config.json").is_file() and all(shard_file(previous,a,b,"pt").exists() for a,b in shards(len(bench.queries),batch)):
            cache = previous
        query_cache(args,bench,cfg,weights/"adapter.pt",cache,rank,world,device)
        identity = {"config":digest_file(cache/"config.json")}
    width = load_tensor(weights/"adapter.pt")["model_args"]["rank"]
    image = official_gallery(bench,formal.parent/"gallery_cache",cfg,2048+width+1)
    return formal,cfg,ctx,image,cache,identity


def dino(args, bench, image, settings, rank, world, device):
    if bench.split=="test1" or (dino_cache(args,"train").parent/"config.json").is_file():
        return dual.dino_images(args,bench,image,settings,rank,world,device)
    # An isolated deployment contains the certified training extractor settings but has no training image cache.
    path = dino_cache(args,bench.split)
    if not (path.parent/"complete.json").is_file():
        from transformers import AutoImageProcessor, AutoModel
        ckpt = model_signature(args.dino_model) if rank==0 else None
        if rank==0 and ckpt!=settings["model"]:
            raise ValueError("DINO checkpoint differs from packaged training configuration")
        processor = AutoImageProcessor.from_pretrained(args.dino_model,local_files_only=True,use_fast=True)
        model = AutoModel.from_pretrained(args.dino_model,local_files_only=True,dtype=torch.float32,
                                         attn_implementation="sdpa").to(device).eval()
        opts = SimpleNamespace(dataset=bench.dataset,data_root=args.data_root,output_root=path.parents[2],
                               batch_size=settings["batch_size"],workers=args.workers,limit_images=0,clean=False)
        extract.extract(opts,bench.split,rank,world,device,ckpt,processor,model)
        del model
    names = list(bench.image_paths)
    cfg = read_json(path.parent/"config.json")
    if (read_json(path.parent/"complete.json")!={"rows":len(names),"sha256":digest_file(path)}
            or any(cfg[k]!=v for k,v in settings.items()) or cfg["inputs"]!=inputs_signature(args,bench)
            or (cfg["dataset"],cfg["split"],cfg["limit_images"])!=(bench.dataset,bench.split,0)):
        raise ValueError("DINO gallery differs from packed training settings or evaluation images")
    v=load_tensor(path)
    if v["ids"]!=names or v["cls"].shape!=(len(names),1024):
        raise ValueError("Expected the original complete gallery ordering for the isolated cache")
    x=v["cls"].to(device,dtype=torch.float32)
    if not x.isfinite().all() or x.norm(dim=1).min()<=0:
        raise ValueError("Invalid DINO gallery vectors")
    return F.normalize(x,dim=1)


def short_queries(args, run, m, bench, rank, world):
    keys = [q.key for q in bench.queries]
    ids = list(range(len(keys)))
    old = args.runs/"_checks/platonic_prompt_agreement/short_queries"/args.dataset/"val"
    script = args.model_path/"scripts/qwen3_vl_embedding.py"
    if digest_file(script)!=m["wrapper"]:
        raise ValueError("Official Qwen wrapper differs from the calibrated prompt encoder")
    if bench.split=="val" and (old/"complete.json").exists():
        cfg=read_json(old/"config.json")
        if (digest_file(old/"complete.json")!=m["short_val_receipt"] or digest_file(old/"config.json")!=m["short_val_config"]
                or cfg["original"]["inputs"]!=inputs_signature(args,bench) or cfg["original"]["scope"]!=scope_signature(bench)):
            raise ValueError("Published short validation archive differs from the current images or queries")
        x=read_vectors(old,bench,ids)
        check_vectors(x,len(keys),old)
        return x,m["short_val_receipt"]
    stage = run/"cache/short_queries"/bench.split
    settings = dict(dataset=bench.dataset,split=bench.split,scope=scope_signature(bench),inputs=inputs_signature(args,bench),
                    query_count=len(keys),prompt=m["short_prompt"],model=m["parent"]["qwen_model"],wrapper=m["wrapper"],
                    microbatch=m["microbatch"],encoder=m["short_encoder"],precision="bfloat16 SDPA, official terminal pooling",
                    gpu=torch.cuda.get_device_name(),torch_version=str(torch.__version__))
    with stage_directory(stage,settings,False,rank):
        if not (stage/"complete.json").exists():
            model=None
            for a,b in tqdm(list(shards(len(keys),32,rank,world)),desc=f"Encode short prompt on {bench.split}",disable=rank!=0):
                path=shard_file(stage/"parts",a,b,"pt")
                if path.is_file():
                    continue
                if model is None:
                    cls=runpy.run_path(str(script))["Qwen3VLEmbedder"]
                    model=cls(str(args.model_path),dtype=torch.bfloat16,attn_implementation="sdpa",local_files_only=True)
                rows=bench.queries[a:b]
                x=torch.cat([prompt_agreement.encode_short(model,bench,rows[i:j]) for i,j in shards(len(rows),m["microbatch"])])
                check_vectors(x,b-a,path)
                save_tensor(path,dict(keys=keys[a:b],vectors=x))
            synchronize()
            if rank==0:
                pieces=[]
                for a,b in shards(len(keys),32):
                    path=shard_file(stage/"parts",a,b,"pt")
                    p=load_tensor(path)
                    if p["keys"]!=keys[a:b]:
                        raise ValueError(f"Short query identity differs at {a}:{b}")
                    check_vectors(p["vectors"],b-a,path)
                    pieces.append(p["vectors"])
                save_tensor(stage/"vectors.pt",dict(rows=ids,keys=keys,vectors=torch.cat(pieces)))
                write_json(stage/"complete.json",dict(rows=len(keys),sha256=digest_file(stage/"vectors.pt")))
        synchronize()
        x=read_vectors(stage,bench,ids)
        check_vectors(x,len(keys),stage)
        if rank==0 and (stage/"parts").is_dir():
            for a,b in shards(len(keys),32):
                shard_file(stage/"parts",a,b,"pt").unlink(missing_ok=True)
            (stage/"parts").rmdir()
    return x,digest_file(stage/"complete.json")


def score(bench,dest,formal,cache,ng,tq,tg,short,long,w,alpha,batch,reference,rank,world,export=None,
          verify_native=True):
    pos={n:i for i,n in enumerate(bench.image_paths)}
    tables={}
    for c,names in bench.galleries.items():
        ix=[pos[n] for n in names]
        tables[c]=(normalized_features(ng[ix]),normalized_features(tg[ix]),{n:i for i,n in enumerate(names)})
    if export is not None:
        # Downstream readouts need the candidate-side matrices, which the published ranking files
        # never recorded. They are dumped here verbatim, already normalised.
        (export/"gallery").mkdir(parents=True,exist_ok=True)
        for c,(n_g,t_g,_) in tables.items():
            save_tensor(export/"gallery"/f"{c}.pt",dict(names=list(bench.galleries[c]),n=n_g,t=t_g))
        (export/"queries").mkdir(parents=True,exist_ok=True)
    # Mirror the original NumPy FP32 norm, batched matrix multiplications and multiplication order exactly.
    norm=np.asarray([np.linalg.norm(q) for q in tq.numpy()],dtype=np.float32)[:,None]
    dq=(short-long).numpy()/norm
    if not np.isfinite(dq).all():
        raise ValueError("Invalid normalized short-minus-long correction")
    for a,b in tqdm(list(shards(len(tq),batch,rank,world)),desc="Rank complete short-readout galleries",disable=rank!=0):
        path=shard_file(dest/"rankings",a,b,"json")
        proof=shard_file(dest/"validation_parity",a,b,"json")
        dumped=shard_file(export/"queries",a,b,"pt") if export is not None else None
        if path.is_file() and (reference is None or proof.is_file()) and (export is None or dumped.is_file()):
            continue
        rows=bench.queries[a:b]
        source=load_tensor(shard_file(cache,a,b,"pt"))
        if source["ids"]!=[q.key for q in rows]:
            raise ValueError("Native query identity differs from input query order")
        native_rows=read_json(shard_file(formal/"rankings",a,b,"json"))
        nq,qt=normalized_features(source["features"]),normalized_features(tq[a:b])
        results=[None]*len(rows)
        checks=[None]*len(rows)
        tops=[None]*len(rows)
        drift=[0]
        for cat in dict.fromkeys(q.category for q in rows):
            ix=[i for i,q in enumerate(rows) if q.category==cat]
            n,t,order=tables[cat]
            left,right=nq[ix]@n.T,qt[ix]@t.T
            parent=left if w==0 else right if w==1 else np.float32(1-w)*left+np.float32(w)*right
            final=parent if alpha*w==0 else parent+np.float32(alpha*w)*(dq[a:b][ix]@t[:,:2048].T)
            for j,i in enumerate(ix):
                def ranked(s):
                    return rank_query(rows[i],bench.galleries[cat],s,order)
                if ranked(left[j])!=native_rows[i]:
                    if verify_native:
                        raise ValueError(f"Native evaluation differs for {rows[i].key}")
                    drift[0]+=1
                results[i]=ranked(final[j])
                if export is not None:
                    keep=min(100,len(final[j]))
                    picked=np.argpartition(-final[j],keep-1)[:keep]
                    picked=picked[np.argsort(-final[j][picked])]
                    tops[i]=dict(category=cat,index=picked.astype(np.int32),
                                 score=final[j][picked].astype(np.float32))
                if reference is not None:
                    checks[i]=[rows[i].key,fingerprint(ranked(parent[j]),results[i])]
                    if checks[i]!=reference[a+i]:
                        raise ValueError(f"Released parent/short validation rankings differ for {rows[i].key}")
        if export is not None:
            save_tensor(dumped,dict(ids=[q.key for q in rows],nq=nq,qt=qt,dq=dq[a:b],
                                    short=short[a:b],top=tops,mix=dict(task_weight=float(w),
                                                                      short_fraction=float(alpha))))
        if drift[0]:
            print(f"[native drift] {drift[0]} of {len(rows)} native rankings differ from the archive "
                  f"at {a}:{b}",flush=True)
        write_json(path,results)
        if reference is not None:
            write_json(proof,dict(rows=checks,rankings_sha256=digest_file(path)))
    synchronize()


@torch.inference_mode()
def run(args,rank,world,device):
    run_dir=args.runs/args.dataset/RUN
    weights,m=package(args,run_dir,rank)
    if args.pack_only:
        if rank==0:
            print("Independent short-readout weights:",weights,flush=True)
        return
    bench=load_split(args.data_root,args.dataset,args.split)
    expected=dual.VAL_ROWS[args.dataset] if args.split=="val" else CIRR_COUNTS["test1"]
    if len(bench.queries)!=expected or any((q.target is None)!=(args.split=="test1") for q in bench.queries):
        raise ValueError("Expected the complete original labeled validation or blind CIRR test1 split")
    parent=m["parent"]
    dest=run_dir/"eval/short_readout"/args.split/"all"
    formal,cfg,ctx,ng,cache,identity=native(args,run_dir,weights,parent,bench,rank,world,device)
    long_dir=dual.cache_dir(args,bench.split)
    if bench.split=="val" and not (long_dir/"complete.json").exists():
        opts=SimpleNamespace(**(vars(args)|dict(split=["val"],train_references=2048,batch_size=parent["task_microbatch"],clean=False)))
        dual.target_intent.cache(opts,rank,world,device)
    tokens,long,certificate=dual.terminal_evidence(args,bench,cfg,parent,rank,world,device)
    x=ng[:,:2048]
    native_images=F.normalize(x.to(device),dim=1)
    visual=dino(args,bench,native_images,parent["dino"],rank,world,device)
    by_name={n:i for i,n in enumerate(bench.image_paths)}
    refs=torch.tensor([by_name[q.reference] for q in bench.queries],device=device)
    data=SimpleNamespace(gallery=(native_images,visual),refs=refs)
    tq,tg=dual_readout.task_vectors(weights,data,long,tokens,torch.arange(len(refs),device=device),
                                    torch.arange(parent["train_rows"]),"full_fit")
    if all(v==0 for v in parent["task_scales"].values()):
        tg=x
    short,short_sha=short_queries(args,run_dir,m,bench,rank,world)
    setup=dict(dataset=args.dataset,split=bench.split,protocol=PROTOCOL,scope=scope_signature(bench),
               weights=digest_file(weights/"manifest.json"),native=digest_file(formal/"config.json"),native_queries=identity,
               long=certificate,short=short_sha,dino=digest_file(dino_cache(args,bench.split).parent/"complete.json"),
               scoring=digest_file(Path(__file__)))
    batch=cfg["batch_size"]
    with stage_directory(dest,setup,args.clean,rank):
        if bench.split=="test1" and (dest/"complete.json").is_file():
            if rank==0:
                verified_test_exports(bench,dest,batch,read_json(dest/"complete.json"))
                print("Verified rc2 submissions:",dest,flush=True)
            return
        reference=(read_json(weights/"validation_reference.json")
                   if bench.split=="val" and not args.accept_reference_drift else None)
        if reference is not None and (reference["scope"]!=setup["scope"]
                                     or [v[0] for v in reference["rows"]]!=[q.key for q in bench.queries]):
            raise ValueError("Packaged validation references differ from this input split")
        score(bench,dest,formal,cache,ng,tq.cpu(),tg.cpu(),short,long.cpu(),parent["task_weight"],
              m["short_fraction"],batch,reference["rows"] if reference is not None else None,rank,world,
              args.export,verify_native=reference is not None)
        if rank==0:
            records=[]
            for a,b in shards(expected,batch):
                path=shard_file(dest/"rankings",a,b,"json")
                part=read_json(path)
                if [r["key"] for r in part]!=[q.key for q in bench.queries[a:b]]:
                    raise ValueError(f"Missing final ranking at {a}:{b}")
                if reference is not None and read_json(shard_file(dest/"validation_parity",a,b,"json"))!=dict(
                        rows=reference["rows"][a:b],rankings_sha256=digest_file(path)):
                    raise ValueError(f"Saved per-query validation proof differs at {a}:{b}")
                records.extend(part)
            report=dict(scope=setup["scope"],queries=len(records),short_fraction=m["short_fraction"],task_weight=parent["task_weight"])
            if reference is not None:
                observed=summarize(bench.dataset,records)["metrics"]
                if observed!=reference["metrics"]:
                    raise ValueError("The complete validation metrics differ from the first short-readout experiment")
                report.update(metrics=observed,exact_validation_rows=len(records))
            elif bench.split=="val":
                published=read_json(weights/"validation_reference.json")["metrics"]
                observed=summarize(bench.dataset,records)["metrics"]
                print("drifted anchor (this machine):",{k:round(v,2) for k,v in observed.items()},flush=True)
                print("published reference          :",{k:round(v,2) for k,v in published.items()},flush=True)
                report.update(metrics=observed,drifted_anchor=True,published=published)
            else:
                write_results(bench,"sr_lka",records,dest,dict(ctx,method_label="SR-LKA short readout"),None)
                report["submission_sha256"]=verified_test_exports(bench,dest,batch,report,records)
            write_json(dest/"complete.json",report)
            print(dest,report,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",required=True,choices=("fashioniq","cirr"))
    p.add_argument("--split",default="val",choices=("val","test1"))
    p.add_argument("--runs",type=Path,default=Path("../CIR_data/runs"))
    p.add_argument("--data-root",type=Path,default=Path("../CIR_data/datasets"))
    p.add_argument("--model-path",type=Path,default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    p.add_argument("--dino-model",type=Path,default=Path("../DINO/dinov3-vitl16-pretrain-lvd1689m"))
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--pack-only",action="store_true")
    p.add_argument("--clean",action="store_true",help="Rebuild this short-readout scoring stage.")
    p.add_argument("--clean-queries",action="store_true",
                   help="Re-encode the cached native query vectors. The published cache records the GPU "
                        "model name and torch version, so moving the cache to another card asks for this.")
    p.add_argument("--accept-reference-drift",action="store_true",
                   help="Re-encode the native query vectors on this card and report the drift against the "
                        "archived validation reference instead of failing. Use only when the published "
                        "native query cache is unavailable; the anchor then describes this machine.")
    p.add_argument("--export",type=Path,default=None,
                   help="Also dump per-query side vectors and the top-100 candidate scores of the released readout.")
    args=p.parse_args()
    if args.workers<0 or (args.dataset=="fashioniq" and args.split=="test1"):
        p.error("Blind test1 is available for CIRR; workers must be nonnegative")
    with distributed() as runtime:
        run(args,*runtime)
