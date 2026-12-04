"""Cache antisymmetric ordered-image teacher vectors using only original training images."""

import argparse
from collections import defaultdict
import hashlib
from importlib.metadata import version
from pathlib import Path
import runpy

import torch
from tqdm import tqdm

from gallery_cache import shard_file, shards
from metrics import scope_signature
from runtime import (digest_file, distributed, inputs_signature, model_signature, read_json, save_tensor,
                     stage_directory, synchronize, write_json)
from sr_lka.features import load_tensor
from sr_lka.gallery_objective import GalleryObjective
from sr_lka.platonic import paired_image_readout as paired
from sr_lka.platonic.kernel_target import load_frozen
from sr_lka.platonic.prompt_agreement import legal_rows
from sr_lka.platonic.task_edit_head import holdout


AUDIT_REFS = 128
FILE_REFS = 4
NEIGHBORS = 16


def stable_number(text):
    return int.from_bytes(hashlib.sha256(("42/"+text).encode()).digest()[:8],"little")


def choose(data, active, excluded, count):
    by_ref = defaultdict(list)
    for i in active.tolist():
        q = data.bench.queries[i]
        if q.reference not in excluded and q.target not in excluded and q.reference!=q.target:
            by_ref[q.reference].append(i)
    refs = sorted(by_ref, key=lambda n:(stable_number(n),n))
    if len(refs)<count:
        raise ValueError(f"Requested {count} distinct training references, only {len(refs)} are eligible")
    return [min(by_ref[r],key=lambda i:(stable_number(data.bench.queries[i].key),i)) for r in refs[:count]]


def make_pairs(data, rows, excluded):
    qwen,dino = data.gallery
    queries = [data.bench.queries[i] for i in rows]
    obj = GalleryObjective(data.bench,queries,data.names,qwen)
    blocked = torch.tensor([n in excluded for n in data.names],device=qwen.device)
    plan = []
    for a,b in shards(len(rows),32):
        local = torch.arange(a,b,device=qwen.device)
        legal = legal_rows(obj,local)
        legal[:,blocked] = False
        legal.scatter_(1,obj.target[local,None],False)
        if legal.sum(1).min()<NEIGHBORS:
            raise ValueError("Too few legal training image neighbors")
        similarity = .5*(qwen[obj.ref[local]]@qwen.T + dino[obj.ref[local]]@dino.T)
        near = torch.argsort(similarity.masked_fill(~legal,-torch.inf),dim=1,descending=True,stable=True)[:,:NEIGHBORS]
        for j,q in enumerate(queries[a:b]):
            k = stable_number(q.reference+"/neighbor") % NEIGHBORS
            candidate = data.names[int(near[j,k])]
            plan.append(dict(row=rows[a+j],key=q.key,reference=q.reference,target=q.target,neighbor=candidate))
    return plan


def plans(data, args):
    kept,held = holdout(data.refs)
    official = load_tensor(args.runs/"_checks/platonic_dual_readout"/args.dataset/"heldout_ranks.pt")
    if not torch.equal(official["rows"],held.cpu()) or not torch.equal(official["refs"],data.refs[held].cpu()):
        raise ValueError("Student partition does not match the published training reference holdout")
    audit = make_pairs(data,choose(data,held,set(),AUDIT_REFS),set())
    # Exclude every calibration reference and target at either end, plus the audit's unlabeled neighbors.
    protected = {n for i in held.tolist() for n in (data.bench.queries[i].reference,data.bench.queries[i].target)}
    protected.update(r["neighbor"] for r in audit)
    fit = make_pairs(data,choose(data,kept,protected,args.references),protected)
    if any(protected.intersection((r["reference"],r["target"],r["neighbor"])) for r in fit):
        raise ValueError("A held-out image appears in the student's training image pairs")
    return fit,audit


def cache_root(args):
    return args.runs/"_checks/platonic_pair_direction"/args.dataset/"teacher"


def load_pairs(root,role,count):
    stem=f"{role}-{count}"
    path=root/(stem+".pt")
    stamp=read_json(root/(stem+".json"))
    p=load_tensor(path)
    if (stamp["sha256"]!=digest_file(path) or stamp["config"]!=digest_file(root/"config.json")
            or stamp["references"]!=count or len(p["plan"])!=count or p["direction"].shape!=(count,2,2048)
            or p["direction"].dtype!=torch.float32 or not p["direction"].isfinite().all()
            or len({rec["reference"] for rec in p["plan"]})!=count):
        raise ValueError(f"Invalid {role} ordered-pair teacher archive")
    return p


@torch.inference_mode()
def run(args,rank,world,device):
    data=load_frozen(args,"train",device)
    root=cache_root(args)
    script=args.model_path/"scripts/qwen3_vl_embedding.py"
    cfg={}
    if rank==0:
        cfg=dict(dataset=args.dataset,split="train",scope=scope_signature(data.bench),inputs=inputs_signature(args,data.bench),
                 model=model_signature(args.model_path),wrapper=digest_file(script),teacher=paired.PAIR_PROMPT,
                 encoder=digest_file(Path(paired.__file__)),code=digest_file(Path(__file__)),batch=args.batch_size,
                 ordered_pair_chunk=FILE_REFS,audit_refs=AUDIT_REFS,neighbors=NEIGHBORS,seed=42,
                 packages={p:version(p) for p in ("torch","transformers","qwen-vl-utils","Pillow")})
    with stage_directory(root,cfg,args.clean,rank):
        plan_paths=[root/f"plan-{role}-{n}.json" for role,n in (("fit",args.references),("audit",AUDIT_REFS))]
        if rank==0:
            for path,records in zip(plan_paths,plans(data,args),strict=True):
                if path.exists() and read_json(path)!=records:
                    raise ValueError(f"The ordered-pair plan changed at {path}")
                if not path.exists():
                    write_json(path,records)
        synchronize()
        model=None
        for role,plan_path in zip(("fit","audit"),plan_paths,strict=True):
            records=read_json(plan_path)
            count=len(records)
            if (root/f"{role}-{count}.json").is_file():
                if rank==0:
                    existing=load_pairs(root,role,count)
                    if existing["plan"]!=records:
                        raise ValueError("Frozen teacher cache has different training image IDs")
                continue
            for a,b in tqdm(list(shards(count,FILE_REFS,rank,world)),desc=f"Teacher order differences: {role}",disable=rank!=0):
                path=shard_file(root/"parts"/role,a,b,"pt")
                if path.is_file():
                    continue
                if model is None:
                    cls=runpy.run_path(str(script))["Qwen3VLEmbedder"]
                    model=cls(str(args.model_path),dtype=torch.bfloat16,attn_implementation="sdpa",local_files_only=True)
                    model.model.eval().requires_grad_(False)
                pairs=[]
                for r in records[a:b]:
                    first=data.bench.image_paths[r["reference"]]
                    for field in ("target","neighbor"):
                        second=data.bench.image_paths[r[field]]
                        pairs.extend([(first,second),(second,first)])
                chunks=[paired.encode_pairs(model,pairs[i:j])[0] for i,j in shards(len(pairs),args.batch_size)]
                ordered=torch.cat(chunks).reshape(b-a,2,2,2048)
                delta=.5*(ordered[:,:,0]-ordered[:,:,1])
                if not delta.isfinite().all() or not (ordered.norm(dim=-1)-1).abs().lt(1.e-5).all():
                    raise ValueError("Invalid native ordered-image embeddings")
                save_tensor(path,dict(plan=records[a:b],direction=delta))
            synchronize()
            if rank==0:
                parts=[load_tensor(shard_file(root/"parts"/role,a,b,"pt")) for a,b in shards(count,FILE_REFS)]
                if [r for p in parts for r in p["plan"]]!=records:
                    raise ValueError("Teacher partials contain different training pairs")
                path=root/f"{role}-{count}.pt"
                save_tensor(path,dict(plan=records,direction=torch.cat([v["direction"] for v in parts])))
                write_json(root/f"{role}-{count}.json",dict(references=count,pairs=2*count,
                           config=digest_file(root/"config.json"),sha256=digest_file(path)))
            synchronize()


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset",choices=("fashioniq","cirr"),required=True)
    cli.add_argument("--data-root",type=Path,default=Path("../CIR_data/datasets"))
    cli.add_argument("--runs",type=Path,default=Path("../CIR_data/runs"))
    cli.add_argument("--model-path",type=Path,default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    cli.add_argument("--references",type=int,default=512)
    cli.add_argument("--batch-size",type=int,default=2,help="Ordered image pairs per native forward")
    cli.add_argument("--clean",action="store_true")
    args=cli.parse_args()
    if min(args.references,args.batch_size)<1:
        cli.error("Positive reference count and teacher batch size required")
    with distributed() as setup:
        run(args,*setup)
