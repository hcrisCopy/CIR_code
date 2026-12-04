"""Evaluate distilled part attention on the full native validation gallery."""
import argparse
from pathlib import Path
import runpy
from types import SimpleNamespace

import torch
from torch.nn import functional as F
from tqdm import tqdm

from gallery_cache import shard_file, shards
from metrics import scope_signature, summarize
from runtime import digest_file, distributed, model_signature, read_json, save_tensor, stage_directory, write_json
from sr_lka.experiments.plot_location_evidence import effects
from sr_lka.platonic import terminal_attention as attention
from sr_lka.platonic.attention_influence import features
from sr_lka.platonic.dense_parts import directory, load_parts, summarize_field
from sr_lka.platonic.distill_part_attention import PartReader, part_keys
from sr_lka.platonic.dual_readout import task_vectors
from sr_lka.platonic.kernel_target import load_frozen
from sr_lka.platonic.paired_patch_grid import load_grid
from sr_lka.platonic.task_edit_head import load_inputs
from sr_lka.platonic.train_local_rotation import rankings


def val_cache(args, data, wrapper, cache, device):
    names = list(dict.fromkeys(r.reference for r in data.bench.queries))
    index = {n:i for i,n in enumerate(names)}
    _, foot, mass = load_parts(args, "val", names, device)
    grid_names, grid, _ = load_grid(args, "val", names)
    grid_index = {n:i for i,n in enumerate(grid_names)}
    local = grid[[grid_index[n] for n in names]]
    own = [summarize_field(F.normalize(v.to(device).float(),dim=-1).reshape(len(v),7,7,-1))
           for v in local.split(128)]
    qfoot, qmass = [torch.cat([r[k] for r in own]).to(device) for k in ("footprint","mass")]
    for a,b in tqdm(list(shards(len(data.refs),args.batch)), desc="Cache native validation part values"):
        path = shard_file(cache/"features",a,b,"pt")
        if path.is_file():
            continue
        rows = data.bench.queries[a:b]
        ids = [index[r.reference] for r in rows]
        areas = dict(aligned=(foot[ids],mass[ids]),qwen=(qfoot[ids],qmass[ids]))
        stats = attention.extract(wrapper,[data.bench.image_paths[r.reference] for r in rows],
                                  [r.caption for r in rows],areas)
        save_tensor(path,dict(keys=[r.key for r in rows],stats=stats))


@torch.inference_mode()
def run(args,device):
    data = load_frozen(args,"val",device)
    root = args.runs/args.dataset
    family = root/"sr_lka_attention_binding"
    trained = family/f"fit-{args.fit}-held-{args.held}"/"distilled_parts"
    script = args.model_path/"scripts/qwen3_vl_embedding.py"
    cls = runpy.run_path(str(script))["Qwen3VLEmbedder"]
    wrapper = cls(str(args.model_path),dtype=torch.bfloat16,attn_implementation="sdpa",local_files_only=True)
    wrapper.model.eval().requires_grad_(False)
    cache = family/"val_statistics"
    cfg = dict(scope=scope_signature(data.bench),batch=args.batch,model=model_signature(args.model_path),
               reader=digest_file(Path(attention.__file__)),dense=digest_file(directory(args,"val")/"complete.json"),
               wrapper=digest_file(script),source=digest_file(Path(__file__)))
    with stage_directory(cache,cfg,False,0):
        val_cache(args,data,wrapper,cache,device)
    keys = part_keys(args,data.bench,[r.reference for r in data.bench.queries],device)
    cfg = dict(cache=digest_file(cache/"config.json"), training=digest_file(trained/"config.json"),
               weights={k:digest_file(trained/k/"weights.pt") for k in keys})
    words, _, tokens = load_inputs(args,"val",device)
    if [r.key for r in words.bench.queries]!=[r.key for r in data.bench.queries]:
        raise ValueError("Validation identities differ from the frozen word readout")
    readout = args.runs/"_checks/platonic_task_edit_head"/args.dataset
    cfg["word_head"] = {k:digest_file(readout/k) for k in ("full_fit/head.pt","gallery.pt","calibration.json")}
    dest = trained/"val"
    with stage_directory(dest,cfg,args.clean,0):
        if (dest/"complete.json").is_file():
            return
        nets = {}
        for mode in keys:
            model = PartReader().to(device).eval()
            model.load_state_dict(torch.load(trained/mode/"weights.pt",map_location=device,weights_only=True))
            nets[mode] = model
        vectors = {"native":[],"dino_mass":[],"dino":[],"shuffled":[],"qwen":[]}
        decoder = wrapper.model.language_model
        for a,b in tqdm(list(shards(len(data.refs),args.batch)),desc="Read one validation vector per edit"):
            batch = torch.load(shard_file(cache/"features",a,b,"pt"),map_location=device,weights_only=True)
            if batch["keys"]!=[r.key for r in data.bench.queries[a:b]]:
                raise ValueError("Validation attention identities changed")
            stats = batch["stats"]
            vectors["native"].append(stats["native"])
            x = features(stats["native"],data.keys[1][a:b],data.gallery[0][data.refs[a:b]])
            for mode,net in nets.items():
                group = "qwen" if mode=="qwen" else "aligned"
                p, v = stats[group+"_p"], stats[group+"_v"]
                image, spatial = net(x,keys[mode][a:b],p,v)
                vectors[mode].append(attention.read(decoder,stats["residual"],p,v,image+spatial))
                if mode=="dino":
                    vectors["dino_mass"].append(attention.read(decoder,stats["residual"],p,v,image.expand_as(spatial)))
        state = torch.load(readout/"full_fit/head.pt",map_location="cpu",weights_only=True)
        if not torch.equal(state["rows"],torch.arange(len(state["rows"]))):
            raise ValueError("Expected the full-training word readout")
        short_dir = root/"sr_lka_short_readout/eval/short_readout/val/all/rankings"
        short = [r for path in sorted(short_dir.glob("*.json")) for r in read_json(path)]
        summary = {}
        for view in ("terminal","word_head"):
            records, report = {}, {}
            for arm,batches in vectors.items():
                z = torch.cat(batches)
                if view=="word_head":
                    qt, gt = task_vectors(readout,words,z,tokens,torch.arange(len(z),device=device),state["rows"],"full_fit")
                    bench = SimpleNamespace(bench=words.bench,names=words.names,gallery=(F.normalize(gt,dim=1),))
                    ranked = rankings(bench,F.normalize(qt,dim=1))
                else:
                    ranked = rankings(data,z)
                records[arm] = ranked
                report[arm] = dict(metrics=summarize(args.dataset,ranked)["metrics"],
                                   vs_native=effects(data.bench,ranked,records["native"]),
                                   vs_short=effects(data.bench,ranked,short))
                write_json(dest/view/(arm+".json"),ranked)
            report["position_at_same_mass"] = effects(data.bench,records["dino"],records["dino_mass"])
            report["dino_minus_shuffled"] = effects(data.bench,records["dino"],records["shuffled"])
            report["dino_minus_qwen"] = effects(data.bench,records["dino"],records["qwen"])
            summary[view] = report
        write_json(dest/"complete.json",summary)
        print(args.dataset,summary["word_head"]["dino"],flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",choices=("fashioniq","cirr"),required=True)
    parser.add_argument("--fit",type=int,default=2048)
    parser.add_argument("--held",type=int,default=256)
    parser.add_argument("--batch",type=int,default=8)
    parser.add_argument("--runs",type=Path,default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root",type=Path,default=Path("../CIR_data/datasets"))
    parser.add_argument("--model-path",type=Path,default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    parser.add_argument("--clean",action="store_true")
    parser.set_defaults(split="val",pixels=448)
    args=parser.parse_args()
    with distributed() as (_,world,device):
        if world!=1 or args.batch<1:
            parser.error("Use one GPU per dataset and a positive extraction batch size")
        run(args,device)
