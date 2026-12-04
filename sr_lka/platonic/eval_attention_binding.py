"""Apply learned terminal attention to every validation query and rank its complete native gallery."""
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
from sr_lka.platonic.attention_binding import Gate
from sr_lka.platonic.dense_parts import directory, load_parts, summarize_field
from sr_lka.platonic.dual_readout import task_vectors
from sr_lka.platonic.task_edit_head import load_inputs
from sr_lka.platonic.train_local_rotation import rankings
from sr_lka.platonic.train_moment_rotation import prepare


ARMS = ("aligned", "permuted", "uniform", "qwen")


@torch.inference_mode()
def run(args, device):
    data, cached_native, qwen, _, _ = prepare(args, device)
    root = args.runs / args.dataset
    trained = root / "sr_lka_attention_binding" / f"fit-{args.fit}-held-{args.held}"
    dest = trained / "val"
    refs = data.refs.unique()
    ref_index = torch.empty(len(data.names), device=device, dtype=torch.long)
    ref_index[refs] = torch.arange(len(refs),device=device)
    names = [data.names[i] for i in refs.tolist()]
    d, footprint, mass = load_parts(args, "val", names, device)
    local_q = F.normalize(qwen[refs].float(),dim=-1)
    own = [summarize_field(x.reshape(len(x),7,7,-1)) for x in local_q.split(128)]
    qk, qf, qm = [torch.cat([r[k] for r in own]).to(device) for k in ("keys","footprint","mass")]
    pooled = F.normalize(footprint.float() @ local_q,dim=-1).half()
    order = torch.rand(d.shape[:2],generator=torch.Generator().manual_seed(42)).argsort(1).to(device)
    shared = torch.cat((d,pooled),dim=-1)
    keys = dict(aligned=shared, uniform=shared, qwen=torch.cat((F.pad(qk,(0,1024-qk.size(-1))),qk),dim=-1),
                permuted=torch.cat((d.gather(1,order[:,:,None].expand_as(d)),pooled),dim=-1))
    nets = {}
    for arm in ARMS:
        nets[arm] = Gate(shared.size(-1),16).to(device).eval()
        nets[arm].load_state_dict(torch.load(trained/arm/"weights.pt",map_location=device,weights_only=True))
    script = args.model_path / "scripts/qwen3_vl_embedding.py"
    cfg = dict(scope=scope_signature(data.bench),model=model_signature(args.model_path),source=digest_file(Path(__file__)),
               reader=digest_file(Path(attention.__file__)),batch=args.batch,dense=digest_file(directory(args,"val")/"complete.json"),
               weights={arm:digest_file(trained/arm/"weights.pt") for arm in ARMS})
    readout = args.runs / "_checks/platonic_task_edit_head" / args.dataset
    cfg["word_head"] = {k:digest_file(readout/k) for k in ("full_fit/head.pt","gallery.pt","calibration.json")}
    with stage_directory(dest,cfg,args.clean,0):
        if (dest/"complete.json").exists():
            return
        wrapper = None
        records = []
        for a,b in tqdm(list(shards(len(data.refs),args.batch)),desc="Query the frozen last attention layer"):
            path = shard_file(dest/"queries",a,b,"pt")
            rows = data.bench.queries[a:b]
            if not path.exists():
                if wrapper is None:
                    cls = runpy.run_path(str(script))["Qwen3VLEmbedder"]
                    wrapper = cls(str(args.model_path),dtype=torch.bfloat16,attn_implementation="sdpa",local_files_only=True)
                ids = ref_index[data.refs[a:b]]
                areas = dict(aligned=(footprint[ids],mass[ids]),qwen=(qf[ids],qm[ids]))
                stats = attention.extract(wrapper,[data.bench.image_paths[r.reference] for r in rows],
                                          [r.caption for r in rows],areas)
                dec = wrapper.model.language_model
                vec = {"native":stats["native"]}
                residual = stats["residual"].to(device)
                for mode in ARMS:
                    group = "qwen" if mode=="qwen" else "aligned"
                    gate = nets[mode](data.text[a:b],keys[mode][ids],mode=="uniform")
                    vec[mode] = attention.read(dec,residual,stats[group+"_p"].to(device),
                                               stats[group+"_v"].to(device),gate).cpu()
                save_tensor(path,dict(keys=[r.key for r in rows],v=vec))
            item = torch.load(path,weights_only=True,map_location="cpu")
            if item["keys"] != [r.key for r in rows]:
                raise ValueError("Cached validation query IDs differ")
            records.append(item["v"])
        vectors = {k:torch.cat([r[k] for r in records]).to(device) for k in ("native",*ARMS)}
        parity = (vectors["native"] * cached_native).sum(1)
        words, _, tokens = load_inputs(args,"val",device)
        if [r.key for r in words.bench.queries] != [r.key for r in data.bench.queries]:
            raise ValueError("Single-readout and native query IDs differ")
        state = torch.load(readout/"full_fit/head.pt",map_location="cpu",weights_only=True)
        if not torch.equal(state["rows"],torch.arange(len(state["rows"]))):
            raise ValueError("Expected the published full-training word head")
        short_dir = root / "sr_lka_short_readout/eval/short_readout/val/all/rankings"
        short = [r for f in sorted(short_dir.glob("*.json")) for r in read_json(f)]
        outcome = dict(native_parity_median=float(parity.median()), native_parity_min=float(parity.min()))
        for view in ("terminal","word_head"):
            reports = {}
            base_rows = None
            for arm, vec in vectors.items():
                if view=="terminal":
                    ranked = rankings(data,vec)
                else:
                    qt, gt = task_vectors(readout,words,vec,tokens,torch.arange(len(vec),device=device),
                                          state["rows"],"full_fit")
                    bench = SimpleNamespace(bench=words.bench,names=words.names,gallery=(F.normalize(gt,dim=1),))
                    ranked = rankings(bench,F.normalize(qt,dim=1))
                if arm=="native":
                    base_rows = ranked
                reports[arm] = dict(metrics=summarize(args.dataset,ranked)["metrics"],
                                    vs_native=effects(data.bench,ranked,base_rows),vs_short=effects(data.bench,ranked,short))
                write_json(dest/view/f"{arm}.json",ranked)
            outcome[view] = reports
            print(args.dataset,view,reports["aligned"],flush=True)
        write_json(dest/"complete.json",outcome)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=("fashioniq","cirr"),required=True)
    p.add_argument("--fit",type=int,default=2048)
    p.add_argument("--held",type=int,default=256)
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--runs",type=Path,default=Path("../CIR_data/runs"))
    p.add_argument("--data-root",type=Path,default=Path("../CIR_data/datasets"))
    p.add_argument("--model-path",type=Path,default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    p.add_argument("--clean",action="store_true")
    p.set_defaults(split="val",pixels=448)
    args=p.parse_args()
    with distributed() as (_,world,device):
        if world!=1 or args.batch<1:
            p.error("Assign one GPU per dataset")
        run(args,device)
