"""Measure where removing source texture changes the assignment of two real edits."""
import argparse
from pathlib import Path
import runpy

from PIL import Image, ImageStat
import torch
from torch.nn import functional as F
from tqdm import tqdm

from metrics import scope_signature
from runtime import digest_file, distributed, model_signature, read_json, stage_directory, write_json
from sr_lka.gallery_objective import GalleryObjective
from sr_lka.platonic.edit_assignment import alternatives
from sr_lka.platonic.edit_correspondence import ARMS, WordSelector, centered, positions, retention, token_inputs
from sr_lka.platonic.prompt_agreement import legal_rows
from sr_lka.platonic.target_intent import PROMPT
from sr_lka.platonic.task_edit_head import holdout
from sr_lka.platonic.train_moment_rotation import prepare


def sample_pairs(data, count):
    pairs, _, _ = alternatives(data)
    _, held = holdout(data.refs)
    eligible = pairs[:, torch.isin(pairs[0], held)].T.cpu()
    order = torch.randperm(len(eligible), generator=torch.Generator().manual_seed(42))
    # Sample one pair uniformly within each reference, then sample references uniformly.
    per_reference = {}
    for a, b in eligible[order].tolist():
        per_reference.setdefault(data.bench.queries[a].reference, [a, b])
    names = sorted(per_reference)
    if count > len(names):
        raise ValueError("Requested more references than the held split contains")
    selected = torch.randperm(len(names), generator=torch.Generator().manual_seed(42))[:count or None]
    return [per_reference[names[i]] for i in selected.tolist()]


def views(path):
    with Image.open(path) as raw:
        front = raw.convert("RGBA")
        image = Image.alpha_composite(Image.new("RGBA", front.size, "white"), front).convert("RGB")
    def color(region):
        return tuple(round(v) for v in ImageStat.Stat(region).mean)
    yield image
    yield Image.new("RGB", image.size, color(image))
    for y in (0, 2, 4):
        for x in (0, 2, 4):
            bounds = tuple(round(v * length / 7) for v, length in zip((x,y,x+3,y+3), image.size * 2))
            copy = image.copy()
            copy.paste(color(image.crop(bounds)), bounds)
            yield copy


def encode(wrapper, images, rows, batch):
    chats = [wrapper.format_model_input(image=im, text=r.caption, instruction=PROMPT)
             for im in images for r in rows]
    encoded = []
    for i in range(0, len(chats), batch):
        inputs = wrapper._preprocess_inputs(chats[i:i+batch]).to(wrapper.model.device)
        cfg = wrapper.model.config
        counts = inputs.image_grid_thw.prod(1) // cfg.vision_config.spatial_merge_size**2
        if not torch.equal(inputs.input_ids.eq(cfg.image_token_id).sum(1), counts):
            raise ValueError("Invalid image span for pixel intervention")
        out = wrapper.forward(inputs)
        z = wrapper._pooling_last(out["last_hidden_state"], out["attention_mask"])
        encoded.append(F.normalize(F.normalize(z, dim=-1).float(), dim=-1))
    return torch.cat(encoded).reshape(-1, 2, 2048)


def windows(x):
    return F.avg_pool2d(x.reshape(-1,1,7,7), kernel_size=3, stride=2).reshape(-1,9)


def prediction(nets, data, bank, tokens, ix, target):
    pred = {}
    for arm, net in nets.items():
        salience = positions(net, data, bank, tokens, ix, arm).softmax(1)
        pred[arm] = windows((salience[0]-salience[1]).abs()).flatten().tolist()
    maps = []
    for field in bank:
        r = retention(field[data.refs[ix]], field[target])
        maps.append(centered(r[:1]-r[1:]))
    pred["observed"] = windows((maps[0]+maps[1]).abs()).flatten().tolist()
    return pred


def interval(v, boot):
    return dict(mean=float(v.mean()), ci95=torch.quantile(v[boot].mean(1), torch.tensor([.025,.975])).tolist())


def report(records):
    margins = torch.tensor([r["margins"] for r in records])
    ranks = torch.tensor([r["ranks"] for r in records])
    boot = torch.randint(len(records), (3000,len(records)), generator=torch.Generator().manual_seed(42))
    impact = margins[:,:1] - margins[:,2:]
    ar = torch.arange(len(records))
    output = dict(references=len(records), intact_assignment_pct=interval((margins[:,0]>0).float()*100,boot),
                  mean_color_assignment_pct=interval((margins[:,1]>0).float()*100,boot),
                  intact_minus_mean_color_margin=interval(margins[:,0]-margins[:,1],boot),
                  intact_minus_mean_color_assignment_pp=interval(
                      ((margins[:,0]>0).float()-(margins[:,1]>0).float())*100,boot),
                  intact_mrr=interval(ranks[:,0].float().reciprocal().mean(1),boot),
                  mean_color_mrr=interval(ranks[:,1].float().reciprocal().mean(1),boot), local={})
    for arm in (*ARMS,"observed"):
        maps = torch.tensor([r["maps"][arm] for r in records])
        best = maps.argmax(1)
        top = impact[ar,best]
        # Cross-image control with the same distribution of selected positions.
        # Evaluate against all other references to remove Monte Carlo permutation noise.
        counts = torch.bincount(best,minlength=9)
        unrelated = ((impact*counts).sum(1)-top)/(len(records)-1)
        output["local"][arm] = dict(selected_minus_mean=interval(top-impact.mean(1),boot),
                                     selected_minus_other_ref=interval(top-unrelated,boot),
                                     window_counts=counts.tolist())
    return output


def run(args,device):
    data, task, q, d, _ = prepare(args,device)
    tokens = token_inputs(args,data,task,device)
    pairs = sample_pairs(data,args.samples)
    if len(pairs)<2:
        raise ValueError("At least two reference images are required for the cross-image control")
    nets, hashes = {}, {}
    for arm in ARMS:
        root = args.runs/args.dataset/"sr_lka_edit_correspondence/all/selector"/arm
        weights = root/"weights.pt"
        hashes[arm] = digest_file(weights)
        if hashes[arm]!=read_json(root/"complete.json")["weights"]:
            raise ValueError("Unverified selector checkpoint")
        net = WordSelector(tokens.late.size(1)).eval().to(device)
        net.load_state_dict(torch.load(weights,map_location=device,weights_only=True))
        nets[arm] = net
    obj = GalleryObjective(data.bench,data.bench.queries,data.names,data.gallery[0])
    root = args.runs/args.dataset/"sr_lka_edit_intervention"/f"held-{args.samples or 'all'}"
    script = args.model_path/"scripts/qwen3_vl_embedding.py"
    cfg = dict(scope=scope_signature(data.bench),weights=hashes,source=digest_file(Path(__file__)),seed=42,
               pairs=pairs,prompt=PROMPT,model=model_signature(args.model_path),wrapper=digest_file(script),batch=args.batch)
    with stage_directory(root,cfg,args.clean,0):
        wrapper = None
        records = []
        for n,pair in enumerate(tqdm(pairs,desc="Paired pixel interventions")):
            path = root/"rows"/f"{n:05d}.json"
            rows = [data.bench.queries[i] for i in pair]
            keys = [r.key for r in rows]
            if not path.is_file():
                if wrapper is None:
                    cls = runpy.run_path(str(script))["Qwen3VLEmbedder"]
                    wrapper = cls(str(args.model_path), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True)
                ix = torch.tensor(pair,device=device)
                target = obj.target[ix]
                maps = prediction(nets,data,(q,d),tokens,ix,target)
                vectors = encode(wrapper,views(data.bench.image_paths[rows[0].reference]),rows,args.batch)
                parity = (vectors[0]*task[ix]).sum(1)
                if parity.min()<.995:
                    raise ValueError(f"Intact image differs from full native cache for {keys}: {parity.tolist()}")
                scores = vectors @ data.gallery[0].T
                diff = data.gallery[0][target[0]]-data.gallery[0][target[1]]
                margin = (vectors[:,0]-vectors[:,1]) @ diff
                allowed = legal_rows(obj,ix)
                gold = scores[:,torch.arange(2,device=device),target]
                # Stable rank breaks exact score ties in the original gallery order.
                tied_before = scores.eq(gold[:,:,None]) & (torch.arange(scores.size(2),device=device)<target[:,None])
                ranks = 1+((scores.gt(gold[:,:,None])|tied_before)&allowed).sum(2)
                write_json(path,dict(keys=keys,reference=rows[0].reference,category=rows[0].category,
                                    parity=parity.tolist(),maps=maps,margins=margin.tolist(),ranks=ranks.tolist()))
            row = read_json(path)
            if row["keys"]!=keys:
                raise ValueError("Checkpoint belongs to different edit pair")
            records.append(row)
        result = report(records)
        write_json(root/"complete.json",result)
        print(args.dataset,result,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",required=True,choices=("fashioniq","cirr"))
    parser.add_argument("--samples",type=int,default=192)
    parser.add_argument("--batch",type=int,default=8)
    parser.add_argument("--model-path",type=Path,default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    parser.add_argument("--data-root",type=Path,default=Path("../CIR_data/datasets"))
    parser.add_argument("--runs",type=Path,default=Path("../CIR_data/runs"))
    parser.add_argument("--clean",action="store_true")
    parser.set_defaults(split="train")
    args = parser.parse_args()
    if args.samples<0 or args.samples==1 or args.batch<1:
        parser.error("Invalid paired intervention size")
    with distributed() as (_,world,device),torch.inference_mode():
        if world!=1:
            parser.error("Run one GPU per dataset")
        run(args,device)
