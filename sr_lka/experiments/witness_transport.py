"""Can shared geometry carry a visible, independently marked part between competing images?"""
import argparse
from pathlib import Path

from PIL import Image
import torch
from torch.nn import functional as F
from tqdm import tqdm

from runtime import digest_file, distributed, model_signature, read_json, stage_directory, write_json
from sr_lka.experiments.candidate_witness import QUESTION, joint, plan, root
from sr_lka.experiments.rival_regions import tile
from sr_lka.experiments.transported_views import original
from sr_lka.platonic.teacher_cache import official_model, score_pairs
from sr_lka.platonic.train_moment_rotation import prepare


ARMS = ("identity","qwen","dino","shared")
DETAIL = ("overview","oracle",*ARMS)


def transport(left,right):
    a,b = [F.normalize(x.float(),dim=-1) for x in (left,right)]
    return (a@b.T)/.07


def coupling(log_kernel):
    z = log_kernel.double()
    for _ in range(80):
        z = z-z.logsumexp(1,keepdim=True)
        z = z-z.logsumexp(0,keepdim=True)
    p = z.exp().float()
    if max(float((p.sum(1)-1).abs().max()),float((p.sum(0)-1).abs().max()))>.015:
        raise ValueError("Patch coupling did not achieve its uniform marginals")
    return p


def membership(box,device):
    lo = torch.tensor(box[:2],device=device)/100
    hi = torch.tensor(box[2:],device=device)/100
    if (lo<0).any() or (hi>1).any() or (hi<=lo).any():
        raise ValueError("Invalid blind region")
    line = torch.arange(7,device=device)/7
    overlap = (torch.minimum(line[:,None]+1/7,hi)-torch.maximum(line[:,None],lo)).clamp_min(0)*7
    return (overlap[:,1,None]*overlap[:,0]).flatten()


def center(box):
    return [(box[0]+box[2])/200,(box[1]+box[3])/200]


def localize(p,origin,target):
    mass = membership(origin,p.device) @ p
    mass = mass/mass.sum()
    grid = (torch.arange(7,device=p.device)+.5)/7
    y,x = torch.meshgrid(grid,grid,indexing="ij")
    coords = torch.stack((x.flatten(),y.flatten()),dim=1)
    pos = mass @ coords
    hit = mass @ membership(target,p.device)
    distance = torch.linalg.vector_norm(pos-pos.new_tensor(center(target)))
    return dict(xy=pos.tolist(),mass=float(hit),distance=float(distance))


def detail(image,xy):
    if xy is None:
        return tile(image)
    side = 3/7
    x,y = [min(max(0,v-side/2),1-side) for v in xy]
    edges = [round(v*n) for v,n in zip((x,y,x+side,y+side),image.size*2)]
    return tile(image.crop(edges))


def panel(image,xy):
    main = tile(image)
    view = Image.new("RGB",(main.width,main.height*2),"white")
    view.paste(main,(0,0))
    view.paste(detail(image,xy),(0,main.height))
    return view


def verify(model,paths,case,local,boxes):
    ref = tile(original(paths[case["ref"]]))
    images = [original(paths[name]) for name in case["pair"]]
    coords = [center(b) for b in boxes]
    prompt = QUESTION+" Each column shows one candidate: overview above, second view below."
    scores = {}
    for arm in DETAIL:
        # Average over the two possible supplied anchors, never over model branches.
        both = [[None,None]] if arm=="overview" else [coords] if arm=="oracle" else [
            [coords[0],local[arm][0]["xy"]],[local[arm][1]["xy"],coords[1]]]
        pairs = []
        for locations in both:
            a,b = [panel(im,xy) for im,xy in zip(images,locations,strict=True)]
            for doc in (joint(a,b),joint(b,a)):
                pairs.append(model.format_mm_instruction(case["caption"],ref,None,None,doc,None,instruction=prompt))
        scores[arm] = score_pairs(model,pairs).reshape(-1,2).tolist()
    return scores


def describe(values):
    if not values:
        return dict(n=0)
    x = torch.tensor(values,dtype=torch.float32)
    rng = torch.Generator().manual_seed(42)
    sample = torch.randint(len(x),(3000,len(x)),generator=rng)
    return dict(n=len(x),mean=float(x.mean()),ci95=torch.quantile(x[sample].mean(1),torch.tensor([.025,.975])).tolist())


def margin(x):
    a,b = torch.tensor(x).reshape(-1,2).mean(0)
    return float(a-b)


def scores_summary(rows,arms,key):
    summary = {}
    for arm in arms:
        use = [r for r in rows if arm in r[key]]
        m = [margin(r[key][arm]) for r in use]
        def win(v,correct):
            return .5 if v==0 else float((v<0)==bool(correct))
        clear = [(r,v) for r,v in zip(use,m) if r["choice"] in ("A","B")]
        summary[arm] = dict(benchmark=describe([win(v,r["target"]) for r,v in zip(use,m)]),
                            review=describe([win(v,r["choice"]=="B") for r,v in clear]))
    return summary


def summarize(rows):
    clear = [r for r in rows if r["choice"] in ("A","B")]
    regions = [r for r in rows if r["local"]]
    report = dict(choices={k:sum(r["choice"]==k for r in rows) for k in ("A","B","both","U")},
                  annotated_matches_review=describe([int(r["target"]==int(r["choice"]=="B")) for r in clear]),
                  baseline=scores_summary(rows,("independent","paired","no_edit","wrong_edit"),"scores"),
                  detail=scores_summary(regions,DETAIL,"detail"),geometry={})
    for field in ("mass","distance"):
        values = {a:[sum(d[field] for d in r["local"][a])/2 for r in regions] for a in ARMS}
        report["geometry"][field] = {a:describe(v) for a,v in values.items()}
        report["geometry"][field]["shared_minus"] = {
            a:describe([x-y for x,y in zip(values["shared"],values[a])]) for a in ARMS[:-1]}
    return report


def run(args,device):
    dest = root(args)
    labels = dest/"blind_review.json"
    cases = plan(args)
    reviews = read_json(labels)
    if [r["id"] for r in reviews]!=list(range(1,len(cases)+1)):
        raise ValueError("Blind evidence IDs do not match frozen sample")
    data,_,q,d,_ = prepare(args,device)
    lookup = {name:i for i,name in enumerate(data.names)}
    cfg = dict(review=digest_file(labels),source=digest_file(Path(__file__)),teacher=model_signature(args.teacher_path),
               baseline=digest_file(dest/"verifier/config.json"))
    with stage_directory(dest/"transport",cfg,args.clean,0):
        model = None
        rows = []
        for i,(c,review) in enumerate(tqdm(zip(cases,reviews,strict=True),total=len(cases),desc="Transfer blind anchors")):
            path = dest/"transport/rows"/f"{i+1:03d}.json"
            if not path.exists():
                pred = read_json(dest/"verifier/rows"/f"{i+1:03d}.json")
                if pred["key"]!=c["key"] or (review["a"] is None)!=(review["b"] is None):
                    raise ValueError("Invalid candidate identities or unpaired blind regions")
                local,scores = {},{}
                if review["a"] is not None:
                    a,b = [lookup[n] for n in c["pair"]]
                    qk,dk = [transport(f[a],f[b]) for f in (q,d)]
                    kernels = dict(identity=torch.eye(49,device=device),qwen=coupling(qk),
                                   dino=coupling(dk),shared=coupling(.5*(qk+dk)))
                    boxes = [review["a"],review["b"]]
                    local = {arm:[localize(p,*boxes),localize(p.T,*reversed(boxes))] for arm,p in kernels.items()}
                    for row,src,tgt in zip(local["identity"],boxes,reversed(boxes),strict=True):
                        row["xy"] = center(src)
                        row["distance"] = float(torch.dist(torch.tensor(center(src)),torch.tensor(center(tgt))))
                    if model is None:
                        model = official_model(args.teacher_path)
                    scores = verify(model,data.bench.image_paths,c,local,boxes)
                write_json(path,dict(key=c["key"],target=c["target"],choice=review["choice"],
                                     scores=pred["scores"],local=local,detail=scores))
            rows.append(read_json(path))
        report = summarize(rows)
        write_json(dest/"transport/complete.json",report)
        print(args.dataset,report,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=("fashioniq","cirr"),required=True)
    p.add_argument("--samples",type=int,default=24)
    p.add_argument("--runs",type=Path,default=Path("../CIR_data/runs"))
    p.add_argument("--data-root",type=Path,default=Path("../CIR_data/datasets"))
    p.add_argument("--model-path",type=Path,default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    p.add_argument("--teacher-path",type=Path,default=Path("../Qwen/Qwen3-VL-Reranker-2B"))
    p.add_argument("--clean",action="store_true")
    p.set_defaults(split="train")
    args=p.parse_args()
    with distributed() as (_,world,device),torch.inference_mode():
        if world!=1:
            p.error("Use one GPU per dataset")
        run(args,device)
