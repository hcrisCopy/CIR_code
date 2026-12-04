"""Compare real competitors with a frozen instruction-following VLM and explicit tie options."""
import argparse
from pathlib import Path

import torch
from tqdm import tqdm

from data import load_split
from metrics import scope_signature
from runtime import digest_file, distributed, model_signature, read_json, stage_directory, write_json
from sr_lka.experiments.candidate_witness import NEUTRAL, plan, root
from sr_lka.experiments.target_description import Instruct, load_image
from sr_lka.experiments.witness_transport import describe


PROMPT = ("The images are a reference photograph, candidate A and candidate B, in that order. Apply the edit "
          "to the reference and compare the candidates using visible evidence. Answer A or B when that "
          "candidate fits the requested result better, T when both fit, or U when you cannot tell. Edit: ")


def judgment(pair):
    # Relabel the second order in candidate identity coordinates, including its tie and unknown options.
    logits = torch.tensor(pair)
    flipped = logits[1,[1,0,2,3]]
    avg = (logits[0]+flipped)/2
    strong = "ABTU"[int(avg.argmax())]
    margin = float(avg[0]-avg[1])
    return strong,margin,bool(logits[0].argmax()==flipped.argmax())


def report(rows):
    result = {}
    for mode in ("edit","wrong","neutral"):
        by_class,bench,consistency,clear,ambiguous = {},[],[],[],[]
        for r in rows:
            vote,margin,stable = judgment(r[mode])
            by_class[vote]=by_class.get(vote,0)+1
            consistency.append(float(stable))
            win = .5 if margin==0 else float((margin<0)==bool(r["target"]))
            bench.append(win)
            if r["review"] in ("A","B"):
                clear.append(float(vote==r["review"]))
            else:
                ambiguous.append(float(vote in ("T","U")))
        result[mode]=dict(votes=by_class,benchmark=describe(bench),agrees_decisive=describe(clear),
                          abstains_ambiguous=describe(ambiguous),order_agreement=describe(consistency))
    return result


def run(args,device):
    bench = load_split(args.data_root,args.dataset,"train",show_progress=False)
    cases = plan(args)
    review = root(args)/"blind_review.json"
    labels = read_json(review)
    dest = root(args)/"explicit_verifier"
    cfg = dict(scope=scope_signature(bench),cases=cases,model=model_signature(args.generator),
               review=digest_file(review),prompt=PROMPT,source=digest_file(Path(__file__)))
    with stage_directory(dest,cfg,args.clean,0):
        gen = None
        records = []
        for i,(c,label) in enumerate(tqdm(zip(cases,labels,strict=True),total=len(cases),desc="Judge explicit edit conflicts")):
            path = dest/"rows"/f"{i+1:03d}.json"
            if not path.exists():
                if gen is None:
                    gen = Instruct(args.generator,device)
                ref,a,b = [load_image(bench.image_paths[n]) for n in (c["ref"],*c["pair"])]
                data = dict(key=c["key"],target=c["target"],review=label["choice"])
                for mode,edit in (("edit",c["caption"]),("wrong",cases[(i+1)%len(cases)]["caption"]),("neutral",NEUTRAL)):
                    data[mode] = [gen.choice([ref,*order],PROMPT+edit,list("ABTU")) for order in ((a,b),(b,a))]
                write_json(path,data)
            row=read_json(path)
            if row["key"]!=c["key"] or label["id"]!=i+1:
                raise ValueError("Candidate identities differ from reviewed sample")
            records.append(row)
        write_json(dest/"complete.json",report(records))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",required=True,choices=("fashioniq","cirr"))
    p.add_argument("--samples",type=int,default=24)
    p.add_argument("--generator",type=Path,default=Path("../Qwen/Qwen3-VL-4B-Instruct"))
    p.add_argument("--runs",type=Path,default=Path("../CIR_data/runs"))
    p.add_argument("--data-root",type=Path,default=Path("../CIR_data/datasets"))
    p.add_argument("--clean",action="store_true")
    args=p.parse_args()
    with distributed() as (_,world,device),torch.inference_mode():
        if world!=1:
            p.error("Use one GPU per dataset")
        run(args,device)
