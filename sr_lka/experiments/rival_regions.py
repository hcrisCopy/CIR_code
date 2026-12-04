"""Can a region that separates two retrieval candidates resolve a natural top-one error?"""

import argparse
from pathlib import Path

from PIL import Image, ImageOps
import torch
from torch.nn import functional as F
from tqdm import tqdm

from runtime import digest_file, distributed, model_signature, read_json, stage_directory, write_json
from sr_lka.gallery_objective import GalleryObjective
from sr_lka.platonic.commuting_edits import short_parent
from sr_lka.platonic.graph_edit_probe import interval
from sr_lka.platonic.prompt_agreement import legal_rows
from sr_lka.platonic.task_edit_head import holdout, load_inputs
from sr_lka.platonic.teacher_cache import INSTRUCTION, official_model, score_pairs
from sr_lka.platonic.train_patch_constraints import patch_bank


MODES = ("whole", "center", "difference", "shared")
WINDOW = 7
SIDE = 256


def prepare(args, device):
    data, task, tokens = load_inputs(args, "train", device)
    fit, held = holdout(data.refs)
    args.limit = 0
    args.references = 2048
    rows, base = short_parent(args, data, task, tokens, fit, held, device)
    obj = GalleryObjective(data.bench, data.bench.queries, data.names, data.gallery[0])
    order = torch.randperm(len(rows), generator=torch.Generator().manual_seed(42)).tolist()
    if args.samples:
        order = order[:args.samples]
    rows, base = rows[order], base[order]
    if len(rows) != len(data.refs[rows].unique()) or torch.isin(data.refs[rows], data.refs[fit]).any():
        raise ValueError("Expected one held-out training reference per query")
    base = base.masked_fill(~legal_rows(obj, rows), -torch.inf)
    target = obj.target[rows]
    target_score = base.gather(1, target[:, None])
    idx = torch.arange(base.size(1), device=device)
    ranks = 1 + ((base > target_score) | ((base == target_score) & (idx < target[:, None]))).sum(1)
    rivals = base.scatter(1, target[:, None], -torch.inf).argmax(1)
    patches, basis = patch_bank(args, data.bench, data.names)
    cases = []
    for row, pos, neg, rank in zip(rows.tolist(), target.tolist(), rivals.tolist(), ranks.tolist(), strict=True):
        # Canonical ID order hides the target from all image processing and tie breaking.
        pair = sorted((pos, neg), key=data.names.__getitem__)
        patch = F.normalize(patches[pair].float().to(device), dim=-1)
        matching = patch[0] @ patch[1].T
        novel = torch.stack((1-matching.amax(1), 1-matching.amax(0))).reshape(2, 1, 14, 14)
        mass = F.avg_pool2d(novel, WINDOW, stride=1).flatten(1)
        def xy(i):
            y, x = divmod(i, 15-WINDOW)
            return [x, y]
        q = data.bench.queries[row]
        cases.append(dict(key=q.key, reference=q.reference, caption=q.caption, category=q.category,
                          pair=[data.names[i] for i in pair], target=pair.index(pos), rank=rank,
                          difference=[xy(i) for i in mass.argmax(1).tolist()],
                          shared=[xy(i) for i in mass.argmin(1).tolist()]))
    return data.bench.image_paths, cases, basis


def tile(image):
    return ImageOps.pad(image, (SIDE, SIDE), method=Image.Resampling.LANCZOS, color="white")


def images(paths, case):
    with Image.open(paths[case["reference"]]) as raw:
        ref = tile(raw.convert("RGB"))
    documents = []
    for i, name in enumerate(case["pair"]):
        with Image.open(paths[name]) as raw:
            img = raw.convert("RGB")
        full = tile(img)
        views = {"whole": full}
        for mode in MODES[1:]:
            x, y = [3.5, 3.5] if mode == "center" else case[mode][i]
            box = tuple(round(v*s/14) for v, s in zip((x, y, x+WINDOW, y+WINDOW), img.size*2))
            views[mode] = tile(img.crop(box))
        for mode in MODES:
            # Every condition receives exactly the same canvas and number of visual tokens.
            canvas = Image.new("RGB", (2*SIDE, SIDE), "white")
            canvas.paste(full, (0, 0))
            canvas.paste(views[mode], (SIDE, 0))
            documents.append(canvas)
    return ref, documents


def summarize(records):
    cats = [row["category"] for row in records]
    groups = torch.tensor([sorted(set(cats)).index(cat) for cat in cats])
    correct = {"parent": torch.tensor([row["rank"] == 1 for row in records])}
    for j, mode in enumerate(MODES):
        scores = torch.tensor([row["scores"] for row in records])[:, :, j]
        ties = scores[:, 0] == scores[:, 1]
        wins = scores.argmax(1) == torch.tensor([row["target"] for row in records])
        correct[mode] = torch.where(ties, correct["parent"], wins)
    def compare(first, second):
        a, b = correct[first], correct[second]
        return dict(gains=int((a & ~b).sum()), losses=int((~a & b).sum()),
                    **interval(a.float()-b.float(), groups))
    return dict(n=len(records), hits={k:int(v.sum()) for k,v in correct.items()},
                contrasts={f"{a}-{b}":compare(a,b) for a,b in
                           (("whole","parent"),("difference","whole"),("difference","center"),
                            ("difference","shared"),("difference","parent"))})


def run(args, device):
    paths, cases, basis = prepare(args, device)
    torch.cuda.empty_cache()
    directory = args.runs/"_checks/rival_regions"/args.dataset/f"n-{len(cases)}"
    teacher = None
    instruction = INSTRUCTION + " The document shows the candidate on the left and a second view of it on the right."
    config = dict(source=digest_file(Path(__file__)), teacher=model_signature(args.teacher_path),
                  basis=basis, instruction=instruction, cases=cases, modes=MODES, side=SIDE, window=WINDOW)
    # JSON reads tuples as lists when a cached run resumes.
    config["modes"] = list(MODES)
    with stage_directory(directory, config, args.clean, 0):
        records = []
        for i, case in enumerate(tqdm(cases, desc=f"原图与区域对照 {args.dataset}")):
            file = directory/"rows"/f"{i:04d}.json"
            if not file.exists():
                if teacher is None:
                    teacher = official_model(args.teacher_path)
                ref, docs = images(paths, case)
                pairs = [teacher.format_mm_instruction(case["caption"], ref, None, None, img, None,
                                                       instruction=instruction) for img in docs]
                scores = torch.cat([score_pairs(teacher, pairs[j:j+args.batch])
                                    for j in range(0, len(pairs), args.batch)])
                write_json(file, dict(**case, scores=scores.reshape(2,len(MODES)).tolist()))
            records.append(read_json(file))
        report = summarize(records)
        write_json(directory/"summary.json", report)
        print(args.dataset, report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True, choices=("fashioniq", "cirr"))
    p.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    p.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    p.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    p.add_argument("--teacher-path", type=Path, default=Path("../Qwen/Qwen3-VL-Reranker-2B"))
    p.add_argument("--samples", type=int, default=0, help="Independent training references, zero for all")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--clean", action="store_true")
    args = p.parse_args()
    if args.batch < 1 or args.samples < 0:
        p.error("Invalid batch or sample count")
    with distributed() as (_, world, device), torch.inference_mode():
        if world != 1:
            p.error("Use one GPU per dataset")
        run(args, device)
