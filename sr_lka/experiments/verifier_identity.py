"""Check image identities, unrestricted answers and two orderings before using a VLM as a teacher."""
import argparse
from pathlib import Path
import re

from PIL import Image, ImageDraw, ImageOps
import torch
from tqdm import tqdm

from data import load_split
from runtime import digest_file, distributed, model_signature, read_json, stage_directory, write_json
from sr_lka.experiments.candidate_witness import plan, root
from sr_lka.experiments.explicit_verifier import PROMPT, judgment
from sr_lka.experiments.target_description import Instruct, load_image


def icons():
    colors = ("red", "blue", "green", "orange")
    items = []
    for i, color in enumerate(colors):
        ref = Image.new("RGB", (224, 224), "white")
        ImageDraw.Draw(ref).ellipse((48, 48, 176, 176), fill="black")
        pair = []
        for chosen in (color, colors[(i+1) % len(colors)]):
            image = Image.new("RGB", ref.size, "white")
            ImageDraw.Draw(image).ellipse((48, 48, 176, 176), fill=chosen)
            pair.append(image)
        items.append((ref, pair, "Change the black circle to " + color + "."))
    return items


def labeled_batch(gen, images, edit):
    content = []
    for name, image in zip(("Reference", "Candidate A", "Candidate B"), images, strict=True):
        content.extend((dict(type="text", text=name), dict(type="image", image=ImageOps.contain(image, (512, 512)))))
    content.append(dict(type="text", text=PROMPT + edit))
    batch = gen.proc.apply_chat_template([dict(role="user", content=content)], tokenize=True,
                                         add_generation_prompt=True, return_dict=True, return_tensors="pt").to(gen.device)
    lengths = batch.image_grid_thw.prod(1) // gen.model.config.vision_config.spatial_merge_size**2
    if len(lengths) != 3 or batch.input_ids.eq(gen.model.config.image_token_id).sum() != lengths.sum():
        raise ValueError("Missing candidate image")
    return batch


def answer(gen, images, edit, labeled):
    batch = labeled_batch(gen, images, edit) if labeled else gen.inputs(images, PROMPT + edit)
    result = gen.model.generate(**batch, max_new_tokens=12, do_sample=False, return_dict_in_generate=True,
                                output_scores=True)
    ids = result.sequences[0, batch.input_ids.size(1):]
    raw = gen.proc.tokenizer.decode(ids, skip_special_tokens=True).strip()
    letters = [gen.proc.tokenizer.encode(x, add_special_tokens=False) for x in "ABTU"]
    if any(len(ids) != 1 for ids in letters):
        raise ValueError("Ambiguous answer token")
    logits = result.scores[0][0, [ids[0] for ids in letters]].float().tolist()
    match = re.match(r"^(?:Candidate\s+)?([ABTU])\b", raw, re.I)
    return dict(logits=logits, raw=raw, parsed=match.group(1).upper() if match else None)


def compare(gen, ref, pair, edit, labeled):
    orders = [answer(gen, [ref, *images], edit, labeled) for images in (pair, pair[::-1])]
    vote, gap, consistent = judgment([row["logits"] for row in orders])
    return dict(orders=orders, combined=vote, margin=gap, consistent=consistent)


def run(args, device):
    bench = load_split(args.data_root, args.dataset, "train", show_progress=False)
    cases = plan(args)
    folder = root(args)
    labels = read_json(folder / "blind_review.json")
    dest = folder / "identity_check"
    cfg = dict(cases=cases, labels=digest_file(folder / "blind_review.json"), model=model_signature(args.generator),
               source=digest_file(Path(__file__)), original_prompt=PROMPT)
    with stage_directory(dest, cfg, args.clean, 0):
        if (dest / "complete.json").is_file():
            return
        gen = Instruct(args.generator, device)
        controls = []
        for ref, pair, edit in icons():
            controls.append({mode:compare(gen, ref, pair, edit, mode == "labeled") for mode in ("original", "labeled")})
        write_json(dest / "controls.json", controls)
        results = []
        for i, (item, label) in enumerate(tqdm(zip(cases, labels, strict=True), total=len(cases), desc="Check candidate roles")):
            path = dest / "rows" / f"{i:03d}.json"
            if not path.exists():
                ref, a, b = [load_image(bench.image_paths[n]) for n in (item["ref"], *item["pair"])]
                response = compare(gen, ref, [a, b], item["caption"], True)
                write_json(path, dict(key=item["key"], review=label["choice"], **response))
            row = read_json(path)
            if row["key"] != item["key"] or label["id"] != i+1:
                raise ValueError("Reference and blind labels changed")
            results.append(row)
        clear = [row for row in results if row["review"] in ("A", "B")]
        report = dict(clear=len(clear), agrees=sum(r["combined"] == r["review"] for r in clear),
                      stable=sum(r["consistent"] for r in results), total=len(results),
                      decoded=sum(o["parsed"] is not None for r in results for o in r["orders"]))
        for mode in ("original", "labeled"):
            report[mode + "_control_correct_by_order"] = sum(
                o["parsed"] == gold for case in controls for o, gold in zip(case[mode]["orders"], "AB", strict=True))
        write_json(dest / "complete.json", report)
        print(args.dataset, report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=("fashioniq", "cirr"), required=True)
    p.add_argument("--samples", type=int, default=24)
    p.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    p.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    p.add_argument("--generator", type=Path, default=Path("../Qwen/Qwen3-VL-4B-Instruct"))
    p.add_argument("--clean", action="store_true")
    args = p.parse_args()
    with distributed() as (_, world, device), torch.inference_mode():
        if world != 1 or args.samples != 24:
            p.error("Use one GPU and the 24 pre-reviewed cases")
        run(args, device)
