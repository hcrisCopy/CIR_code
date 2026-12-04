"""Can the frozen embedding checkpoint describe an edited image and retrieve with that description?"""

import argparse
from collections import Counter
from importlib.metadata import version
from pathlib import Path
import re
from statistics import mean, median
from types import SimpleNamespace

import torch
from qwen_vl_utils import process_vision_info
from safetensors import safe_open
from torch.nn import functional as F
from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor
from tqdm import tqdm

from data import load_split
from metrics import scope_signature
from model import MAX_PIXELS, MIN_PIXELS
from runtime import digest_file, distributed, model_signature, read_json, stage_directory, synchronize, write_json
from sr_lka.dual_view import text_unit
from sr_lka.features import image_names, load_tensor
from sr_lka.gallery_objective import GalleryObjective
from sr_lka.platonic.target_intent import PROMPT, cache_dir, read_vectors, selected_indices


SYSTEM = "You write concise, literal descriptions of images."
REQUEST = ("Imagine applying the following change to the reference image. Describe the resulting image in one "
           "standalone English sentence, retaining relevant details that stay the same. Return only the description.")


def load_verified(root, device):
    cfg = read_json(root / "config.json")
    if (cfg["architectures"] != ["Qwen3VLForConditionalGeneration"] or not cfg["tie_word_embeddings"]
            or not cfg["text_config"]["tie_word_embeddings"] or cfg["text_config"]["hidden_size"] != 2048):
        raise ValueError("Expected the published conditional-generation and tied-embedding configuration")
    model, info = Qwen3VLForConditionalGeneration.from_pretrained(
        str(root), dtype=torch.bfloat16, attn_implementation="sdpa", use_safetensors=True,
        local_files_only=True, output_loading_info=True)
    problems = {k: info[k] for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs") if info[k]}
    if problems:
        raise RuntimeError(f"Pretrained weights did not load strictly: {problems}")
    model = model.to(device).eval().requires_grad_(False)
    incoming, head = model.get_input_embeddings().weight, model.get_output_embeddings().weight
    if incoming is not head or incoming.data_ptr() != head.data_ptr():
        raise RuntimeError("The output head and input embeddings are different parameters")
    # A pointer check alone could pass with an uninitialized but tied table.
    stored = []
    rows = [0, cfg["text_config"]["eos_token_id"], incoming.size(0) - 1]
    for path in sorted(root.glob("*.safetensors")):
        with safe_open(str(path), framework="pt", device="cpu") as tensors:
            for key in tensors.keys():
                if key == "lm_head.weight" or key.endswith(".embed_tokens.weight"):
                    block = tensors.get_slice(key)
                    if (list(incoming.shape) != block.get_shape() or
                            any(not torch.equal(block[i:i+1].to(incoming.dtype), incoming[i:i+1].cpu()) for i in rows)):
                        raise RuntimeError(f"Loaded tied word table differs from pretrained {path.name}:{key}")
                    stored.append([path.name, key])
    if not stored:
        raise RuntimeError("The tied word table does not exist in any local safetensors shard")
    processor = Qwen3VLProcessor.from_pretrained(str(root), padding_side="right", local_files_only=True)
    eos = model.generation_config.eos_token_id
    if eos is None:
        eos = cfg["text_config"]["eos_token_id"]
    eos = [eos] if isinstance(eos, int) else list(eos)
    if processor.tokenizer.convert_tokens_to_ids("<|im_end|>") not in eos:
        raise ValueError("The tokenizer turn terminator and generation EOS disagree")
    return model, processor, dict(stored_tables=stored, checked_word_rows=rows, shared_parameter=True,
                                  loading_diagnostics=info, eos_ids=eos)


def generate_one(model, proc, image_path, edit, eos, limit):
    messages = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
        {"role": "user", "content": [{"type": "image", "image": str(image_path.resolve()),
                                      "min_pixels": MIN_PIXELS, "max_pixels": MAX_PIXELS},
                                     {"type": "text", "text": REQUEST + "\nRequested change: " + edit}]}]
    prompt = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images, _ = process_vision_info([messages], image_patch_size=16)
    # The embedding tokenizer adds a terminal pooling token by default. The rendered
    # generation chat already contains its own boundaries and must end at the assistant prefix.
    inputs = proc(text=[prompt], images=images, do_resize=False, truncation=False,
                  add_special_tokens=False, return_tensors="pt")
    ids = inputs.input_ids[0]
    cfg, tok = model.config, proc.tokenizer
    ends = ids.eq(cfg.vision_end_token_id).nonzero().flatten()
    expected_tail = tok.encode(REQUEST + "\nRequested change: " + edit + "<|im_end|>\n<|im_start|>assistant\n",
                               add_special_tokens=False)
    if (not prompt.endswith("<|im_start|>assistant\n") or len(ends) != 1 or len(ids) > 8192 or
            inputs.image_grid_thw.shape != (1, 3) or int(ids.eq(cfg.image_token_id).sum()) !=
            int(inputs.image_grid_thw.prod()) // cfg.vision_config.spatial_merge_size**2 or
            ids[int(ends[0])+1:].tolist() != expected_tail):
        raise ValueError("Qwen template lost the complete reference image, edit, or assistant generation prefix")
    result = model.generate(**inputs.to(model.device), do_sample=False, num_beams=1, use_cache=True,
                            eos_token_id=eos, pad_token_id=tok.pad_token_id, max_new_tokens=limit)
    if not torch.equal(result[0, :len(ids)].cpu(), ids.cpu()):
        raise RuntimeError("Generation output lacks the original prompt prefix")
    out = result[0, len(ids):].tolist()
    decoded = tok.decode(out, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()
    special = set(tok.all_special_ids) | set(eos)
    flags = []
    words = re.findall(r"[A-Za-z]+", decoded.lower())
    if not any(c.isalnum() for c in decoded):
        flags.append("no_lexical_text")
    if len(words) < 3:
        flags.append("fewer_than_three_english_words")
    if len(words) >= 6 and (max(Counter(words).values()) >= .5 * len(words)
                            or len(set(zip(words, words[1:], words[2:]))) <= .5 * (len(words)-2)):
        flags.append("repetitive")
    if not out or out[-1] not in eos:
        flags.append("no_eos")
    if any(v in special for v in out[:-1]) or (out and out[-1] in special - set(eos)):
        flags.append("unexpected_special")
    if edit.strip() and decoded.casefold().strip(" .") == edit.strip().casefold().strip(" ."):
        flags.append("verbatim_edit")
    return dict(description=decoded, raw_output=tok.decode(out, skip_special_tokens=False,
                                                          clean_up_tokenization_spaces=False),
                new_token_ids=out, special_tokens=[dict(position=i, id=v, token=tok.convert_ids_to_tokens(v))
                                                   for i, v in enumerate(out) if v in special],
                flags=flags, eos=bool(out and out[-1] in eos), prompt_tokens=len(ids),
                visual_tokens=int(ids.eq(cfg.image_token_id).sum()))


def retrieval(vector, gallery, allowed, target, names):
    values = (gallery @ vector.float()).masked_fill(~allowed, -torch.inf)
    gt = values[target].clone()
    if not torch.isfinite(values[allowed]).all() or not torch.isfinite(gt) or int(allowed.sum()) < 2:
        raise ValueError("Invalid candidate scores or target membership")
    rank = 1 + int((values > gt).sum()) + int((values[:target] == gt).sum())
    values[target] = -torch.inf
    best, index = values.max(0)
    return dict(rank=rank, target_score=float(gt), best_negative=names[int(index)],
                target_minus_best_negative=float(gt-best))


@torch.inference_mode()
def run(args, rank, world, device):
    bench = load_split(args.data_root, args.dataset, "train")
    pilot = selected_indices(bench, 2048)
    subset = torch.randperm(len(pilot), generator=torch.Generator().manual_seed(42))[:args.references].tolist()
    rows = [bench.queries[pilot[i]] for i in subset]
    if len({q.reference for q in rows}) != len(rows):
        raise ValueError("Probe references must be distinct")
    directory = cache_dir(SimpleNamespace(runs=args.runs, dataset=args.dataset, train_references=2048), "train")
    vectors = read_vectors(directory, bench, pilot)[subset]
    cache = args.runs / args.dataset / "main/cache"
    raw = cache / "sr_lka/layer-28/all/config.json"
    pooled = cache / "math-head/layer28-train-means.pt"
    source = load_tensor(pooled)
    scope = scope_signature(bench)
    task_cfg, image_cfg = read_json(directory / "config.json"), read_json(raw)
    names = image_names(bench.queries)
    if (task_cfg["model"] != image_cfg["base_model"] or task_cfg["scope"] != scope or task_cfg["prompt"] != PROMPT
            or task_cfg["selection"] != pilot or task_cfg["inputs"] != image_cfg["inputs"]
            or source["identity"]["raw_config"] != digest_file(raw) or source["identity"]["scope"] != scope
            or source["images"].shape != (len(names), 2048)):
        raise ValueError("Training query and gallery caches have different prompts, images or row identities")
    gallery = F.normalize(source["images"].float(), dim=1)
    objective = GalleryObjective(bench, rows, names, gallery)
    folder = (args.runs / "_checks/platonic_description_probe" / args.dataset
              / f"train-{len(rows)}-t{args.max_new_tokens}" / "generation-template")
    cfg = {}
    if rank == 0:
        signature = model_signature(args.model_path)
        if signature != task_cfg["model"]:
            raise ValueError("Local generation checkpoint differs from the archived training encoder")
        cfg = dict(dataset=args.dataset, split="train", sampled_keys=[q.key for q in rows], seed=42,
                   prompt=[SYSTEM, REQUEST], model=signature, max_new_tokens=args.max_new_tokens,
                   query_cache=digest_file(directory / "complete.json"), gallery_cache=digest_file(pooled),
                   source=digest_file(Path(__file__)), versions={k: version(k) for k in ("torch", "transformers", "qwen-vl-utils")})
    with stage_directory(folder, cfg, False, rank):
        if (folder / "summary.json").is_file():
            if rank == 0:
                print(read_json(folder / "summary.json"), flush=True)
            return
        model, proc, audit = load_verified(args.model_path, device)
        if rank == 0:
            write_json(folder / "weight_audit.json", audit)
        for i in tqdm(range(rank, len(rows), world), desc="Describe edited training references", disable=rank != 0):
            file = folder / "samples" / f"{i:03d}.json"
            if file.exists():
                continue
            q = rows[i]
            gen = generate_one(model, proc, bench.image_paths[q.reference], q.caption, audit["eos_ids"], args.max_new_tokens)
            allowed = objective.allowed[objective.category[i]].clone()
            block = objective.blocked[i]
            allowed[block[block >= 0]] = False
            target = int(objective.target[i])
            baseline = retrieval(vectors[i], gallery, allowed, target, names)
            desc = None
            if "no_lexical_text" not in gen["flags"]:
                vector = text_unit(SimpleNamespace(backbone=model.model, processor=proc), [gen["description"]])[0]
                desc = retrieval(vector.cpu(), gallery, allowed, target, names)
            write_json(file, dict(key=q.key, category=q.category, reference=q.reference, edit=q.caption, target=q.target,
                                  listed_category_size=len(bench.galleries[q.category]),
                                  cached_category_size=objective.gallery_counts[q.category], legal_candidates=int(allowed.sum()),
                                  generation=gen, task_query=baseline, generated_text=desc))
        synchronize()
        if rank == 0:
            samples = [read_json(folder / "samples" / f"{i:03d}.json") for i in range(len(rows))]
            if [r["key"] for r in samples] != [q.key for q in rows]:
                raise ValueError("Saved generations do not match sampled queries")
            paired = [r for r in samples if r["generated_text"] is not None]
            changes = [r["generated_text"]["rank"] - r["task_query"]["rank"] for r in paired]
            summary = dict(dataset=args.dataset, split="train", references=len(rows), paired_lexical=len(paired),
                           no_flags=sum(not r["generation"]["flags"] for r in samples),
                           unique_nonempty_texts=len({r["generation"]["description"] for r in paired}),
                           flag_counts=dict(Counter(f for r in samples for f in r["generation"]["flags"])),
                           paired_median_ranks={k: median(r[k]["rank"] for r in paired) if paired else None
                                                for k in ("task_query", "generated_text")},
                           text_rank_wins=sum(d < 0 for d in changes), ties=changes.count(0),
                           text_rank_losses=sum(d > 0 for d in changes),
                           paired_mean_margin_change=mean(r["generated_text"]["target_minus_best_negative"]
                                                         - r["task_query"]["target_minus_best_negative"] for r in paired)
                                                     if paired else None,
                           pool="Complete cached SR-LKA training candidate pool, excluding reference and other known targets.",
                           scope="Small training feasibility sample. All lexical outputs enter the paired comparison.")
            write_json(folder / "summary.json", summary)
            print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("fashioniq", "cirr"))
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    parser.add_argument("--references", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    args = parser.parse_args()
    if not 1 <= args.references <= 16 or not 1 <= args.max_new_tokens <= 128:
        parser.error("Use 1–16 distinct training references and 1–128 generated tokens for this probe.")
    with distributed() as (rank, world, device):
        run(args, rank, world, device)
