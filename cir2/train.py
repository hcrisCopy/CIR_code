"""Light LoRA on the last decoder blocks, trained on one category with a negative queue.

Why this file exists instead of reusing `train.py`: that entry cannot limit the LoRA depth, cannot
cap the image tokens, and cannot add negatives beyond the batch. All three are needed to test the
one open question cheaply on a single card, namely whether the previously published LoRA result was
limited by having only 31 negatives per step.

Two structural choices worth naming:

* LoRA sits on the last `blocks` decoder layers only, and the output of the block before them is
  detached. That stops the backward pass at that point, so the first 20 layers neither store
  activations nor receive gradient. This is where the training time actually goes down.
* Negatives come from a FIFO queue of recently encoded targets. The queue holds detached vectors,
  so a large effective negative count costs one extra dot product, not extra forward passes.
"""

import argparse
import csv
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, inject_adapter_in_model

import model as qwen_model
from cir2.budget import check_budget
from data import load_split
from model import CIRModel
from metrics import rank_query, summarize
from runtime import write_json


PROJECTIONS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj")


class TailLoRA(CIRModel):
    """LoRA on the last `blocks` decoder layers; everything before them is cut from the graph."""

    def __init__(self, model_path, blocks=8, rank=8, alpha=16):
        super().__init__(model_path, mode="base")
        if not 1 <= blocks <= self.depth:
            raise ValueError(f"blocks must be in [1, {self.depth}]")
        start = self.depth - blocks
        language = self.backbone.language_model
        targets = [f"layers.{index}.{projection}"
                   for index in range(start, self.depth) for projection in PROJECTIONS]
        config = LoraConfig(r=rank, lora_alpha=alpha, target_modules=targets,
                            lora_dropout=0.0, bias="none")
        inject_adapter_in_model(config, language)
        for name in targets:
            projection = language.get_submodule(name)
            projection.lora_A["default"].float()
            projection.lora_B["default"].float()
        self.tail_start = start
        self.blocks, self.lora_rank = blocks, rank

        def cut(module, inputs, output):
            # Returning a detached copy ends the graph here: earlier blocks get no gradient and
            # keep no activations alive for the backward pass.
            if isinstance(output, tuple):
                return tuple(value.detach() if torch.is_tensor(value) else value for value in output)
            return output.detach() if torch.is_tensor(output) else output

        if start > 0:
            language.layers[start - 1].register_forward_hook(cut)

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def describe(self):
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        return (f"tail LoRA: layers {self.tail_start + 1}..{self.depth} of {self.depth}, "
                f"{len(PROJECTIONS)} projections, rank {self.lora_rank} | "
                f"trainable={trainable:,} ({100.0 * trainable / total:.3f}% of backbone)")


class NegativeQueue:
    """FIFO of detached target embeddings; the loss sees [batch targets ; queue]."""

    def __init__(self, size, dim, device):
        if size < 0:
            raise ValueError("queue size must be nonnegative")
        self.values = torch.zeros(size, dim, device=device)
        self.size, self.filled, self.pointer = size, 0, 0

    def usable(self):
        return self.values[:self.filled]

    def push(self, batch):
        if self.size == 0:
            return
        batch = batch.detach()
        if batch.shape[0] >= self.size:
            self.values.copy_(batch[-self.size:])
            self.filled, self.pointer = self.size, 0
            return
        end = self.pointer + batch.shape[0]
        if end <= self.size:
            self.values[self.pointer:end] = batch
        else:
            head = self.size - self.pointer
            self.values[self.pointer:] = batch[:head]
            self.values[:end - self.size] = batch[head:]
        self.pointer = end % self.size
        self.filled = min(self.size, self.filled + batch.shape[0])


@torch.no_grad()
def ema_update(online, target, decay):
    """Momentum copy of the trainable half only; the frozen base is shared by construction."""
    if not 0.0 < decay < 1.0:
        raise ValueError("momentum decay must be in (0, 1)")
    for live, frozen in zip(online.parameters(), target.parameters()):
        if live.requires_grad:
            frozen.mul_(decay).add_(live.detach(), alpha=1.0 - decay)


def chunks(total, size):
    for start in range(0, total, size):
        yield start, min(start + size, total)


def training_pool(bench, category):
    """Queries and gallery to train on. `all` keeps every category, with its own negatives only.

    A dress query must never be scored against shirt images: those are trivially separable and the
    loss would be paid on a decision the metric never asks for. So the category is returned as an id
    and used to mask cross-category columns.
    """
    if category != "all":
        queries, names = category_split(bench, category)
        return queries, names, None
    queries = list(bench.queries)
    names = list(bench.image_paths)
    order = {name: position for position, name in enumerate(sorted(bench.galleries))}
    ids = torch.tensor([order[q.category] for q in queries], dtype=torch.long)
    return queries, names, ids


def category_split(bench, category):
    queries = [q for q in bench.queries if q.category == category]
    if not queries:
        raise ValueError(f"no queries in category {category!r}")
    if any(q.target is None for q in queries):
        raise ValueError("training queries need targets")
    names = list(bench.galleries[category])
    return queries, names


def contrastive(queries, targets, queue, temperature, same=None):
    """Positives are the diagonal of the batch block; the queue contributes negatives only."""
    negatives = queue.usable()
    logits = queries @ torch.cat((targets, negatives), dim=0).T if negatives.shape[0] \
        else queries @ targets.T
    if same is not None:
        # Queue entries carry no category, so they stay usable only when the batch is single-category.
        if negatives.shape[0]:
            same = torch.cat((same, same.new_ones(same.shape[0], negatives.shape[0])))
        logits = logits.masked_fill(~same, torch.finfo(logits.dtype).min)
    logits = logits / temperature
    if logits.shape[1] < queries.shape[0]:
        raise ValueError("fewer columns than positives")
    return F.cross_entropy(logits, torch.arange(queries.shape[0], device=queries.device))


@torch.inference_mode()
def evaluate_every_category(model, bench, args, device):
    """Rank each category inside its own gallery, then macro-average, as the papers report."""
    per = {}
    for category in sorted(bench.galleries):
        queries = [q for q in bench.queries if q.category == category]
        result = evaluate(model, bench, queries, list(bench.galleries[category]), args.batch, device,
                          args.temperature, args.dataset)
        per[category] = result["metrics"]
        print(f"  {category:8s} { {k: round(v, 2) for k, v in result['metrics'].items()} }",
              flush=True)
    macro = {key: sum(per[c][key] for c in per) / len(per) for key in next(iter(per.values()))}
    print(f"  {'macro':8s} { {k: round(v, 2) for k, v in macro.items()} }", flush=True)
    return per, macro


def evaluate(model, bench, queries, names, batch, device, temperature, dataset):
    index = {name: position for position, name in enumerate(names)}
    gallery = []
    for start, stop in chunks(len(names), batch):
        gallery.append(model.encode_gallery([bench.image_paths[name] for name in names[start:stop]]))
    gallery = torch.cat(gallery)
    if gallery.shape != (len(names), model.hidden_size):
        raise ValueError(f"gallery matrix {tuple(gallery.shape)} does not match {len(names)} images")
    records = []
    for start, stop in chunks(len(queries), batch):
        rows = queries[start:stop]
        vectors = model.encode_query([bench.image_paths[q.reference] for q in rows],
                                     [q.caption for q in rows])
        scores = vectors @ gallery.T
        for offset, query in enumerate(rows):
            records.append(rank_query(query, names, scores[offset].float().cpu(), index))
    return summarize(dataset, records)


def run(args):
    device = torch.device("cuda", 0)
    if not torch.cuda.is_available():
        raise RuntimeError("this entry trains, a CUDA device is required")
    if args.max_pixels < 256:
        raise ValueError("--max-pixels counts 32x32 image tokens; 256 is the floor")
    qwen_model.MAX_PIXELS = int(args.max_pixels) * 32 ** 2

    bench = load_split(args.data_root, args.dataset, "train")
    queries, names, category_ids = training_pool(bench, args.category)
    check_budget(bench, names, args.batch, qwen_model.MAX_PIXELS,
                 f"{args.dataset}/{args.category}")
    if args.limit:
        queries = queries[:args.limit]
    if args.queue >= len(queries):
        raise ValueError("queue larger than the training set")

    model = TailLoRA(args.model_path, blocks=args.blocks, rank=args.rank, alpha=args.alpha).to(device)
    model.train()
    trainable = model.trainable_parameters()
    if not trainable:
        raise RuntimeError("no trainable parameter: LoRA injection failed")
    print(model.describe(), flush=True)

    destination = args.runs / "cir2" / f"{args.dataset}_{args.category}" / args.run
    destination.mkdir(parents=True, exist_ok=True)
    state_path = destination / "state.pt"
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(queries) / args.batch)
    total = steps_per_epoch * args.epochs
    warmup = max(1, int(total * args.warmup_ratio))
    start_epoch, start_step, history = 0, 0, []
    queue = NegativeQueue(args.queue, model.hidden_size, device)
    momentum = None
    if args.momentum > 0:
        # The queue only makes sense with keys that live in one slowly moving space. Without this
        # momentum copy the stored vectors are stale by hundreds of updates and act as harm.
        momentum = TailLoRA(args.model_path, blocks=args.blocks, rank=args.rank,
                            alpha=args.alpha).to(device)
        momentum.load_state_dict(model.state_dict())
        momentum.requires_grad_(False)
        momentum.eval()
        print(f"momentum encoder enabled, decay={args.momentum}", flush=True)
    if state_path.is_file() and not args.clean:
        saved = torch.load(state_path, map_location="cpu", weights_only=False)
        # Adapter-only checkpoints: the frozen 2B is never written, so a save is megabytes, not
        # gigabytes, and a mismatch in adapter keys is reported instead of silently ignored.
        model.load_adapter_state(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        queue.values.copy_(saved["queue_values"].to(device))
        queue.filled, queue.pointer = saved["queue_filled"], saved["queue_pointer"]
        start_epoch, start_step = saved["epoch"], saved["step"]
        history = saved["history"]
        print(f"resumed from epoch {start_epoch} step {start_step}", flush=True)

    log = (destination / "log.csv").open("a", newline="")
    writer = csv.writer(log)
    if log.tell() == 0:
        writer.writerow(["step", "epoch", "loss", "seconds"])
    best = {}
    for epoch in range(start_epoch, args.epochs):
        order = torch.randperm(len(queries), generator=torch.Generator().manual_seed(42 + epoch)).tolist()
        ordered = [queries[i] for i in order]
        ordered_ids = [int(category_ids[i]) for i in order] if category_ids is not None else None
        started = time.time()
        for step in range(start_step if epoch == start_epoch else 0, steps_per_epoch):
            rows = ordered[step * args.batch:(step + 1) * args.batch]
            if len(rows) < 2:
                continue
            fraction = (epoch * steps_per_epoch + step) / max(1, total)
            if step < warmup:
                scale = (step + 1) / warmup
            else:
                scale = 0.5 * (1.0 + math.cos(math.pi * (fraction - args.warmup_ratio) /
                                              max(1e-6, 1.0 - args.warmup_ratio)))
            for group in optimizer.param_groups:
                group["lr"] = args.lr * scale
            query_vectors = model.encode_query([bench.image_paths[q.reference] for q in rows],
                                               [q.caption for q in rows])
            if momentum is None:
                target_vectors = model.encode_gallery([bench.image_paths[q.target] for q in rows])
            else:
                # no_grad, not inference_mode: these tensors are saved for the backward pass of
                # the query side, which inference tensors refuse.
                with torch.no_grad():
                    target_vectors = momentum.encode_gallery(
                        [bench.image_paths[q.target] for q in rows]).clone()
            same = None
            if ordered_ids is not None:
                block = torch.tensor(ordered_ids[step * args.batch:(step + 1) * args.batch],
                                     device=device)
                same = block[:, None].eq(block[None, :])
            loss = contrastive(query_vectors, target_vectors, queue, args.temperature, same)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at epoch {epoch} step {step}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            if momentum is not None:
                ema_update(model, momentum, args.momentum)
            queue.push(target_vectors)
            history.append(float(loss.detach()))
            writer.writerow([epoch * steps_per_epoch + step, epoch, f"{float(loss.detach()):.5f}",
                             f"{time.time() - started:.1f}"])
            if step % 25 == 0:
                print(f"epoch {epoch} step {step}/{steps_per_epoch} "
                      f"loss={float(loss.detach()):.4f} lr={optimizer.param_groups[0]['lr']:.2e}", flush=True)
            if args.save_every and step and step % args.save_every == 0:
                save(state_path, model, optimizer, queue, epoch, step + 1, history)
        start_step = 0
        save(state_path, model, optimizer, queue, epoch + 1, 0, history)
        log.flush()
        model.eval()
        val = load_split(args.data_root, args.dataset, "val")
        model.train()
        if args.category == "all":
            per, best = evaluate_every_category(model, val, args, device)
            write_json(destination / f"eval_epoch{epoch}.json", dict(metrics=best, per_category=per))
        else:
            val_queries, val_names, _ = training_pool(val, args.category)
            metrics = evaluate(model, val, val_queries, val_names, args.batch, device,
                               args.temperature, args.dataset)
            best = metrics["metrics"]
            write_json(destination / f"eval_epoch{epoch}.json",
                       dict(metrics=best, queries=metrics["queries"]))
        model.train()
        print(f"epoch {epoch} end | val {args.category}: "
              f"{ {k: round(v, 2) for k, v in best.items()} }", flush=True)
    write_json(destination / "summary.json",
               dict(blocks=args.blocks, rank=args.rank, batch=args.batch, queue=args.queue,
                    epochs=args.epochs, max_pixels=args.max_pixels, lr=args.lr,
                    momentum=args.momentum,
                    metrics=best, steps=len(history)))
    log.close()


def save(path, model, optimizer, queue, epoch, step, history):
    torch.save(dict(model=model.adapter_state(), optimizer=optimizer.state_dict(),
                    queue_values=queue.values.cpu(), queue_filled=queue.filled,
                    queue_pointer=queue.pointer, epoch=epoch, step=step, history=history), path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="fashioniq", choices=("fashioniq", "cirr"))
    parser.add_argument("--category", default="dress")
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    parser.add_argument("--run", default="q0")
    parser.add_argument("--blocks", type=int, default=8)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=int, default=16)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--queue", type=int, default=0, help="extra negatives kept from recent steps")
    parser.add_argument("--momentum", type=float, default=0.0,
                        help="EMA decay for the key encoder; required for a queue to be meaningful")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--max-pixels", type=int, default=1024, help="image token cap, in 32x32 units")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.warmup_ratio < 1:
        parser.error("--warmup-ratio must be in [0, 1)")
    if args.batch < 2:
        parser.error("--batch must be at least 2 so that a batch contains a negative")
    run(args)


if __name__ == "__main__":
    main()
