"""Predict training-image patch-distribution changes as auxiliary supervision for the retrieval head."""

import argparse
import math
from pathlib import Path
import random
import time

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from tqdm import tqdm

from data import load_split
from gallery_cache import shards
from metrics import scope_signature
from runtime import digest_file, distributed, read_json, save_tensor, stage_directory, synchronize, write_json
from sr_lka.patch_mean_cache import load_patch_means
from sr_lka.probe_readout import shuffle_by_category
from sr_lka.provenance import package_sources
from sr_lka.train_math_head import RetrievalHead, plot_loss, training_examples, validate


class StudentWithTeacher(nn.Module):
    """Tap the actual plane head's post-GELU bottleneck without a second student forward pass."""
    def __init__(self, hidden, width, profile_dim):
        super().__init__()
        self.student = RetrievalHead(hidden, width, 'plane')
        self.predict_profile = nn.Linear(width, profile_dim, bias=False)

    def forward(self, q, r, text):
        captured = []
        hook = self.student.readout.register_forward_pre_hook(lambda _, inputs: captured.append(inputs[0]))
        try:
            query = self.student(q, r, text)
        finally:
            hook.remove()
        return query, self.predict_profile(captured[0])


def profile_targets(rows, objective, profiles, teacher, device):
    # Kernel-mean differences summarize distributions of independent patches. No patch indices are aligned.
    phi = profiles.to(device)
    delta = phi[objective.target] - phi[objective.ref]
    norm = delta.norm(dim=1)
    valid = norm > 1e-12
    active = valid.nonzero().flatten()
    if not len(active):
        raise ValueError('All selected training images have zero patch-profile change')
    donors = torch.arange(len(rows), device=device)
    if teacher == 'permute':
        chosen = [rows[i] for i in active.tolist()]
        order = shuffle_by_category(chosen, random.Random(42))
        donors[active] = active[order]
    metadata = dict(training_queries=len(rows), valid_differences=len(active), zero_differences=len(rows)-len(active),
                    mean_difference_norm=float(norm[valid].mean()), fixed_active_labels=int((donors[active] == active).sum()),
                    same_reference_active_labels=int((objective.ref[donors[active]] == objective.ref[active]).sum()),
                    profile_dimension=phi.size(1), donor_indices=donors.cpu().tolist())
    return F.normalize(delta, dim=1), valid, donors, metadata


def optimize(args, stage, bench, cache, identity, profiles, image_ids, rank, world, device):
    q, text, objective = training_examples(args, bench, cache, identity, rank, device)
    expected_ids = list(dict.fromkeys(name for row in bench.queries for name in (row.reference, row.target)))
    if image_ids != expected_ids:
        raise ValueError('Patch profiles and native training gallery have different image orders')
    rows = load_split(args.data_root, args.dataset, 'train', args.limit).queries if args.limit else bench.queries
    if len(rows) < args.batch_size:
        raise ValueError('Select at least one global training batch')
    labels, valid, donors, details = profile_targets(rows, objective, profiles, args.teacher, device)
    if rank == 0:
        write_json(stage / 'teacher_targets.json', details)
    # The original student consumes exactly the same seed sequence as the no-teacher baseline.
    torch.manual_seed(42)
    head = StudentWithTeacher(identity['hidden_size'], args.width, labels.size(1)).to(device)
    model = DistributedDataParallel(head, device_ids=[device.index]) if world > 1 else head
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=.01)
    steps = math.ceil(len(rows)/args.batch_size)
    total, warm = args.epochs*steps, int(.05*args.epochs*steps)
    def lr_factor(i):
        if i < warm:
            return (i+1) / warm
        return .5 * (1 + math.cos(math.pi * (i-warm)/(total-warm)))
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    checkpoint = stage / 'checkpoint.pt'
    history = []
    if checkpoint.is_file():
        payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
        head.load_state_dict(payload['all_weights'])
        optimizer.load_state_dict(payload['optimizer'])
        schedule.load_state_dict(payload['schedule'])
        history = payload['history']
    torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(len(history), args.epochs):
        torch.cuda.synchronize(device)
        started = time.perf_counter()
        order = torch.randperm(len(rows), generator=torch.Generator().manual_seed(42+epoch)).to(device)
        sums = q.new_zeros(3)
        for a, b in tqdm(shards(len(rows), args.batch_size), total=steps, disable=rank!=0,
                         desc=f'Patch supervision {epoch+1}/{args.epochs}'):
            batch = order[a:b]
            local = batch[rank::world]
            vec, predicted = model(q[local], objective.gallery[objective.ref[local]], text[local])
            retrieval = objective.loss_sum(vec, local, batch, 'gallery', args.temperature)
            pred = F.normalize(predicted, dim=1)
            similarity = (pred * labels[donors[local]]).sum(1)
            auxiliary = ((1 - similarity) * valid[local]).sum()
            # The permutation moves only nonzero changes; both arms keep identical active rows and loss scales.
            loss = world * (retrieval/len(batch) + args.teacher_weight*auxiliary/valid[batch].sum().clamp_min(1))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            real_cos = ((pred.detach() * labels[local]).sum(1) * valid[local]).sum()
            sums += torch.stack((retrieval.detach(), auxiliary.detach(), real_cos))
        if world > 1:
            dist.all_reduce(sums)
        torch.cuda.synchronize(device)
        ce = float(sums[0]/len(rows))
        auxiliary = float(sums[1]/details['valid_differences'])
        value = ce + args.teacher_weight*auxiliary
        if not math.isfinite(value):
            raise FloatingPointError(f'Nonfinite patch-teacher objective in epoch {epoch+1}')
        history.append(dict(epoch=epoch+1, loss=value, gallery_ce=ce, teacher_loss=auxiliary,
                            assigned_profile_cosine=1-auxiliary, real_profile_cosine=float(sums[2]/details['valid_differences']),
                            seconds=time.perf_counter()-started))
        if rank == 0:
            save_tensor(checkpoint, dict(all_weights=head.state_dict(), optimizer=optimizer.state_dict(),
                                         schedule=schedule.state_dict(), history=history))
            write_json(stage/'history.json', history)
            print(history[-1], flush=True)
        synchronize()
    if rank == 0:
        plot_loss(history, stage/'loss.png')
        student_count = sum(p.numel() for p in head.student.parameters())
        teacher_count = sum(p.numel() for p in head.predict_profile.parameters())
        write_json(stage/'timing.json', dict(train_queries=len(rows), train_gallery=objective.gallery_counts,
                   epochs=args.epochs, optimizer_steps=steps*args.epochs, train_seconds=sum(h['seconds'] for h in history),
                   peak_allocated_mib=torch.cuda.max_memory_allocated(device)/2**20, trainable_parameters=student_count+teacher_count,
                   inference_parameters=student_count, training_only_parameters=teacher_count))
        # The retrieval checkpoint contains only the original plane head. Validation never reads target profiles.
        save_tensor(stage/'adapter.pt', dict(head={k: v.cpu() for k,v in head.student.state_dict().items()},
                    structure='plane', hidden=identity['hidden_size'], width=args.width, dataset=args.dataset,
                    base_model=identity['base_model'], layer=28))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['cirr','fashioniq'], required=True)
    parser.add_argument('--teacher', choices=['real','permute'], required=True)
    parser.add_argument('--teacher-weight', type=float, default=.5)
    parser.add_argument('--width', type=int, default=256)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--temperature', type=float, default=.05)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--data-root', type=Path, default=Path('../CIR_data/datasets'))
    parser.add_argument('--output-root', type=Path, default=Path('../CIR_data/runs'))
    parser.add_argument('--run')
    parser.add_argument('--clean', action='store_true')
    parser.add_argument('--eval-only', action='store_true', help='Evaluate the exported plane head without reading training data or profiles.')
    args = parser.parse_args()
    args.run = args.run or f'math_patch_{args.teacher}'
    args.structure, args.objective = 'plane', 'gallery'
    if (args.run in {'.','..'} or Path(args.run).name != args.run or min(args.epochs,args.width) < 1
            or args.limit < 0 or args.batch_size < 2 or not math.isfinite(args.teacher_weight) or args.teacher_weight < 0
            or not all(math.isfinite(x) and x > 0 for x in (args.lr,args.temperature))):
        parser.error('Invalid run, global batch or optimizer settings')
    with distributed() as (rank, world, device):
        if args.batch_size % world:
            parser.error('The global batch must be divisible by the worker count')
        root = args.output_root / args.dataset
        run = root / args.run
        if args.eval_only:
            validate(args, root, run, rank, world, device)
            return
        stage = run / 'train/math_head'
        bench = load_split(args.data_root,args.dataset,'train')
        cache = root / 'main/cache/sr_lka/layer-28/all'
        identity = read_json(cache/'config.json')
        if identity['kind'] != 'sr_lka_raw' or identity['layer'] != 28:
            raise ValueError('Expected the raw layer-28 training cache')
        profile_dir = root / 'main/cache/math-patch-means/layer-28-rff256'
        profile_identity = {file: digest_file(profile_dir/file) for file in ('config.json','verified.json')}
        config = dict(dataset=args.dataset, run=args.run, structure='plane', objective='gallery', split='train',
                      seed=42, teacher=args.teacher, teacher_weight=args.teacher_weight, width=args.width,
                      global_batch=args.batch_size, epochs=args.epochs, lr=args.lr, temperature=args.temperature,
                      limit=args.limit, world=world, raw_train_cache=digest_file(cache/'config.json'),
                      train_scope=scope_signature(bench), profiles=profile_identity,
                      source=package_sources('train_patch_teacher.py','patch_mean_cache.py','train_math_head.py','edit_plane.py',
                                             'gallery_objective.py','probe_readout.py','mining.py'))
        with stage_directory(stage, config, args.clean, rank):
            if not (stage/'adapter.pt').is_file():
                image_ids, profiles, _ = load_patch_means(args.output_root, args.dataset, bench)
                optimize(args, stage, bench, cache, identity, profiles, image_ids, rank, world, device)
        validate(args, root, run, rank, world, device)


if __name__ == '__main__':
    main()
