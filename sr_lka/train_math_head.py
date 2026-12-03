"""Train a small edit-plane or free retrieval head on frozen layer-28 features."""

import argparse
import math
from pathlib import Path
import time

from filelock import FileLock
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from tqdm import tqdm

from data import load_split
from gallery_cache import shard_file, shards
from metrics import PROTOCOL, scope_signature, summarize
from runtime import (atomic_file, digest_file, distributed, inputs_signature, read_json, save_tensor,
                     stage_directory, synchronize, write_json)
from sr_lka.cache import _ranges
from sr_lka.edit_plane import _outside
from sr_lka.gallery_objective import GalleryObjective
from sr_lka.math_val_cache import BATCH, load_val_features, rank_vectors
from sr_lka.probe_geometry import read_rows
from sr_lka.probe_readout import read_query_states
from sr_lka.provenance import package_sources


class RetrievalHead(nn.Module):
    """Both variants spend the same number of parameters on a vector and a scalar."""
    def __init__(self, hidden, width, structure):
        super().__init__()
        self.structure = structure
        self.scale = math.sqrt(hidden)
        self.project = nn.Linear(3 * hidden, width)
        self.readout = nn.Linear(width, hidden + 1)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(self, query, reference, text):
        q = F.normalize(query, dim=-1)
        r = F.normalize(reference, dim=-1)
        features = torch.cat((q, r, F.normalize(text, dim=-1)), dim=1)
        raw = self.readout(F.gelu(self.project(features * self.scale)))
        residual, gain = raw[:, :-1] / self.scale, raw[:, -1:].tanh()
        if self.structure == 'plane':
            tangent = (q * r).sum(1, keepdim=True) * q - r
            tangent = tangent - (tangent * q).sum(1, keepdim=True) * q
            length = tangent.norm(dim=1, keepdim=True)
            v = torch.where(length > 1e-6, tangent / length.clamp_min(1e-6), 0.)
            angle = (math.pi / 2) * gain * (length > 1e-6)
            update = angle.cos() * q + angle.sin() * v + _outside(residual, q, v)
        else:
            # A scalar sets native-query retention and the bottleneck vector can point anywhere.
            update = gain.exp() * q + residual
        return F.normalize(torch.where(text.ne(0).any(1, keepdim=True), update, q), dim=1)


def pooled_training(args, bench, cache, identity, rank):
    root = cache.parents[3] / 'cache/math-head'
    source = package_sources('probe_readout.py', 'probe_geometry.py')
    key = dict(raw_config=digest_file(cache / 'config.json'), source=source, scope=scope_signature(bench))
    name = root / 'layer28-train-means.pt'
    names = list(dict.fromkeys(s for row in bench.queries for s in (row.reference, row.target)))
    if rank == 0:
        if identity['inputs'] != inputs_signature(args, bench):
            raise ValueError('Current training annotations or input images differ from the raw training cache')
        root.mkdir(parents=True, exist_ok=True)
        with FileLock(root / 'layer28.lock'):
            if not name.exists():
                width, hidden = identity['batch_size'], identity['hidden_size']
                images = read_rows(cache / 'image_summaries', 'embedding', names, list(range(len(names))),
                                   _ranges(len(names), width), (hidden,))
                q, text, _ = read_query_states(cache / 'raw/queries', bench.queries,
                                               list(range(len(bench.queries))), width, hidden)
                if (not all(torch.isfinite(value).all() for value in (images, q, text))
                        or images.norm(dim=1).eq(0).any() or q.norm(dim=1).eq(0).any()):
                    raise ValueError('Training features contain nonfinite values or zero native vectors')
                save_tensor(name, dict(identity=key, images=images, q=q, text=text))
    synchronize()
    data = torch.load(name, map_location='cpu', weights_only=True, mmap=True)
    if (data['identity'] != key or data['images'].shape != (len(names), identity['hidden_size'])
            or data['q'].shape != (len(bench.queries), identity['hidden_size']) or data['q'].shape != data['text'].shape):
        raise ValueError(f'Pooled training features differ from the raw cache: {name}')
    return names, data


def training_examples(args, bench, cache, identity, rank, device):
    names, data = pooled_training(args, bench, cache, identity, rank)
    indices = {row.key: i for i, row in enumerate(bench.queries)}
    rows = load_split(args.data_root, args.dataset, 'train', args.limit).queries if args.limit else bench.queries
    selected = [indices[row.key] for row in rows]
    objective = GalleryObjective(bench, rows, names, F.normalize(data['images'].to(device), dim=1))
    return data['q'][selected].to(device), data['text'][selected].to(device), objective


def plot_loss(history, path):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot([r['epoch'] for r in history], [r['loss'] for r in history], marker='o')
    ax.set(xlabel='Epoch', ylabel='Training cross-entropy')
    fig.tight_layout()
    with atomic_file(path, 'wb') as handle:
        fig.savefig(handle, format='png', dpi=140)
    plt.close(fig)


def train(args, path, bench, cache, identity, rank, world, device):
    q, text, data = training_examples(args, bench, cache, identity, rank, device)
    if len(data.target) < args.batch_size:
        raise ValueError('Training requires at least one global batch of selected queries')
    hidden = identity['hidden_size']
    torch.manual_seed(args.seed)
    head = RetrievalHead(hidden, args.width, args.structure).to(device)
    model = DistributedDataParallel(head, device_ids=[device.index]) if world > 1 else head
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=.01)
    steps = math.ceil(len(data.target) / args.batch_size)
    total = args.epochs * steps
    warm = int(.05 * total)
    def rate(i):
        if i < warm:
            return (i+1) / warm
        return .5 * (1 + math.cos(math.pi * (i - warm) / (total - warm)))
    lr = torch.optim.lr_scheduler.LambdaLR(opt, rate)
    ckpt = path / 'checkpoint.pt'
    history = []
    if ckpt.exists():
        state = torch.load(ckpt, weights_only=True, map_location='cpu')
        head.load_state_dict(state['head'])
        opt.load_state_dict(state['optimizer'])
        lr.load_state_dict(state['schedule'])
        history = state['history']
    torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(len(history), args.epochs):
        torch.cuda.synchronize(device)
        begin = time.perf_counter()
        sums = torch.zeros((), device=device)
        order = torch.randperm(len(data.target), generator=torch.Generator().manual_seed(args.seed + epoch)).to(device)
        for a, b in tqdm(shards(len(order), args.batch_size), total=steps, desc=f'Train {epoch+1}/{args.epochs}',
                         disable=rank != 0):
            batch = order[a:b]
            local = batch[rank::world]
            encoded = model(q[local], data.gallery[data.ref[local]], text[local])
            loss_sum = data.loss_sum(encoded, local, batch, args.objective, args.temperature)
            opt.zero_grad(set_to_none=True)
            (loss_sum * (world / len(batch))).backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            lr.step()
            sums += loss_sum.detach()
        if world > 1:
            dist.all_reduce(sums)
        torch.cuda.synchronize(device)
        value = float(sums / len(order))
        if not math.isfinite(value):
            raise FloatingPointError(f'Nonfinite epoch loss at epoch {epoch+1}')
        history.append(dict(epoch=epoch+1, loss=value, seconds=time.perf_counter()-begin))
        if rank == 0:
            print(history[-1], flush=True)
            save_tensor(ckpt, dict(head=head.state_dict(), optimizer=opt.state_dict(), schedule=lr.state_dict(),
                                   history=history))
            write_json(path / 'history.json', history)
        synchronize()
    if rank == 0:
        write_json(path / 'timing.json', dict(train_queries=len(data.target), train_gallery=data.gallery_counts,
                   epochs=args.epochs, optimizer_steps=steps*args.epochs, train_seconds=sum(r['seconds'] for r in history),
                   peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 2**20,
                   trainable_parameters=sum(p.numel() for p in head.parameters())))
        plot_loss(history, path / 'loss.png')
        # Publish the finished model only after the training history, timing and curve are available.
        save_tensor(path / 'adapter.pt', dict(head={k: v.cpu() for k, v in head.state_dict().items()},
                    structure=args.structure, hidden=hidden, width=args.width, dataset=args.dataset,
                    base_model=identity['base_model'], layer=28))


@torch.inference_mode()
def validate(args, root, run_dir, rank, world, device):
    checkpoint = run_dir / 'train/math_head/adapter.pt'
    bench = load_split(args.data_root, args.dataset, 'val')
    config = dict(dataset=args.dataset, run=args.run, mode='math_head', structure=args.structure,
                  objective=args.objective, split='val', limit=0, protocol=PROTOCOL, batch_size=BATCH,
                  adapter_sha256=digest_file(checkpoint), scope_sha256=scope_signature(bench),
                  val_features=digest_file(root / 'main/analysis/sr_lka/math-val-features/config.json'),
                  source=package_sources('train_math_head.py', 'math_val_cache.py', 'edit_plane.py'))
    dest = run_dir / 'eval/math_head/val/all'
    with stage_directory(dest, config, args.clean, rank):
        if (dest / 'metrics.json').is_file():
            return
        q, text, images, meta = load_val_features(args.output_root, args.dataset, bench)
        fit = torch.load(checkpoint, weights_only=True, map_location='cpu')
        if fit['base_model'] != meta['gallery']['base_model'] or fit['dataset'] != args.dataset:
            raise ValueError('Training and validation use different frozen models or datasets')
        head = RetrievalHead(fit['hidden'], fit['width'], fit['structure']).to(device).eval()
        head.load_state_dict(fit['head'])
        # Save query vectors in stable contiguous shards. Each rank handles separate held-out batches.
        for a, b in tqdm(list(shards(len(q), args.batch_size, rank, world)), desc='Encode validation head',
                         disable=rank != 0):
            file = shard_file(dest / 'queries', a, b, 'pt')
            if file.is_file():
                continue
            ref = torch.stack([images[row.reference] for row in bench.queries[a:b]])
            vec = head(q[a:b].to(device), ref.to(device), text[a:b].to(device))
            save_tensor(file, dict(ids=[row.key for row in bench.queries[a:b]], vectors=vec.cpu()))
        synchronize()
        if rank == 0:
            parts = []
            for a,b in shards(len(q), args.batch_size):
                part = torch.load(shard_file(dest / 'queries', a, b, 'pt'), weights_only=True, map_location='cpu')
                if part['ids'] != [r.key for r in bench.queries[a:b]]:
                    raise ValueError('Validation query IDs differ from the frozen output shards')
                parts.append(part['vectors'])
            records = rank_vectors(bench, torch.cat(parts), images)
            for a,b in shards(len(q), BATCH):
                write_json(shard_file(dest / 'rankings', a, b, 'json'), records[a:b])
            context = dict(dataset=args.dataset, split='val', scope_sha256=config['scope_sha256'], partial=False,
                           protocol=PROTOCOL, method_label=f'{args.structure} + {args.objective}', queries=len(q))
            stats = summarize(args.dataset, records)
            write_json(dest / 'report_context.json', context)
            write_json(dest / 'metrics.json', {**context, **stats})
            print('Full validation', stats['metrics'], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, choices=['cirr','fashioniq'])
    parser.add_argument('--structure', required=True, choices=['free','plane'])
    parser.add_argument('--objective', required=True, choices=['batch','gallery'])
    parser.add_argument('--run')
    parser.add_argument('--data-root', type=Path, default=Path('../CIR_data/datasets'))
    parser.add_argument('--output-root', type=Path, default=Path('../CIR_data/runs'))
    parser.add_argument('--width', type=int, default=256)
    parser.add_argument('--batch-size', type=int, default=256, help='Global batch size across workers')
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--seed', type=int, default=42, help='Model initialization and training batch order.')
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--temperature', type=float, default=.05)
    parser.add_argument('--limit', type=int, default=0, help='Training queries only. Validation always uses all queries.')
    parser.add_argument('--clean', action='store_true')
    args = parser.parse_args()
    if args.run is None:
        suffix = '' if args.seed == 42 else f'_seed{args.seed}'
        args.run = f'math_{args.structure}_{args.objective}{suffix}'
    if (args.run in {'.','..'} or Path(args.run).name != args.run or min(args.width, args.epochs) < 1
            or args.batch_size < 2 or args.limit < 0 or not all(math.isfinite(x) and x>0 for x in (args.lr,args.temperature))):
        parser.error('Invalid run, training count, batch size or optimizer settings.')
    with distributed() as (rank, world, device):
        if args.batch_size % world:
            parser.error('The global batch must be divisible by the worker count')
        root = args.output_root / args.dataset
        run_dir = root / args.run
        cache = root / 'main/cache/sr_lka/layer-28/all'
        identity = read_json(cache / 'config.json')
        if identity['layer'] != 28 or identity['kind'] != 'sr_lka_raw':
            raise ValueError('Expected the raw training cache of layer 28')
        bench = load_split(args.data_root, args.dataset, 'train')
        config = dict(dataset=args.dataset, run=args.run, split='train', seed=args.seed, structure=args.structure,
                      objective=args.objective, width=args.width, lr=args.lr, temperature=args.temperature,
                      global_batch=args.batch_size, epochs=args.epochs, limit=args.limit, world=world,
                      raw_train_cache=digest_file(cache / 'config.json'), train_scope=scope_signature(bench),
                      source=package_sources('train_math_head.py','edit_plane.py','probe_readout.py','probe_geometry.py',
                                             'gallery_objective.py', 'mining.py'))
        with stage_directory(run_dir / 'train/math_head', config, args.clean, rank):
            if not (run_dir / 'train/math_head/adapter.pt').is_file():
                train(args, run_dir / 'train/math_head', bench, cache, identity, rank, world, device)
        validate(args, root, run_dir, rank, world, device)


if __name__ == '__main__':
    main()
