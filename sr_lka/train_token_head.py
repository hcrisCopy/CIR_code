"""Train a frozen-Base edit-plane head with uniform or query-conditioned text-token pooling."""

import argparse
import math
from pathlib import Path
import time

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from tqdm import tqdm

from data import load_split
from gallery_cache import shard_file, shards
from metrics import PROTOCOL, scope_signature, summarize
from runtime import digest_file, distributed, read_json, save_tensor, stage_directory, synchronize, write_json
from sr_lka.edit_plane import _outside
from sr_lka.math_token_cache import load_packed_tokens
from sr_lka.math_val_cache import BATCH, load_val_features, rank_vectors
from sr_lka.provenance import package_sources
from sr_lka.train_math_head import plot_loss, training_examples


class TokenHead(nn.Module):
    """Dot-product pooling uses the same context key that both variants use for retrieval."""
    def __init__(self, hidden, width, pool):
        super().__init__()
        self.pool = pool
        self.width = width
        self.scale = math.sqrt(hidden)
        self.token = nn.Linear(hidden, width, bias=False)
        self.context = nn.Linear(3 * hidden, width)
        self.fusion = nn.Linear(3 * width, width)
        self.out = nn.Linear(width, hidden + 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, query, reference, tokens, mask, *, diagnostics=False):
        q, r = F.normalize(query, dim=1), F.normalize(reference, dim=1)
        movement = F.normalize(q - r, dim=1)
        key = self.context(torch.cat((q, r, movement), dim=1) * self.scale)
        key = F.layer_norm(key, (self.width,))
        value = self.token(F.normalize(tokens.float(), dim=-1) * self.scale)
        value = F.layer_norm(value, (self.width,))
        count = mask.sum(1, keepdim=True)
        uniform = mask.float() / count.clamp_min(1)
        mean = (value * uniform.unsqueeze(-1)).sum(1)
        weights = uniform
        excess = torch.zeros_like(mean)
        if self.pool == 'attention':
            # FrozenReadout provides only the modification-text span; padded positions have zero mass.
            logits = (value * key.unsqueeze(1)).sum(-1) / math.sqrt(self.width)
            weights = logits.masked_fill(~mask, torch.finfo(logits.dtype).min).softmax(1) * mask
            excess = (value * (weights - uniform).unsqueeze(-1)).sum(1)
        # The uniform control still learns every parameter of the key, token projection, fusion and readout.
        content = F.gelu(self.fusion(torch.cat((key, mean, key * mean), dim=1)))
        raw = self.out(content + key.sigmoid() * excess)
        residual = raw[:, :-1] / self.scale
        tangent = (q * r).sum(1, keepdim=True) * q - r
        tangent = tangent - (tangent * q).sum(1, keepdim=True) * q
        length = tangent.norm(dim=1, keepdim=True)
        v = torch.where(length > 1e-6, tangent / length.clamp_min(1e-6), 0.)
        angle = (math.pi / 2) * raw[:, -1:].tanh() * (length > 1e-6)
        moved = angle.cos() * q + angle.sin() * v + _outside(residual, q, v)
        query = F.normalize(torch.where(count > 0, moved, q), dim=1)
        if not diagnostics:
            return query
        # Compute averages later over nonempty rows only. Uniform pooling gives a fraction of exactly one.
        effective = (count * weights.square().sum(1, keepdim=True)).clamp_min(1e-12).reciprocal()
        stats = torch.cat((count.float(), effective, excess.norm(dim=1, keepdim=True)), dim=1)
        return query, stats


class PackedBatch:
    def __init__(self, packed, bench, selected, device):
        ids = [q.key for q in bench.queries]
        if packed['ids'] != ids:
            raise ValueError('Packed edit-token IDs differ from benchmark query order')
        locations = {key: i for i, key in enumerate(ids)}
        rows = torch.tensor([locations[q.key] for q in selected], dtype=torch.long)
        self.tokens = packed['tokens'].to(device)
        self.starts = packed['offsets'][rows].to(device)
        self.lengths = (packed['offsets'][rows + 1] - packed['offsets'][rows]).to(device)

    def batch(self, rows):
        lengths = self.lengths[rows]
        width = max(1, int(lengths.max())) if len(lengths) else 1
        pos = torch.arange(width, device=self.tokens.device)
        valid = pos[None, :] < lengths[:, None]
        if not len(self.tokens):
            return self.tokens.new_zeros((len(lengths), width, self.tokens.shape[1])), valid
        idx = (self.starts[rows, None] + pos).clamp_max(len(self.tokens) - 1)
        return self.tokens[idx], valid


def token_signature(root, split):
    return digest_file(root / f'main/cache/math-edit-tokens/layer-28/{split}/verified.json')


def optimize(args, dest, bench, cache, identity, rank, world, device):
    q, old_means, objective = training_examples(args, bench, cache, identity, rank, device)
    del old_means
    rows = load_split(args.data_root, args.dataset, 'train', args.limit).queries if args.limit else bench.queries
    if len(rows) < args.batch_size:
        raise ValueError('Select at least one global training batch')
    packed = PackedBatch(load_packed_tokens(args.output_root, args.dataset, 'train', bench), bench, rows, device)
    torch.manual_seed(42)
    head = TokenHead(identity['hidden_size'], args.width, args.pool).to(device)
    network = DistributedDataParallel(head, device_ids=[device.index]) if world > 1 else head
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=.01)
    steps = math.ceil(len(rows) / args.batch_size)
    total = args.epochs * steps
    warmup = int(.05 * total)
    def factor(i):
        if i < warmup:
            return (i + 1) / warmup
        return .5 * (1 + math.cos(math.pi * (i - warmup) / (total - warmup)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
    history = []
    checkpoint = dest / 'checkpoint.pt'
    if checkpoint.is_file():
        saved = torch.load(checkpoint, weights_only=True, map_location='cpu')
        head.load_state_dict(saved['head'])
        optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['schedule'])
        history = saved['history']
    torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(len(history), args.epochs):
        torch.cuda.synchronize(device)
        started = time.perf_counter()
        order = torch.randperm(len(rows), generator=torch.Generator().manual_seed(42 + epoch)).to(device)
        accumulated = q.new_zeros(())
        for a, b in tqdm(shards(len(rows), args.batch_size), total=steps, disable=rank != 0,
                         desc=f'Token head {epoch + 1}/{args.epochs}'):
            batch = order[a:b]
            local = batch[rank::world]
            tokens, mask = packed.batch(local)
            output = network(q[local], objective.gallery[objective.ref[local]], tokens, mask)
            loss = objective.loss_sum(output, local, batch, args.objective, args.temperature)
            optimizer.zero_grad(set_to_none=True)
            (loss * (world / len(batch))).backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            accumulated += loss.detach()
        if world > 1:
            dist.all_reduce(accumulated)
        torch.cuda.synchronize(device)
        epoch_loss = float(accumulated / len(rows))
        if not math.isfinite(epoch_loss):
            raise FloatingPointError(f'Nonfinite token-head loss in epoch {epoch+1}')
        history.append(dict(epoch=epoch + 1, loss=epoch_loss, seconds=time.perf_counter() - started))
        if rank == 0:
            save_tensor(checkpoint, dict(head=head.state_dict(), optimizer=optimizer.state_dict(),
                                         schedule=scheduler.state_dict(), history=history))
            write_json(dest / 'history.json', history)
            print(history[-1], flush=True)
        synchronize()
    if rank == 0:
        plot_loss(history, dest / 'loss.png')
        write_json(dest / 'timing.json', dict(train_queries=len(rows), train_gallery=objective.gallery_counts,
                   optimizer_steps=steps * args.epochs, train_seconds=sum(r['seconds'] for r in history),
                   peak_allocated_mib=torch.cuda.max_memory_allocated(device)/2**20,
                   trainable_parameters=sum(p.numel() for p in head.parameters()), attention_only_parameters=0))
        save_tensor(dest / 'adapter.pt', dict(head={k: v.cpu() for k, v in head.state_dict().items()},
                    pool=args.pool, width=args.width, hidden=identity['hidden_size'], layer=28,
                    dataset=args.dataset, base_model=identity['base_model']))


@torch.inference_mode()
def validate(args, root, run, rank, world, device):
    bench = load_split(args.data_root, args.dataset, 'val')
    checkpoint = run / 'train/math_token/adapter.pt'
    dest = run / 'eval/math_token/val/all'
    schema = dict(dataset=args.dataset, run=args.run, mode='math_token', pool=args.pool, objective=args.objective,
                  split='val', limit=0, protocol=PROTOCOL, scope_sha256=scope_signature(bench), batch_size=BATCH,
                  head_batch=args.batch_size, adapter_sha256=digest_file(checkpoint), val_tokens=token_signature(root, 'val'),
                  val_features=digest_file(root / 'main/analysis/sr_lka/math-val-features/config.json'),
                  source=package_sources('train_token_head.py', 'math_token_cache.py', 'math_val_cache.py', 'edit_plane.py'))
    with stage_directory(dest, schema, args.clean, rank):
        if (dest / 'metrics.json').is_file():
            return
        q, _, images, meta = load_val_features(args.output_root, args.dataset, bench)
        packed = PackedBatch(load_packed_tokens(args.output_root, args.dataset, 'val', bench), bench, bench.queries, device)
        state = torch.load(checkpoint, weights_only=True, map_location='cpu')
        if state['dataset'] != args.dataset or state['base_model'] != meta['gallery']['base_model']:
            raise ValueError('Frozen model or dataset differs between training and validation')
        head = TokenHead(state['hidden'], state['width'], state['pool']).to(device).eval()
        head.load_state_dict(state['head'])
        for a, b in tqdm(list(shards(len(q), args.batch_size, rank, world)), desc='Encode token queries', disable=rank != 0):
            name = shard_file(dest / 'queries', a, b, 'pt')
            if name.is_file():
                continue
            ref = torch.stack([images[row.reference] for row in bench.queries[a:b]]).to(device)
            tokens, mask = packed.batch(torch.arange(a, b, device=device))
            vectors, stats = head(q[a:b].to(device), ref, tokens, mask, diagnostics=True)
            save_tensor(name, dict(ids=[row.key for row in bench.queries[a:b]], vectors=vectors.cpu(), stats=stats.cpu()))
        synchronize()
        if rank == 0:
            vectors, stats = [], []
            for a, b in shards(len(q), args.batch_size):
                part = torch.load(shard_file(dest / 'queries', a, b, 'pt'), weights_only=True, map_location='cpu')
                if part['ids'] != [r.key for r in bench.queries[a:b]]:
                    raise ValueError('Validation shard differs from the official query order')
                vectors.append(part['vectors'])
                stats.append(part['stats'])
            records = rank_vectors(bench, torch.cat(vectors), images)
            for a, b in shards(len(q), BATCH):
                write_json(shard_file(dest / 'rankings', a, b, 'json'), records[a:b])
            measures = torch.cat(stats)
            active = measures[:, 0] > 0
            write_json(dest / 'pool_summary.json', dict(nonempty_edits=int(active.sum()),
                       mean_effective_token_fraction=float(measures[active, 1].mean()) if active.any() else None,
                       mean_excess_norm=float(measures[active, 2].mean()) if active.any() else None))
            context = dict(dataset=args.dataset, split='val', partial=False, scope_sha256=schema['scope_sha256'],
                           protocol=PROTOCOL, queries=len(q), method_label=f'Token {args.pool} + {args.objective}')
            metrics = summarize(args.dataset, records)
            write_json(dest / 'report_context.json', context)
            write_json(dest / 'metrics.json', {**context, **metrics})
            print('Full validation', metrics['metrics'], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, choices=['cirr', 'fashioniq'])
    parser.add_argument('--pool', choices=['attention', 'uniform'], default='attention')
    parser.add_argument('--objective', choices=['gallery', 'batch'], default='gallery')
    parser.add_argument('--data-root', type=Path, default=Path('../CIR_data/datasets'))
    parser.add_argument('--output-root', type=Path, default=Path('../CIR_data/runs'))
    parser.add_argument('--run')
    parser.add_argument('--width', type=int, default=256)
    parser.add_argument('--epochs', type=int, default=24)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--temperature', type=float, default=.05)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--limit', type=int, default=0, help='Training query limit; val uses the complete split.')
    parser.add_argument('--clean', action='store_true')
    args = parser.parse_args()
    args.run = args.run or f'token_{args.pool}_{args.objective}'
    if (Path(args.run).name != args.run or args.run in {'.', '..'} or min(args.epochs, args.width) < 1
            or args.limit < 0 or args.batch_size < 2 or not all(math.isfinite(x) and x > 0 for x in (args.lr,args.temperature))):
        parser.error('Invalid run, global batch or optimizer settings')
    with distributed() as (rank, world, device):
        if args.batch_size % world:
            parser.error('The global batch must be divisible by the worker count')
        root = args.output_root / args.dataset
        run = root / args.run
        bench = load_split(args.data_root, args.dataset, 'train')
        cache = root / 'main/cache/sr_lka/layer-28/all'
        identity = read_json(cache / 'config.json')
        if identity['kind'] != 'sr_lka_raw' or identity['layer'] != 28:
            raise ValueError('Expected a layer-28 native training cache')
        config = dict(dataset=args.dataset, run=args.run, split='train', pool=args.pool, objective=args.objective,
                      width=args.width, epochs=args.epochs, lr=args.lr, temperature=args.temperature, limit=args.limit,
                      global_batch=args.batch_size, world=world, seed=42, train_scope=scope_signature(bench),
                      raw_cache=digest_file(cache/'config.json'), packed_train=token_signature(root,'train'),
                      source=package_sources('train_token_head.py','train_math_head.py','math_token_cache.py',
                                             'gallery_objective.py','edit_plane.py','mining.py'))
        dest = run / 'train/math_token'
        with stage_directory(dest, config, args.clean, rank):
            if not (dest / 'adapter.pt').is_file():
                optimize(args, dest, bench, cache, identity, rank, world, device)
        validate(args, root, run, rank, world, device)


if __name__ == '__main__':
    main()
