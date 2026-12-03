"""Train the dual-view retrieval head on frozen train features, or package the measured checkpoint."""

import math
import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn import functional as F
from tqdm import tqdm

from data import load_split
from gallery_cache import shard_file, shards
from metrics import scope_signature
from model import CIRModel
from runtime import (arguments, digest_file, distributed, experiment_dir, inputs_signature, model_signature,
                     read_json, save_tensor, stage_directory, synchronize, write_json)
from sr_lka.dual_view import TextViewHead, text_unit
from sr_lka.features import load_tensor, training_features
from sr_lka.gallery_objective import GalleryObjective
from sr_lka.model import WeightedPlane
from sr_lka.train import plot_loss


def publish(dest, dataset, signature, global_head, view_head, beta):
    args = dict(mode='sr_lka', architecture='dual_view', layer=14,
                dim=global_head.plane.project.out_features, score_width=global_head.score.in_features,
                rank=view_head.image.out_features, beta=beta)
    weights = {name: {key: value.detach().cpu() for key, value in head.state_dict().items()}
               for name, head in [('global_head', global_head), ('view_head', view_head)]}
    save_tensor(dest / 'adapter.pt', dict(dataset=dataset, base_model=signature, model_args=args, weights=weights))


def package_measured(args, dest):
    root = args.output_root / args.dataset
    previous = root / 'sr_lka_tokens/train/sr_lka'
    experiment = args.output_root / '_checks/upgrade_text_view' / args.dataset / 'both'
    cfg = read_json(experiment / 'config.json')
    old_file, view_file = previous / 'adapter.pt', experiment / 'checkpoint.pt'
    old, saved = load_tensor(old_file), load_tensor(view_file)
    global_cfg = read_json(previous / 'config.json')
    if (cfg['view'] != 'both' or cfg['dataset'] != args.dataset or old['dataset'] != args.dataset
            or old['model_args']['architecture'] != 'aligned_tokens' or cfg['adapter_sha'] != digest_file(old_file)
            or cfg['train_scope'] != global_cfg['train_scope'] or old['base_model'] != global_cfg['base_model']
            or [r['epoch'] for r in saved['history']] != list(range(1, cfg['epochs'] + 1))):
        raise ValueError('The measured dual-view weights do not match a complete fit with this global head')
    hidden = saved['head']['image.weight'].size(1)
    old_args = old['model_args']
    global_head = WeightedPlane(hidden, old_args['dim'], old_args['score_width'])
    view_head = TextViewHead(hidden, cfg['rank'])
    global_head.load_state_dict(old['weights']['adapter'])
    view_head.load_state_dict(saved['head'])
    manifest = dict(dataset=args.dataset, architecture='dual_view', train_scope=cfg['train_scope'],
                    base_model=old['base_model'], global_sha=cfg['adapter_sha'], view_config=cfg,
                    measured_sha=digest_file(view_file))
    with stage_directory(dest, manifest, args.clean, 0):
        publish(dest, args.dataset, old['base_model'], global_head, view_head, cfg['beta'])
        write_json(dest / 'history.json', saved['history'])
        plot_loss(saved['history'], dest / 'loss.png')
    print(f'Packaged both trained heads: {dest / "adapter.pt"}', flush=True)


def train_text(args, bench, signature, rank, world, device):
    root = args.output_root / args.dataset / 'cache/sr_lka/dual_view_text/train'
    root = root / ('all' if not args.limit else f'first-{args.limit}')
    scope = scope_signature(bench)
    cfg = dict(scope=scope, base_model=signature, batch=128, backend='bf16-sdpa',
               text_source=digest_file(Path(__file__).with_name('dual_view.py')))
    # Each rank owns disjoint fixed shards; the cache remains reusable across DDP launch sizes.
    with stage_directory(root, cfg, False, rank):
        model = None
        for a, b in tqdm(shards(len(bench.queries), 128, rank, world), desc='Cache pure-text edits',
                         disable=rank != 0):
            path = shard_file(root / 'queries', a, b, 'pt')
            if not path.is_file():
                if model is None:
                    model = CIRModel(args.model_path).to(device).eval()
                rows = bench.queries[a:b]
                with torch.no_grad():
                    vec = text_unit(model, [q.caption for q in rows])
                save_tensor(path, dict(keys=[q.key for q in rows], vectors=vec.cpu()))
        del model
        synchronize()
        pieces = []
        for a, b in shards(len(bench.queries), 128):
            part = load_tensor(shard_file(root / 'queries', a, b, 'pt'))
            vec = part['vectors']
            if (part['keys'] != [q.key for q in bench.queries[a:b]] or vec.shape != (b-a, 2048)
                    or vec.dtype != torch.float32 or not vec.isfinite().all()):
                raise ValueError(f'Text-only training features differ at {a}')
            pieces.append(vec)
    return torch.cat(pieces).to(device)


def fit_phase(head, score_rows, objective, args, dest, name, rank, world):
    # Phase 1 reproduces the original aligned-token schedule; phase 2 uses the measured fixed-rate schedule.
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=.01)
    n = len(objective.ref)
    steps = args.epochs * math.ceil(n / args.global_batch)
    warm = int(.05 * steps)
    def rate(step):
        if name == 'view':
            return 1.
        if step < warm:
            return (step + 1) / warm
        return .5 * (1. + math.cos(math.pi * (step - warm) / (steps - warm)))
    schedule = torch.optim.lr_scheduler.LambdaLR(opt, rate)
    path = dest / f'{name}_checkpoint.pt'
    history = []
    if path.is_file():
        saved = load_tensor(path)
        head.load_state_dict(saved['head'])
        opt.load_state_dict(saved['optimizer'])
        schedule.load_state_dict(saved['schedule'])
        history = saved['history']
    for epoch in range(len(history), args.epochs):
        order = torch.randperm(n, generator=torch.Generator().manual_seed(42 + epoch)).to(objective.ref.device)
        accumulated = torch.zeros((), device=objective.ref.device)
        for batch in tqdm(order.split(args.global_batch), desc=f'{name} epoch {epoch + 1}', disable=rank != 0):
            ids = batch[rank::world]
            loss = objective.loss_from_scores(score_rows(ids), ids, args.temperature)
            opt.zero_grad(set_to_none=True)
            (loss / len(batch)).backward()
            if world > 1:
                for param in head.parameters():
                    dist.all_reduce(param.grad)
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            schedule.step()
            accumulated += loss.detach()
        if world > 1:
            dist.all_reduce(accumulated)
        history.append(dict(epoch=epoch + 1, loss=float(accumulated) / n))
        if rank == 0:
            print(name, history[-1], flush=True)
            save_tensor(path, dict(head=head.state_dict(), optimizer=opt.state_dict(),
                                   schedule=schedule.state_dict(), history=history))
        synchronize()
    return history


def train(args, dest, rank, world, device):
    complete = load_split(args.data_root, args.dataset, 'train', show_progress=rank == 0)
    bench = load_split(args.data_root, args.dataset, 'train', args.limit, False) if args.limit else complete
    identity = [model_signature(args.model_path), inputs_signature(args, bench)] if rank == 0 else [None, None]
    if world > 1:
        dist.broadcast_object_list(identity, src=0, device=device)
    signature, inputs = identity
    cfg = dict(dataset=args.dataset, architecture='dual_view', base_model=signature, inputs=inputs,
               train_scope=scope_signature(complete), selected_scope=scope_signature(bench), seed=42, world=world,
               epochs=args.epochs, global_batch=args.global_batch, lr=args.lr, temperature=args.temperature,
               rank=args.rank, beta=args.beta, dim=256, score_width=32, cache_batch_size=args.cache_batch_size,
               source={p: digest_file(Path(__file__).with_name(p)) for p in
                       ('train_dual_view.py', 'model.py', 'dual_view.py', 'features.py', 'encoder.py', 'gallery_objective.py')})
    with stage_directory(dest, cfg, args.clean, rank):
        if (dest / 'adapter.pt').exists():
            return
        names, feat = training_features(args, bench, inputs, signature, rank, world, device)
        gallery = GalleryObjective(complete, bench.queries, names, F.normalize(feat.images, dim=1))
        torch.manual_seed(42)
        global_head = WeightedPlane(feat.query.size(1), 256, 32).to(device)
        def encoded(ids):
            return global_head(feat.query[ids], gallery.gallery[gallery.ref[ids]], *feat.batch(ids)) @ gallery.gallery.T
        first = fit_phase(global_head, encoded, gallery, args, dest, 'global', rank, world)
        queries, words = [], []
        with torch.no_grad():
            for ids in torch.arange(len(bench.queries), device=device).split(128):
                q0, ref = feat.query[ids], gallery.gallery[gallery.ref[ids]]
                edit = global_head.pool_edit(q0, ref, *feat.batch(ids))
                words.append(F.normalize(edit, dim=1))
                queries.append(F.normalize(global_head.plane(q0, ref, edit), dim=1))
        query, words = torch.cat(queries), torch.cat(words)
        del feat
        text = train_text(args, bench, signature, rank, world, device)
        torch.manual_seed(42)
        view = TextViewHead(query.size(1), args.rank).to(device)
        def combined(ids):
            vis = view.visual(gallery.gallery)
            w = view.weights(words[ids], text[ids], vis[gallery.ref[ids]])
            return query[ids] @ gallery.gallery.T + args.beta * (w @ vis.T)
        second = fit_phase(view, combined, gallery, args, dest, 'view', rank, world)
        if rank == 0:
            write_json(dest / 'history.json', dict(global_head=first, view_head=second))
            plot_loss(first, dest / 'global_loss.png')
            plot_loss(second, dest / 'loss.png')
            publish(dest, args.dataset, signature, global_head, view, args.beta)


def main():
    parser = arguments(__doc__)
    parser.set_defaults(run='sr_lka_dual_view')
    parser.add_argument('--from-experiment', action='store_true', help='Package the already trained both-view run.')
    parser.add_argument('--rank', type=int, default=64)
    parser.add_argument('--beta', type=float, default=.1)
    parser.add_argument('--lr', type=float, default=.0003)
    parser.add_argument('--temperature', type=float, default=.05)
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--global-batch', type=int, default=256)
    parser.add_argument('--cache-batch-size', type=int, default=4)
    args = parser.parse_args()
    dest = experiment_dir(args) / 'train/sr_lka'
    if args.from_experiment:
        if args.limit or int(os.environ.get('WORLD_SIZE', 1)) != 1:
            parser.error('Package the complete measured run in a single process')
        package_measured(args, dest)
        return
    if (args.rank < 2 or args.rank % 2 or min(args.epochs, args.global_batch, args.cache_batch_size) < 1
            or not all(math.isfinite(x) and x > 0 for x in (args.lr, args.temperature, args.beta))):
        parser.error('Expected an even rank and positive finite training parameters')
    with distributed() as (rank, world, device):
        train(args, dest, rank, world, device)


if __name__ == '__main__':
    main()
