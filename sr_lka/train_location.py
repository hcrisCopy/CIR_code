"""Fit the target-location head on training images, or package the measured training weights."""

import hashlib
import inspect
import math
from pathlib import Path
from types import SimpleNamespace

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
from sr_lka.dual_view import TextViewHead
from sr_lka.experiments.complementary_views import coordinates, fit_coordinates
from sr_lka.experiments.conditional_density import image_coordinates
from sr_lka.experiments.vision_view import pool_views
from sr_lka.features import load_tensor, training_features
from sr_lka.gallery_objective import GalleryObjective
from sr_lka.location import TargetLocation, affine_basis
from sr_lka.model import WeightedPlane
from sr_lka.train import plot_loss
from sr_lka.train_dual_view import fit_phase, train as train_query_heads, train_text


def training_visual(args, bench, names, identity, rank, world, device, dest):
    archive = args.output_root / '_checks/upgrade_vision' / args.dataset / 'features/train'
    if not args.limit and (archive / 'config.json').exists():
        cfg = read_json(archive / 'config.json')
        expected = dict(dataset=args.dataset, split='train', scope=scope_signature(bench),
                        inputs=identity[1], base_model=identity[0],
                        readout=hashlib.sha256(inspect.getsource(pool_views).encode()).hexdigest(),
                        model_source=digest_file(Path(__file__).resolve().parents[1] / 'model.py'))
        if (any(cfg.get(k) != v for k, v in expected.items()) or
                not isinstance(cfg.get('file_rows'), int) or cfg['file_rows'] <= 0):
            raise ValueError('Stored visual means refer to different inputs, a different model or readout')
        if rank == 0:
            print(f'Reusing verified visual means from {archive} (extraction batch {cfg["batch_size"]})', flush=True)
            write_json(dest / 'visual_source.json', dict(cache=str(archive.relative_to(args.output_root)),
                       config_sha256=digest_file(archive / 'config.json'), extraction_batch=cfg['batch_size']))
        return read_means(archive, names, cfg['file_rows'], device)
    root = args.output_root / args.dataset / 'cache/sr_lka/merger_mean/train'
    root = root / ('all' if not args.limit else f'first-{args.limit}')
    config = dict(scope=scope_signature(bench), base_model=identity[0], inputs=identity[1],
                  source=digest_file(Path(__file__)), batch_size=args.cache_batch_size)
    with stage_directory(root, config, False, rank):
        model = None
        for a, b in tqdm(shards(len(names), 64, rank, world), desc='Cache training visual means', disable=rank != 0):
            path = shard_file(root / 'images', a, b, 'pt')
            if path.is_file():
                continue
            if model is None:
                model = CIRModel(args.model_path).to(device).eval()
            means = []
            with torch.no_grad():
                for left, right in shards(b - a, args.cache_batch_size):
                    rows = names[a + left:a + right]
                    inputs, _ = model._inputs([bench.image_paths[n] for n in rows], None)
                    tokens, _ = model.backbone.get_image_features(inputs.pixel_values, inputs.image_grid_thw)
                    means.extend([patch.float().mean(0).cpu() for patch in tokens])
            save_tensor(path, dict(ids=names[a:b], mean=torch.stack(means)))
        del model
        synchronize()
        if rank == 0:
            write_json(dest / 'visual_source.json', dict(cache=str(root.relative_to(args.output_root)),
                       config_sha256=digest_file(root / 'config.json'), extraction_batch=args.cache_batch_size))
        return read_means(root, names, 64, device)


def read_means(root, names, shard_width, device):
    vectors = []
    for a, b in shards(len(names), shard_width):
        part = load_tensor(shard_file(root / 'images', a, b, 'pt'))
        mean = part['mean']
        if (part['ids'] != names[a:b] or mean.shape != (b-a, 2048) or mean.dtype != torch.float32
                or not mean.isfinite().all() or mean.norm(dim=1).eq(0).any()):
            raise ValueError(f'Training visual rows differ at {a}')
        vectors.append(mean)
    return F.normalize(torch.cat(vectors).to(device), dim=1)


def fitted_basis(images, visual, width, variant):
    if width > min(images.shape):
        raise ValueError(f'Cannot estimate {width} gallery directions from {tuple(images.shape)}')
    if visual is None:
        center, axes = image_coordinates(images, width)
        return {'mean' if variant == 'location' else 'center': center, 'axes': axes}
    return fit_coordinates(SimpleNamespace(images=images), visual, width)


def publish(args, dest, signature, global_weights, view_weights, head, basis, history):
    weights = dict(global_head=global_weights, location_head=head.state_dict(), basis=basis)
    if args.variant != 'location':
        weights['view_head'] = view_weights
    model_args = dict(architecture='target_location', mode='sr_lka', variant=args.variant, layer=14,
                      dim=256, score_width=32, rank=args.rank, beta=args.beta, width=args.width, weight=args.weight)
    weights = {k: {p: value.detach().cpu() for p, value in tensors.items()} for k, tensors in weights.items()}
    plot_loss(history, dest / 'loss.png')
    write_json(dest / 'history.json', history)
    save_tensor(dest / 'adapter.pt', dict(dataset=args.dataset, base_model=signature,
                                          model_args=model_args, weights=weights))


def package(args, dest, cfg):
    if (args.limit or args.width != 128 or args.rank != 64 or args.beta != .1 or args.weight != .1
            or args.lr != .0003 or args.epochs != 12 or args.global_batch != 256 or args.temperature != .05):
        raise ValueError('The measured experiment uses the full training set and the published hyperparameters')
    root = args.output_root / args.dataset
    previous = root / 'sr_lka_tokens/train/sr_lka'
    old_path = previous / 'adapter.pt'
    old = load_tensor(old_path)
    old_cfg = read_json(previous / 'config.json')
    if (old['dataset'] != args.dataset or old['model_args']['architecture'] != 'aligned_tokens'
            or old['base_model'] != cfg['base_model'] or old_cfg['train_scope'] != cfg['train_scope']
            or old_cfg['inputs'] != cfg['inputs']):
        raise ValueError('The aligned-token checkpoint differs from the selected training data or backbone')
    checks = args.output_root / '_checks'
    is_single = args.variant == 'location'
    family = 'upgrade_density' if is_single else 'upgrade_complement'
    source = checks / family / args.dataset
    measured = read_json(source / 'config.json')
    vstate = None
    if is_single:
        if measured['head'] != digest_file(old_path):
            raise ValueError('Target-location head was trained on another query head')
    else:
        folder = checks / 'upgrade_text_view' / args.dataset / 'both'
        vcfg = read_json(folder / 'config.json')
        if (vcfg['adapter_sha'] != digest_file(old_path) or vcfg['view'] != 'both'
                or vcfg['train_scope'] != cfg['train_scope'] or measured['dual'] != digest_file(folder / 'checkpoint.pt')):
            raise ValueError('The dual-view score underlying the location fit has changed')
        vstate = load_tensor(folder / 'checkpoint.pt')['head']
    basis_file = source / ('training_axes.pt' if is_single else 'axes.pt')
    ckpt = source / args.variant / 'checkpoint.pt'
    state = load_tensor(ckpt)
    if [step['epoch'] for step in state['history']] != list(range(1, args.epochs + 1)):
        raise ValueError('Location training is incomplete')
    basis = affine_basis(load_tensor(basis_file), args.variant)
    head = TargetLocation(2048, args.width)
    source_state = state['head' if is_single else 'model']
    head.load_state_dict({k: v for k, v in source_state.items() if not k.startswith('precision.')})
    write_json(dest / 'measured_sources.json', dict(global_head=digest_file(old_path), basis=digest_file(basis_file),
                                                    location=digest_file(ckpt), config=measured))
    publish(args, dest, cfg['base_model'], old['weights']['adapter'], vstate, head, basis, state['history'])


def train(args, dest, cfg, bench, complete, rank, world, device):
    # All component stages fit this run's training scope. This also supports a fresh data directory.
    upstream = dest.parent / 'query_heads'
    train_query_heads(args, upstream, rank, world, device)
    packed = load_tensor(upstream / 'adapter.pt')
    global_weights, view_weights = packed['weights']['global_head'], packed['weights']['view_head']
    signature, inputs = cfg['base_model'], cfg['inputs']
    names, features = training_features(args, bench, inputs, signature, rank, world, device)
    gallery = GalleryObjective(complete, bench.queries, names, F.normalize(features.images, dim=1))
    visual = None
    if args.variant in {'raw', 'residual'}:
        visual = training_visual(args, bench, names, (signature, inputs), rank, world, device, dest)
    basis_file = dest / 'basis.pt'
    if rank == 0 and not basis_file.exists():
        basis = fitted_basis(gallery.gallery, visual, args.width, args.variant)
        save_tensor(basis_file, {k: v.cpu() for k, v in basis.items()})
    synchronize()
    basis = {k: v.to(device) for k, v in load_tensor(basis_file).items()}
    # Fit with the same centered operation as the original experiment, then fold the
    # finished basis into query weights for constant-norm cosine retrieval.
    z = ((gallery.gallery - basis['mean']) @ basis['axes'] if args.variant == 'location'
         else coordinates(gallery.gallery, visual, basis, args.variant))
    global_head = WeightedPlane(2048, 256, 32).to(device)
    global_head.load_state_dict(global_weights)
    text = train_text(args, bench, signature, rank, world, device)
    with torch.no_grad():
        words, queries = [], []
        for ids in torch.arange(len(bench.queries), device=device).split(128):
            q0, ref = features.query[ids], gallery.gallery[gallery.ref[ids]]
            edit = global_head.pool_edit(q0, ref, *features.batch(ids))
            words.append(F.normalize(edit, dim=1))
            queries.append(F.normalize(global_head.plane(q0, ref, edit), dim=1))
        w, q = torch.cat(words), torch.cat(queries)
        x = gallery.gallery
        if args.variant != 'location':
            view = TextViewHead(2048, args.rank).to(device)
            view.load_state_dict(view_weights)
            proj = view.visual(x)
            wdual = args.beta * view.weights(w, text, proj[gallery.ref])
            q = torch.cat((q, wdual), dim=1)
            x = torch.cat((x, proj), dim=1)
    del features
    torch.manual_seed(42)
    head = TargetLocation(2048, args.width).to(device)

    def scores(ids):
        location = head(w[ids], text[ids], z[gallery.ref[ids]])
        return q[ids] @ x.T + (args.weight / math.sqrt(args.width)) * (location @ z.T)

    # fit_phase's "view" schedule is the constant-rate AdamW used in the location experiments.
    history = fit_phase(head, scores, gallery, args, dest, 'view', rank, world)
    if rank == 0:
        publish(args, dest, signature, global_weights, view_weights, head, affine_basis(basis, args.variant), history)


def main():
    parser = arguments(__doc__)
    parser.set_defaults(run='sr_lka_location')
    parser.add_argument('--variant', choices=['location', 'native', 'raw', 'residual'], required=True)
    parser.add_argument('--from-experiment', action='store_true')
    parser.add_argument('--rank', type=int, default=64)
    parser.add_argument('--width', type=int, default=128)
    parser.add_argument('--beta', type=float, default=.1)
    parser.add_argument('--weight', type=float, default=.1)
    parser.add_argument('--lr', type=float, default=.0003)
    parser.add_argument('--temperature', type=float, default=.05)
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--global-batch', type=int, default=256)
    parser.add_argument('--cache-batch-size', type=int, default=4)
    args = parser.parse_args()
    if (min(args.rank, args.width) < 2 or args.rank % 2 or args.width % 2
            or min(args.epochs, args.global_batch, args.cache_batch_size) < 1
            or not all(math.isfinite(x) and x > 0 for x in (args.lr, args.temperature, args.weight, args.beta))):
        parser.error('Expected even ranks >= 2 and positive finite training hyperparameters')
    dest = experiment_dir(args) / 'train/sr_lka'
    with distributed() as (rank, world, device):
        complete = load_split(args.data_root, args.dataset, 'train', show_progress=rank == 0)
        bench = load_split(args.data_root, args.dataset, 'train', args.limit, False) if args.limit else complete
        identity = [model_signature(args.model_path), inputs_signature(args, bench)] if rank == 0 else [None, None]
        if world > 1:
            dist.broadcast_object_list(identity, src=0, device=device)
        cfg = {k: getattr(args, k) for k in ('dataset', 'variant', 'rank', 'width', 'beta', 'weight', 'lr',
                                             'temperature', 'epochs', 'global_batch', 'cache_batch_size', 'limit')}
        tracked = ('train_location.py', 'location.py', 'train_dual_view.py', 'dual_view.py', 'encoder.py',
                   'model.py', 'features.py', 'gallery_objective.py',
                   'experiments/complementary_views.py', 'experiments/conditional_density.py',
                   'experiments/vision_view.py')
        cfg.update(seed=42, architecture='target_location', base_model=identity[0], inputs=identity[1],
                   train_scope=scope_signature(complete), selected_scope=scope_signature(bench),
                   source={s: digest_file(Path(__file__).parent / s) for s in tracked})
        stage_config = cfg
        previous = dest / 'config.json'
        if previous.is_file() and not args.clean:
            old = read_json(previous)
            # This earlier revision was identical up to target-basis fitting. Its completed
            # packages and upstream-only fits can be reused without rewriting any checkpoint.
            before_archive = dict(cfg['source'])
            del before_archive['experiments/vision_view.py']
            before_archive['train_location.py'] = 'dd25f68cadfb9c5df85a94afe22861707bb34390ef8ffe72cfd86a91958137d9'
            upstream_only = not (dest / 'basis.pt').exists() and not (dest / 'view_checkpoint.pt').exists()
            if old == dict(cfg, source=before_archive) and ((dest / 'adapter.pt').exists() or upstream_only):
                stage_config = old
        with stage_directory(dest, stage_config, args.clean, rank):
            if (dest / 'adapter.pt').exists():
                if rank == 0:
                    print(f'Already trained: {dest / "adapter.pt"}', flush=True)
                return
            if stage_config != cfg:
                if rank == 0:
                    write_json(dest / 'config.json', cfg)
                synchronize()
            if args.from_experiment:
                if rank == 0:
                    package(args, dest, cfg)
            else:
                train(args, dest, cfg, bench, complete, rank, world, device)
            if rank == 0:
                print(f'Target-location checkpoint: {dest / "adapter.pt"}', flush=True)


if __name__ == '__main__':
    main()
