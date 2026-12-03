"""Compare frozen text-only and image-conditioned edit representations at fixed capacity."""

import argparse
import math
import runpy
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm

from gallery_cache import shard_file, shards
from metrics import scope_signature
from runtime import digest_file, model_signature, read_json, save_tensor, stage_directory, write_json
from sr_lka.experiments.replay import load_replay, score_replay
from sr_lka.features import load_tensor
from sr_lka.joint import unit_ball
from sr_lka.train import plot_loss


@torch.no_grad()
def frozen_text(model_path, bench, dest, signature, device):
    """Use Qwen's published text-only conversation and last-valid-token pooling."""
    script = model_path / 'scripts/qwen3_vl_embedding.py'
    size = 128
    config = dict(scope=scope_signature(bench), base_model=signature, wrapper=digest_file(script),
                  batch=size, dtype='bfloat16', attention='sdpa', normalize=True)
    pieces, model = [], None
    with stage_directory(dest, config, False, 0):
        for a, b in tqdm(shards(len(bench.queries), size), desc=f'Qwen text {bench.dataset}/{bench.split}'):
            rows = bench.queries[a:b]
            keys = [q.key for q in rows]
            path = shard_file(dest / 'queries', a, b, 'pt')
            if not path.exists():
                if model is None:
                    cls = runpy.run_path(str(script))['Qwen3VLEmbedder']
                    model = cls(str(model_path), dtype=torch.bfloat16, attn_implementation='sdpa',
                                local_files_only=True)
                vectors = model.process([{'text': q.caption} for q in rows]).float().cpu()
                save_tensor(path, dict(keys=keys, vectors=vectors))
            part = load_tensor(path)
            vectors = part['vectors']
            if (part['keys'] != keys or vectors.shape != (b - a, 2048) or not vectors.isfinite().all()
                    or not (vectors.norm(dim=1) - 1.).abs().lt(.02).all()):
                raise ValueError(f'Invalid text-only embeddings in {path}')
            pieces.append(vectors)
    return F.normalize(torch.cat(pieces).to(device), dim=1)


def native_terminals(root, replay):
    """Match the text-only terminal readout with an existing image+text terminal."""
    if replay.bench.split == 'train':
        data = load_tensor(root / 'main/cache/math-head/layer28-train-means.pt')
        if data['identity']['scope'] != scope_signature(replay.bench):
            raise ValueError('Unexpected scope for the training image+text terminal')
        native = data['q']
    else:
        directory = root / 'main/analysis/sr_lka/math-val-features'
        cfg = read_json(directory / 'config.json')
        if cfg['scope_sha256'] != scope_signature(replay.bench):
            raise ValueError('Unexpected validation image+text terminal scope')
        vectors = []
        for a, b in shards(len(replay.bench.queries), cfg['batch_size']):
            part = load_tensor(shard_file(directory / 'queries', a, b, 'pt'))
            if part['ids'] != [q.key for q in replay.bench.queries[a:b]]:
                raise ValueError(f'Image+text terminal query IDs mismatch at {a}')
            vectors.append(part['q0'])
        native = torch.cat(vectors)
    if native.shape != replay.queries.shape:
        raise ValueError('Terminal tensor size differs from baseline queries')
    return F.normalize(native.to(replay.queries.device), dim=1)


class TextViewHead(nn.Module):
    """One bounded correction: an edit and its interaction with the reference score candidate images."""

    def __init__(self, hidden, rank):
        super().__init__()
        self.image = nn.Linear(hidden, rank, bias=False)
        # Each view gets half the latent coordinates. A single-view control uses its input twice.
        self.first = nn.Linear(hidden, rank, bias=False)
        self.second = nn.Linear(hidden, rank, bias=False)
        nn.init.zeros_(self.first.weight)
        nn.init.zeros_(self.second.weight)
        self.scale = math.sqrt(hidden)

    def visual(self, images):
        return F.normalize(self.image(images), dim=1)

    def weights(self, first, second, ref):
        base1, slope1 = self.first(first * self.scale).chunk(2, dim=1)
        base2, slope2 = self.second(second * self.scale).chunk(2, dim=1)
        source = torch.tanh(ref * math.sqrt(ref.size(1)))
        return unit_ball(torch.cat((base1, base2), dim=1) + source * torch.cat((slope1, slope2), dim=1))


def fit(head, replay, views, cfg, dest):
    opt = torch.optim.AdamW(head.parameters(), lr=cfg['lr'])
    step_file = dest / 'checkpoint.pt'
    history = []
    if step_file.exists():
        saved = load_tensor(step_file)
        head.load_state_dict(saved['head'])
        opt.load_state_dict(saved['optimizer'])
        history = saved['history']
    for epoch in range(len(history), cfg['epochs']):
        ids = torch.randperm(len(replay.queries), generator=torch.Generator().manual_seed(42 + epoch))
        accum = 0.
        for rows in tqdm(ids.to(replay.images.device).split(cfg['batch']), desc=f'{cfg["view"]} {epoch + 1}'):
            visual = head.visual(replay.images)
            w = head.weights(views[0][rows], views[1][rows], visual[replay.refs[rows]])
            raw = replay.queries[rows] @ replay.images.T + cfg['beta'] * (w @ visual.T)
            loss = replay.objective.loss_from_scores(raw, rows, cfg['temperature']) / len(rows)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            accum += float(loss.detach()) * len(rows)
        history.append(dict(epoch=epoch + 1, loss=accum / len(ids)))
        save_tensor(step_file, dict(head=head.state_dict(), optimizer=opt.state_dict(), history=history))
    plot_loss(history, dest / 'loss.png')


def inputs_for(name, replay, text, terminal):
    edit = F.normalize(replay.edit, dim=1)
    views = {'joint_words': (edit, edit), 'joint_terminal': (terminal, terminal),
             'text_terminal': (text, text), 'both': (edit, text)}
    return views[name]


@torch.no_grad()
def evaluate(head, replay, views, cfg, dest):
    candidates = head.visual(replay.images)
    ref = candidates[replay.refs]
    query = head.weights(*views, ref)
    records = []
    def scoring(ids):
        return replay.queries[ids] @ replay.images.T + cfg['beta'] * (query[ids] @ candidates.T)
    result = score_replay(replay, scoring, records=records)
    write_json(dest / 'rankings.json', records)
    write_json(dest / 'summary.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, choices=['fashioniq', 'cirr'])
    parser.add_argument('--data-root', type=Path, default=Path('../CIR_data/datasets'))
    parser.add_argument('--output-root', type=Path, default=Path('../CIR_data/runs'))
    parser.add_argument('--model-path', type=Path, default=Path('../Qwen/Qwen3-VL-Embedding-2B'))
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--rank', type=int, default=64)
    args = parser.parse_args()
    if args.rank < 2 or args.rank % 2 or args.epochs < 1:
        parser.error('Choose a positive even rank and positive epoch count')
    device = torch.device('cuda', 0)
    root = args.output_root / args.dataset
    dest = args.output_root / '_checks/upgrade_text_view' / args.dataset
    sig = model_signature(args.model_path)
    old = root / 'sr_lka_tokens/train/sr_lka'
    if read_json(old / 'config.json')['base_model'] != sig:
        raise ValueError('Text-only extractor and frozen SR-LKA head use different Base weights')
    train, val = (load_replay(args.dataset, split, args.output_root, args.data_root, device)
                  for split in ('train', 'val'))
    text_train, text_val = (frozen_text(args.model_path, replay.bench, dest / 'text_cache' / replay.bench.split,
                                       sig, device) for replay in (train, val))
    terminal_train, terminal_val = (native_terminals(root, replay) for replay in (train, val))
    cfg = dict(dataset=args.dataset, rank=args.rank, epochs=args.epochs, batch=256, lr=.0003,
               beta=.1, temperature=.05, seed=42, train_scope=scope_signature(train.bench),
               val_scope=scope_signature(val.bench), adapter_sha=digest_file(old / 'adapter.pt'),
               source_sha=digest_file(Path(__file__)), replay_sha=digest_file(Path(__file__).with_name('replay.py')),
               text_wrapper=digest_file(args.model_path / 'scripts/qwen3_vl_embedding.py'))
    results = {'off': score_replay(val, lambda rows: val.queries[rows] @ val.images.T)}
    for name in ('joint_words', 'joint_terminal', 'text_terminal', 'both'):
        arm = dest / name
        config = {**cfg, 'view': name}
        with stage_directory(arm, config, False, 0):
            if (arm / 'summary.json').is_file():
                results[name] = read_json(arm / 'summary.json')
            else:
                torch.manual_seed(42)
                head = TextViewHead(train.images.size(1), args.rank).to(device)
                fit(head, train, inputs_for(name, train, text_train, terminal_train), config, arm)
                results[name] = evaluate(head.eval(), val, inputs_for(name, val, text_val, terminal_val), config, arm)
        print(name, results[name]['metrics'], flush=True)
    write_json(dest / 'summary.json', results)


if __name__ == '__main__':
    main()
