"""Fit a free retrieval space on frozen representations with an equal-budget image-view control."""

import argparse
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm

from metrics import scope_signature
from runtime import digest_file, read_json, save_tensor, stage_directory, write_json
from sr_lka.experiments.conditional_density import image_coordinates
from sr_lka.experiments.gallery_metric import paired_cutoffs
from sr_lka.experiments.replay import load_replay, score_replay
from sr_lka.experiments.text_view import frozen_text, native_terminals
from sr_lka.experiments.vision_view import load_views
from sr_lka.features import load_tensor
from sr_lka.train import plot_loss


class ProjectedRetrieval(nn.Module):
    """Compose a retrieval vector around the reference in a jointly learned image space."""

    def __init__(self, hidden, width):
        super().__init__()
        self.image = nn.Linear(2 * width, width, bias=False)
        self.language = nn.Sequential(nn.Dropout(.15), nn.Linear(3 * hidden, 2 * width),
                                      nn.LayerNorm(2 * width), nn.GELU(), nn.Dropout(.15))
        self.change = nn.Linear(2 * width, width)
        self.retain = nn.Linear(2 * width, width)
        self.log_mix = nn.Parameter(torch.zeros(()))

    def query(self, language, ref):
        h = self.language(language)
        return F.normalize(self.change(h) + self.retain(h).sigmoid() * ref * math.sqrt(ref.size(1)), dim=1)

    def gallery(self, coords):
        return F.normalize(self.image(coords), dim=1)

    def weight(self):
        return 1.5 * self.log_mix.sigmoid()


def load_inputs(args, replay, signature):
    split = replay.bench.split
    checks = args.runs / '_checks'
    native = native_terminals(args.runs / args.dataset, replay)
    text = frozen_text(args.model_path, replay.bench, checks / 'upgrade_text_view' / args.dataset /
                       'text_cache' / split, signature, replay.images.device)
    features = torch.cat((native, F.normalize(replay.edit, dim=1), text), 1) * math.sqrt(native.size(1))
    cache = checks / 'upgrade_vision' / args.dataset / 'features' / split
    cfg = read_json(cache / 'config.json')
    if cfg['scope'] != scope_signature(replay.bench) or cfg['base_model'] != signature:
        raise ValueError(f'Unexpected {split} visual feature cache')
    mean, regions = load_views(cache, replay)
    del regions
    return features, mean.squeeze(1)


def train_head(train, language, coords, folder, config):
    torch.manual_seed(42)
    model = ProjectedRetrieval(train.images.size(1), config['width']).to(coords.device)
    opt = torch.optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=.02)
    history, path = [], folder / 'checkpoint.pt'
    if path.exists():
        state = load_tensor(path)
        model.load_state_dict(state['head'])
        opt.load_state_dict(state['optimizer'])
        history = state['history']
    for epoch in range(len(history), config['epochs']):
        # Set the dropout stream explicitly so epoch-boundary resumption is exact.
        torch.manual_seed(42 + epoch)
        order = torch.randperm(len(train.refs), generator=torch.Generator().manual_seed(42 + epoch))
        total = coords.new_zeros(())
        for chunk in tqdm(order.split(config['batch']), desc=f'{folder.name} epoch {epoch + 1}', leave=False):
            ids = chunk.to(coords.device)
            bank = model.gallery(coords)
            q = model.query(language[ids], bank[train.refs[ids]])
            score = train.queries[ids] @ train.images.T + model.weight() * (q @ bank.T)
            loss = train.objective.loss_from_scores(score, ids, config['temperature'])
            opt.zero_grad(set_to_none=True)
            (loss / len(ids)).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            total += loss.detach()
        history.append(dict(epoch=epoch + 1, loss=float(total) / len(order), weight=float(model.weight().detach())))
        save_tensor(path, dict(head=model.state_dict(), optimizer=opt.state_dict(), history=history))
    plot_loss(history, folder / 'loss.png')
    return model.eval()


def run(args):
    root = args.runs / args.dataset / 'sr_lka_tokens'
    signature = read_json(root / 'train/sr_lka/config.json')['base_model']
    official = read_json(root / 'eval/sr_lka/val/all/metrics.json')
    folder = args.runs / '_checks/upgrade_projection' / args.dataset
    config = dict(dataset=args.dataset, width=256, epochs=12, batch=256, lr=.0003, temperature=.05,
                  seed=42, adapter=digest_file(root / 'train/sr_lka/adapter.pt'), base_model=signature,
                  source=digest_file(Path(__file__)), scope=official['scope_sha256'])
    with stage_directory(folder, config, args.clean, 0):
        if (folder / 'summary.json').is_file():
            return
        device = torch.device('cuda:0')
        train, val = replays = [load_replay(args.dataset, split, args.runs, args.data_root, device)
                                 for split in ('train', 'val')]
        if official['partial'] or config['scope'] != scope_signature(val.bench):
            raise ValueError('Mismatched validation gallery')
        train_input, val_input = inputs = [load_inputs(args, replay, signature) for replay in replays]
        width = config['width']
        center, axes = image_coordinates(train.images, 2 * width)
        vcenter, vaxes = image_coordinates(train_input[1], width)
        save_tensor(folder / 'axes.pt', dict(center=center.cpu(), axes=axes.cpu(), vcenter=vcenter.cpu(),
                                            vaxes=vaxes.cpu()))
        native = [(r.images - center) @ axes for r in replays]
        visual = [(i[1] - vcenter) @ vaxes for i in inputs]
        base_records = []
        summary = {'baseline': score_replay(val, lambda ids: val.queries[ids] @ val.images.T, records=base_records)}
        for name in ('native', 'native_merger'):
            target = folder / name
            # Both arms use 512 distinct standardized channels and the same trainable weights.
            coords = native if name == 'native' else [torch.cat((x[:, -width:], v), 1)
                                                       for x, v in zip(native, visual, strict=True)]
            head = train_head(train, train_input[0], coords[0], target, config)
            with torch.no_grad():
                bank = head.gallery(coords[1])
                q = torch.cat([head.query(val_input[0][ids], bank[val.refs[ids]]) for ids in
                               torch.arange(len(val.refs), device=device).split(config['batch'])])
                weight = float(head.weight())
                def combined(ids):
                    return val.queries[ids] @ val.images.T + weight * (q[ids] @ bank.T)
                ranks = []
                measured = score_replay(val, combined, records=ranks)
                learned_only = score_replay(val, lambda ids: q[ids] @ bank.T)
            summary[name] = dict(**measured, learned_only=learned_only['metrics'], extra_weight=weight,
                                 parameters=sum(p.numel() for p in head.parameters()),
                                 changes=paired_cutoffs(args.dataset, base_records, ranks))
            write_json(target / 'ranks.json', ranks)
            write_json(target / 'metrics.json', summary[name])
            print(args.dataset, name, measured['metrics'], 'weight', weight, flush=True)
        write_json(folder / 'summary.json', summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=('cirr', 'fashioniq'), required=True)
    parser.add_argument('--runs', type=Path, default=Path('../CIR_data/runs'))
    parser.add_argument('--data-root', type=Path, default=Path('../CIR_data/datasets'))
    parser.add_argument('--model-path', type=Path, default=Path('../Qwen/Qwen3-VL-Embedding-2B'))
    parser.add_argument('--clean', action='store_true')
    run(parser.parse_args())
