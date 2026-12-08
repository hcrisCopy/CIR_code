"""Shared readers for the analysis scripts: no backbone, no training.

Every probe needs the same three things from `part` (CLIP part tokens, DINOv3 part
descriptors, part centroids) plus optionally the CLIP whole-image vectors from `global`.
They also need the same negative-mining rule, so "similar" always means "closest to the
reference by CLIP cosine" here.
"""

import numpy as np
import torch
import torch.nn.functional as F

import assets


class Reader:
    def __init__(self, args, need=("ptok", "desc", "cent"), with_global=False):
        directory = assets.split_dir(args.assets_root, args.dataset, "part", args.split)
        self.ids = assets.read_index(directory)
        self.row = assets.row_of(self.ids)
        self.tables, self.directory = {}, directory
        for name in need:
            path = directory / f"{name}.f16"
            if not path.is_file():
                raise FileNotFoundError(
                    f"{path} is missing. Re-run extract.py --stage part --split {args.split} "
                    f"--clean to write the current array set.")
            self.tables[name] = assets.open_rows(directory, name, len(self.ids))

        self.global_matrix, self.global_row = None, None
        if with_global:
            global_dir = assets.split_dir(args.assets_root, args.dataset, "global", args.split)
            self.global_ids = assets.read_index(global_dir)
            self.global_row = assets.row_of(self.global_ids)
            self.global_matrix = torch.from_numpy(
                assets.open_rows(global_dir, "global", len(self.global_ids))[...].astype("float32"))

    def _gather(self, name, names):
        rows = [self.row[name] for name in names]
        return torch.from_numpy(np.stack([self.tables[name][r] for r in rows]).astype("float32"))

    def ptok(self, names):
        return F.normalize(self._gather("ptok", names), dim=-1)

    def desc(self, names):
        return F.normalize(self._gather("desc", names), dim=-1)

    def cent(self, names):
        return self._gather("cent", names)

    def vectors(self, names):
        if self.global_matrix is None:
            raise RuntimeError("This Reader was built without the global assets.")
        rows = [self.global_row[name] for name in names]
        return F.normalize(self.global_matrix[rows])

    def nearest(self, reference, candidates, count):
        score = self.vectors(candidates) @ self.vectors([reference])[0]
        order = torch.argsort(score, descending=True).cpu().numpy()
        return [candidates[i] for i in order[:count]]


def auc(scores, labels):
    """Rank-based AUC; ties are rare on continuous scores so they are left alone."""
    positive, negative = scores[labels], scores[~labels]
    if len(positive) == 0 or len(negative) == 0:
        raise ValueError("AUC needs both classes.")
    merged = np.concatenate([positive, negative])
    ranks = np.argsort(np.argsort(merged)) + 1.0
    return float((ranks[:len(positive)].sum() - len(positive) * (len(positive) + 1) / 2.0)
                 / (len(positive) * len(negative)))
