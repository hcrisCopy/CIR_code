"""Token-level terms from one forward pass: the pooled vector plus the tokens factors read.

Why this exists: the factor readout needs the token sequence of the image and of the edit text,
not just the pooled embedding. It must read the **final** hidden state, because that is the only
depth where every LoRA layer is upstream; reading a mid-depth cache would leave the adapters
outside the factor gradient and break the single-stage training claim.
"""

import torch
from torch.nn import functional as F

from cir2.train import TailLoRA


class TermEncoder(TailLoRA):
    """Tail LoRA plus a method that returns the tokens the factor readout consumes."""

    def encode_terms(self, image_paths, edits=None):
        inputs, layout = self._inputs(image_paths, edits)
        rows = torch.arange(len(image_paths), device=self.backbone.device)
        output = self.backbone(**inputs, use_cache=False, return_dict=True)
        hidden = output.last_hidden_state
        terms = dict(
            pooled=F.normalize(hidden[rows, layout.terminal], dim=-1).float(),
            visual=layout.visual.read(hidden),
            visual_mask=layout.visual.valid,
            lengths=layout.visual.valid.sum(1),
        )
        if edits is not None:
            terms["edit"] = layout.edit.read(hidden)
            terms["edit_mask"] = layout.edit.valid
        return terms


def pool_to_bins(tokens, mask, bins):
    """Resample each sequence into a fixed number of consecutive bins.

    Qwen emits visual tokens in raster order, so consecutive bins are coarse spatial cells. This
    gives the factor decoder a fixed-size reconstruction target without adding any parameter.

    Extreme aspect ratios produce very short sequences (a panorama can carry 8 tokens), so the
    function must handle ``bins > length``: those rows reuse the nearest token instead of averaging.
    Raising here would kill a whole run over one narrow image.
    """
    if tokens.shape[0] != mask.shape[0]:
        raise ValueError("tokens and mask disagree on batch size")
    out = []
    for row in range(tokens.shape[0]):
        values = tokens[row][mask[row]]
        if values.shape[0] < 1:
            raise ValueError(f"row {row} has no visual token at all")
        length = values.shape[0]
        if length >= bins:
            index = torch.arange(length, device=values.device) * bins // length
            total = values.new_zeros(bins, values.shape[1])
            count = values.new_zeros(bins)
            total.index_add_(0, index, values)
            count.index_add_(0, index, torch.ones_like(index, dtype=values.dtype))
            out.append(total / count.clamp_min(1)[:, None])
        else:
            nearest = torch.arange(bins, device=values.device) * length // bins
            out.append(values[nearest])
    return torch.stack(out)
