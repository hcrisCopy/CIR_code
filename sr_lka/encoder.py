"""Native frozen Qwen readouts and the SR-LKA query encoder."""

import torch
from torch.nn import functional as F

from model import CIRModel
from sr_lka.model import SRLKA, reference_basis, variant_for


class FrozenReadout(CIRModel):
    """Use Qwen's official gallery and prompt layout; read one decoder layer per query."""

    def __init__(self, model_path, layer=28):
        super().__init__(model_path, mode="base")
        if not 1 <= layer <= self.depth:
            raise ValueError(f"Readout layer must be between 1 and {self.depth}, got {layer}")
        self.read_layer = layer

    @torch.no_grad()
    def read_features(self, paths, edits=None):
        inputs, layout = self._inputs(paths, edits)
        selected = []
        hook = None
        if self.read_layer < self.depth:
            # The next block input includes the preceding block's DeepStack addition.
            hook = self.backbone.language_model.layers[self.read_layer].register_forward_pre_hook(
                lambda _module, args: selected.append(args[0]))
        try:
            final = self.backbone(**inputs, use_cache=False, return_dict=True).last_hidden_state
        finally:
            if hook is not None:
                hook.remove()
        hidden = final if self.read_layer == self.depth else selected[0]
        if hidden.dtype != torch.bfloat16:
            raise TypeError(f"Expected native BF16 hidden states, got {hidden.dtype}")
        rows = torch.arange(len(paths), device=final.device)
        features = {"terminal": hidden[rows, layout.terminal],
                    "q0": F.normalize(final[rows, layout.terminal], dim=-1).float()}
        for key, span in (("visual", layout.visual), ("text", layout.edit)):
            if key == "text" and edits is None:
                continue
            features[key] = hidden[rows[:, None], span.columns]
            features[key + "_mask"] = span.valid
        return features

    def raw_features(self, paths, edits=None):
        features = self.read_features(paths, edits)
        raw = {key: features[key].cpu() for key in ("q0", "terminal")}
        for key in ("visual", "text"):
            if key in features:
                valid = features[key + "_mask"]
                lengths = valid.sum(1)
                raw[key] = features[key][valid].cpu()
                raw[key + "_offsets"] = torch.cat((lengths.new_zeros(1), lengths.cumsum(0))).cpu()
        return raw


class SRLKAEncoder(FrozenReadout):
    """Encode a query in one Qwen pass; gallery encoding uses the native image-only path."""

    def __init__(self, model_path, mode="sr_lka", layer=28, dim=256, basis_rank=32):
        super().__init__(model_path, layer)
        self.variant = variant_for(mode)
        self.method_name = mode
        self.basis_rank = basis_rank
        self.adapter = SRLKA(self.hidden_size, dim, basis_rank, self.variant)
        self.register_buffer("calibration", None)

    @torch.no_grad()
    def set_calibration(self, calibration):
        if calibration is None:
            if self.variant in {"full", "random_basis"}:
                raise ValueError("This SR-LKA variant needs a fitted training-image calibration")
            return
        if (calibration.shape != (self.hidden_size, self.hidden_size) or calibration.dtype != torch.float32
                or not torch.isfinite(calibration).all()):
            raise ValueError("Invalid trained image calibration")
        self.calibration = calibration.detach().to(next(self.adapter.parameters()).device)

    def load_adapter_state(self, weights):
        self.set_calibration(weights["calibration"])
        self.adapter.load_state_dict(weights["adapter"], strict=True)

    def encode_query(self, image_paths, edits):
        features = self.read_features(image_paths, edits)
        basis = None
        if self.variant in {"full", "random_basis"}:
            if self.calibration is None:
                raise ValueError("Load a fitted SR-LKA calibration before encoding queries")
            basis = torch.stack([reference_basis(tokens[valid], self.calibration, self.basis_rank)
                                 for tokens, valid in zip(features["visual"], features["visual_mask"])])
        return self.adapter(features["visual"], features["visual_mask"], features["text"],
                            features["text_mask"], features["q0"], basis)["query"]

    def describe(self):
        n = sum(p.numel() for p in self.adapter.parameters() if p.requires_grad)
        return (f"{self.method_name} | frozen Qwen, readout layer {self.read_layer}/{self.depth} "
                f"| adapter parameters={n:,} | gallery=native Base | hidden={self.hidden_size}")
