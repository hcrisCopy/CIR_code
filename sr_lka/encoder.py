"""Native frozen Qwen readouts and the SR-LKA query encoder."""

import torch
from torch.nn import functional as F

from metrics import normalized_features
from model import CIRModel
from sr_lka.model import SRLKA, WeightedPlane, reference_basis, variant_for


class FrozenReadout(CIRModel):
    """Read aligned positions of the frozen language backbone with the official Qwen prompt."""

    def __init__(self, model_path, layer=28):
        super().__init__(model_path, mode="base")
        if not 1 <= layer <= self.depth:
            raise ValueError(f"Readout layer must be between 1 and {self.depth}, got {layer}")
        self.read_layer = layer

    @torch.no_grad()
    def _read_states(self, paths, edits, final_only=False):
        inputs, layout = self._inputs(paths, edits)
        selected = []
        hook = None
        if self.read_layer < self.depth and not final_only:
            # The next block input includes the preceding block's DeepStack addition.
            hook = self.backbone.language_model.layers[self.read_layer].register_forward_pre_hook(
                lambda _module, args: selected.append(args[0]))
        try:
            final = self.backbone(**inputs, use_cache=False, return_dict=True).last_hidden_state
        finally:
            if hook is not None:
                hook.remove()
        hidden = selected[0] if hook is not None else final
        if hidden.dtype != torch.bfloat16 or final.dtype != torch.bfloat16:
            raise TypeError(f"Expected native BF16 hidden states, got {hidden.dtype}, {final.dtype}")
        rows = torch.arange(len(paths), device=final.device)
        q0 = F.normalize(final[rows, layout.terminal], dim=-1).float()
        return hidden, final, rows, layout, q0

    @torch.no_grad()
    def read_gallery_tokens(self, paths):
        """Read the native terminal vector and final-layer visual tokens in one image forward."""
        _, final, rows, layout, native = self._read_states(paths, None, final_only=True)
        return native, final[rows[:, None], layout.visual.columns], layout.visual.valid

    @torch.no_grad()
    def read_edit_layers(self, paths, edits):
        """Read raw BF16 edit tokens from both layers in one joint image/text forward."""
        if edits is None or self.read_layer >= self.depth:
            raise ValueError("Dual-layer pooling requires edit strings and an intermediate readout")
        early, late, rows, layout, q0 = self._read_states(paths, edits)
        positions = rows[:, None], layout.edit.columns
        return q0, late[positions], early[positions], layout.edit.valid

    @torch.no_grad()
    def read_features(self, paths, edits=None):
        hidden, _, rows, layout, q0 = self._read_states(paths, edits)
        features = {"terminal": hidden[rows, layout.terminal], "q0": q0}
        for key, span in (("visual", layout.visual), ("text", layout.edit)):
            if key == "text" and edits is None:
                continue
            features[key] = hidden[rows[:, None], span.columns]
            features[key + "_mask"] = span.valid
        return features


class SRLKAEncoder(FrozenReadout):
    """Use the query and gallery representations belonging to the saved architecture."""

    def __init__(self, model_path, mode="sr_lka", layer=None, dim=256, basis_rank=32,
                 architecture=None, score_width=32, factors=32, beta=0.1, visual_temperature=0.1):
        if architecture not in {None, "aligned_tokens", "joint_visual"}:
            raise ValueError(f"Unknown SR-LKA checkpoint architecture: {architecture}")
        dual_layer = architecture in {"aligned_tokens", "joint_visual"}
        if layer is None:
            layer = 14 if dual_layer else 28
        super().__init__(model_path, layer)
        self.method_name = mode
        self.architecture = architecture
        if dual_layer:
            if (mode, self.read_layer, self.depth) != ("sr_lka", 14, 28):
                raise ValueError("The dual-layer checkpoint expects SR-LKA with language layers 14 and 28")
        if architecture == "joint_visual":
            from sr_lka.joint import JointVisualHead
            self.adapter = JointVisualHead(self.hidden_size, dim, score_width, factors, beta)
            self.visual_temperature = visual_temperature
            self.register_buffer("directions", None)
            self.register_buffer("weight", None)
            self.register_buffer("bias", None)
            # The gallery cache uses this attribute to validate the width of the stored index.
            self.hidden_size += factors + 1
            return
        if architecture == "aligned_tokens":
            self.adapter = WeightedPlane(self.hidden_size, dim, score_width)
            return
        # Earlier checkpoints carry an image-subspace adapter and an optional calibration.
        self.variant = variant_for(mode)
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
        if self.architecture == "joint_visual":
            if set(weights) != {"adapter", "visual_calibration"}:
                raise ValueError("Expected a joint head and its training visual calibration")
            self._load_visual_calibration(weights["visual_calibration"])
        elif self.architecture == "aligned_tokens":
            if set(weights) != {"adapter"}:
                raise ValueError("Expected an aligned-token head state dictionary")
        else:
            self.set_calibration(weights["calibration"])
        self.adapter.load_state_dict(weights["adapter"], strict=True)

    def _load_visual_calibration(self, calibration):
        hidden = self.adapter.edit_weights.in_features
        factors = self.adapter.edit_weights.out_features
        shapes = {"directions": (factors, hidden), "weight": (hidden, factors), "bias": (factors,)}
        if calibration.keys() != shapes.keys():
            raise ValueError("Missing or unexpected joint visual calibration tensors")
        for key, shape in shapes.items():
            value = calibration[key]
            if value.shape != shape or value.dtype != torch.float32 or not torch.isfinite(value).all():
                raise ValueError(f"Invalid joint visual calibration tensor {key}: expected finite FP32 {shape}")
            setattr(self, key, value.detach().to(self.adapter.edit_weights.weight.device))

    def encode_gallery(self, image_paths):
        if self.architecture != "joint_visual":
            return super().encode_gallery(image_paths)
        if self.directions is None:
            raise ValueError("Load the joint visual calibration before encoding the gallery")
        from sr_lka.visual_cache import visual_residuals
        native, visual, mask = self.read_gallery_tokens(image_paths)
        calibration = {"directions": self.directions, "weight": self.weight, "bias": self.bias}
        residual = visual_residuals(visual, mask, native, calibration, self.visual_temperature)
        return self.adapter.encode_gallery(native, residual)

    def encode_query(self, image_paths, edits):
        if self.architecture == "joint_visual":
            q0, late, early, mask = self.read_edit_layers(image_paths, edits)
            native_reference = super().encode_gallery(image_paths)
            return self.adapter.encode_query(q0, F.normalize(native_reference, dim=1), late, early, mask)
        if self.architecture == "aligned_tokens":
            q0, late, early, mask = self.read_edit_layers(image_paths, edits)
            # The fitted head used the reference image's native, FP32-normalized gallery vector.
            native = self.encode_gallery(image_paths)
            reference = torch.from_numpy(normalized_features(native)).to(q0.device)
            return self.adapter(q0, reference, late, early, mask)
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
        gallery = "native Base + local visual evidence" if self.architecture == "joint_visual" else "native Base"
        return (f"{self.method_name} | frozen Qwen, readout layer {self.read_layer}/{self.depth} "
                f"| adapter parameters={n:,} | gallery={gallery} | embedding width={self.hidden_size}")
