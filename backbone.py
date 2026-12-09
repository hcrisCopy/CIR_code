"""CLIP and DINOv3 towers, both loaded with plain transformers.

CLIP is `laion/CLIP-ViT-H-14-laion2B-s32B-b79K`, the same weights COMBINER fine-tunes.
That Hugging Face repo ships both an open_clip bundle and a transformers bundle; we use the
latter (`config.json` + `model.safetensors`) because this project needs per-token text hidden
states, which `CLIPTextModelWithProjection` returns directly. The open_clip bin is never read.

Everything here is frozen. The assertions are shape and consistency checks against `spec`
plus two numerical checks on the first batch (the pooled image row and the EOS text row must
match the checkpoint's own embeddings, cosine >= 0.999), so a wrong resolution, wrong
checkpoint or changed pooler fails at load instead of writing assets. Both checks compare
directions rather than elementwise values: the same vector in half precision can drift past
an elementwise tolerance while remaining identical in direction.
"""

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from spec import CLIP_DIM, CLIP_RESOLUTION, CLIP_TOKENS, DINO_RESOLUTION, DINO_TOKENS, MID_DEPTH

REQUIRED_FILES = ("config.json", "model.safetensors")
DOWNLOAD_HINT = ('hf download laion/CLIP-ViT-H-14-laion2B-s32B-b79K \\\n'
                 '  --include "config.json" "model.safetensors" "preprocessor_config.json" \\\n'
                 '            "tokenizer_config.json" "tokenizer.json" "vocab.json" \\\n'
                 '            "merges.txt" "special_tokens_map.json" \\\n'
                 '  --local-dir ../CIR_data/pretrained/CLIP-ViT-H-14-laion2B-s32B-b79K')


def check_checkpoint(path):
    """Fail with the download command rather than deep inside transformers."""
    directory = Path(path)
    missing = [name for name in REQUIRED_FILES if not (directory / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{path} is missing {missing}; this pipeline reads the "
                                f"transformers bundle, not the open_clip one.\n{DOWNLOAD_HINT}")
    return directory


class ClipTower(nn.Module):
    """Text and/or vision half of one CLIP checkpoint, exposed as token tensors."""

    def __init__(self, path, need_text=True, need_vision=True):
        super().__init__()
        check_checkpoint(path)
        self.path = str(path)
        if need_vision:
            from transformers import CLIPImageProcessor, CLIPModel

            self.model = CLIPModel.from_pretrained(self.path)
            self.processor = CLIPImageProcessor.from_pretrained(self.path)
            self.processor.size = {"height": CLIP_RESOLUTION, "width": CLIP_RESOLUTION}
            self.processor.crop_size = {"height": CLIP_RESOLUTION, "width": CLIP_RESOLUTION}
            # Freeze everything initially (including unused CLIPModel.logit_scale) so DDP never
            # sees unexpected trainable parameters; callers opt in via set_*_trainable().
            for param in self.model.parameters():
                param.requires_grad = False
        else:
            from transformers import CLIPTextModelWithProjection

            self.model = CLIPTextModelWithProjection.from_pretrained(self.path)
            self.processor = None
            for param in self.model.parameters():
                param.requires_grad = False
        self._vision_checked = False
        self.dim = int(self.model.config.projection_dim)
        if self.dim != CLIP_DIM:
            raise ValueError(f"{path} projects to {self.dim}d but spec.CLIP_DIM is {CLIP_DIM}. "
                             "Fix spec.py, then re-extract every stage with --clean.")
        if need_text:
            from transformers import CLIPTokenizer

            self.tokenizer = CLIPTokenizer.from_pretrained(self.path)
            text_config = getattr(self.model.config, "text_config", self.model.config)
            self.text_width = int(text_config.hidden_size)
        else:
            self.tokenizer = None
            self.text_width = None

    # ---------------------------------------------------------------- training
    @property
    def text_parameters(self):
        return [param for name, param in self.model.named_parameters()
                if name.startswith("text_model") or name.startswith("text_projection")]

    @property
    def vision_parameters(self):
        return [param for name, param in self.model.named_parameters()
                if name.startswith("vision_model") or name.startswith("visual_projection")]

    @property
    def vision_trainable_parameters(self):
        return [p for p in self.vision_parameters if p.requires_grad]

    @property
    def text_num_layers(self):
        return len(self.model.text_model.encoder.layers)

    def text_trainable_named_parameters(self):
        return [(n, p) for n, p in self.model.named_parameters()
                if (n.startswith("text_model") or n.startswith("text_projection")) and p.requires_grad]

    @property
    def vision_num_layers(self):
        if not hasattr(self.model, "vision_model"):
            return 0
        return len(self.model.vision_model.encoder.layers)

    def vision_trainable_named_parameters(self):
        return [(n, p) for n, p in self.model.named_parameters()
                if (n.startswith("vision_model") or n.startswith("visual_projection")) and p.requires_grad]

    def set_text_trainable(self, flag):
        for param in self.text_parameters:
            param.requires_grad = bool(flag)

    def set_text_top_k_trainable(self, num_layers=0, attn_dropout=0.0):
        """Unfreeze all text layers (num_layers <= 0) or only top-K blocks + final LN + projection."""
        layers = self.model.text_model.encoder.layers
        total = len(layers)
        k = int(num_layers)
        if k <= 0 or k >= total:
            self.set_text_trainable(True)
            unfrozen = layers
        else:
            self.set_text_trainable(False)
            unfrozen = layers[total - k:]
            for layer in unfrozen:
                for p in layer.parameters():
                    p.requires_grad = True
            for p in self.model.text_model.final_layer_norm.parameters():
                p.requires_grad = True
            for p in self.model.text_projection.parameters():
                p.requires_grad = True
        drop = float(attn_dropout)
        for layer in layers:
            layer.self_attn.dropout = 0.0
        if drop > 0.0:
            for layer in unfrozen:
                layer.self_attn.dropout = drop

    def set_vision_trainable(self, flag):
        for param in self.vision_parameters:
            param.requires_grad = bool(flag)

    def set_vision_top_k_trainable(self, num_layers, grad_checkpoint=False, attn_dropout=0.0):
        """Freeze bottom (L - k) ViT blocks and unfreeze top k blocks + post_layernorm + visual_projection."""
        if not hasattr(self.model, "vision_model"):
            raise RuntimeError("set_vision_top_k_trainable requires ClipTower(need_vision=True).")
        self.set_vision_trainable(False)
        k = int(num_layers)
        layers = self.model.vision_model.encoder.layers
        total = len(layers)
        for layer in layers:
            layer.self_attn.dropout = 0.0
        if k <= 0:
            return
        if k >= total:
            self.set_vision_trainable(True)
            unfrozen = layers
        else:
            unfrozen = layers[total - k:]
            for layer in unfrozen:
                for p in layer.parameters():
                    p.requires_grad = True
            for p in self.model.vision_model.post_layernorm.parameters():
                p.requires_grad = True
            for p in self.model.visual_projection.parameters():
                p.requires_grad = True
        drop = float(attn_dropout)
        if drop > 0.0:
            for layer in unfrozen:
                layer.self_attn.dropout = drop
        if grad_checkpoint:
            # Enable checkpointing on the top-level PreTrainedModel (CLIPModel) so HF initializes
            # _gradient_checkpointing_func properly on both vision and text encoders.
            try:
                self.model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            except TypeError:
                self.model.gradient_checkpointing_enable()

    def encode_images_online(self, pixel_values):
        """Differentiable single-pass CLIP vision encoding returning (global, cpatch, cvalue).

        Runs vision_model ONCE with a forward hook on the last self-attention v_proj so gradients
        flow cleanly into all unfrozen top-K ViT blocks, post_layernorm, and visual_projection.
        """
        if not hasattr(self.model, "vision_model"):
            raise RuntimeError("This ClipTower was built with need_vision=False.")
        capture = {}

        def hook(module, inputs, output):
            capture["value"] = output

        try:
            target = self.model.vision_model.encoder.layers[-1].self_attn.v_proj
        except AttributeError as error:
            raise RuntimeError("Cannot find the last vision attention value projection.") from error
        handle = target.register_forward_hook(hook)
        try:
            out = self.model.vision_model(pixel_values=pixel_values)
        finally:
            handle.remove()
        if "value" not in capture:
            raise RuntimeError("The value projection hook did not fire.")

        hidden = out.last_hidden_state
        if hidden.shape[1] != CLIP_TOKENS + 1:
            raise ValueError(f"CLIP produced {hidden.shape[1]} tokens, expected {CLIP_TOKENS + 1}.")
        pooled_row = out.pooler_output if out.pooler_output is not None else hidden[:, 0, :]
        # Match offline extract.py (encode_images): project raw patch hidden states without post_layernorm
        # (empirically +0.55 better on dress than applying CLS-only post_layernorm to spatial patches).
        patch_tokens = hidden[:, 1:, :]
        val_tokens = capture["value"][:, 1:, :]

        proj = self.model.visual_projection
        clip_global = F.normalize(proj(pooled_row).float(), dim=-1)
        clip_patch = F.normalize(proj(patch_tokens).float(), dim=-1)
        clip_value = F.normalize(proj(val_tokens).float(), dim=-1)
        return clip_global, clip_patch, clip_value

    # ------------------------------------------------------------------- text
    def encode_text(self, captions, device):
        """Returns word [B,T,CLIP_DIM] (unit), mask [B,T], pooled [B,CLIP_DIM] (unit)."""
        if self.tokenizer is None:
            raise RuntimeError("This ClipTower was built with need_text=False.")
        tokens = self.tokenizer(list(captions), padding=True, truncation=True, max_length=77,
                                return_tensors="pt")
        tokens = {key: value.to(device) for key, value in tokens.items()}
        mask = tokens["attention_mask"].bool()
        output = self.model.text_model(**tokens)
        hidden = output.last_hidden_state
        if hidden.shape[-1] != self.text_width:
            raise ValueError(f"text hidden is {hidden.shape[-1]}d, expected {self.text_width}d")
        word = F.normalize(self.model.text_projection(hidden), dim=-1)
        index = mask.sum(-1) - 1
        pooled = word[torch.arange(word.shape[0], device=word.device), index]
        # Same reason as the vision side: cosine, not an elementwise tolerance.
        reference = F.normalize(self.model.text_projection(output.pooler_output).detach().float(), dim=-1)
        cosine = float((pooled.detach().float() * reference).sum(-1).min().item())
        if cosine < 0.999:
            raise RuntimeError(
                f"EOS pooling only reaches cosine {cosine:.4f} against text_embeds; the "
                "tokenizer padding side or the pooler layout changed.")
        return word, mask, pooled

    # ----------------------------------------------------------------- vision
    @torch.no_grad()
    @torch.inference_mode()
    def encode_values(self, images, device):
        """CLIP patch tokens from the last attention layer's value projection.

        TextRegion (arXiv 2505.23769) builds a region token as sum_i m_i * v_i and shows it stays
        compatible with the text embedding space; the global [CLS] is an attention-weighted sum of
        those same values. Pooling `last_hidden_state` instead folds in the post-MLP transform,
        which is why part tokens built that way sit far from the text space.
        """
        pixels = self.processor(images=images, return_tensors="pt")["pixel_values"].to(device)
        capture = {}

        def hook(module, inputs, output):
            capture["value"] = output

        try:
            target = self.model.vision_model.encoder.layers[-1].self_attn.v_proj
        except AttributeError as error:
            raise RuntimeError("Cannot find the last vision attention value projection; the "
                               "transformers layout changed.") from error
        handle = target.register_forward_hook(hook)
        try:
            # CLIPVisionTransformer.forward() does not take return_dict in every transformers
            # release; the hook fires regardless of what the call returns.
            self.model.vision_model(pixel_values=pixels)
        finally:
            handle.remove()
        if "value" not in capture:
            raise RuntimeError("The value projection hook did not fire.")
        value = capture["value"][:, 1:, :]
        if value.shape[1] != CLIP_TOKENS:
            raise ValueError(f"CLIP gave {value.shape[1]} value tokens, spec expects "
                             f"{CLIP_TOKENS}. Fix spec.CLIP_RESOLUTION and re-extract.")
        return F.normalize(self.model.visual_projection(value).float(), dim=-1)

    def encode_images(self, images, device):
        """Returns pooled [B,CLIP_DIM] (unit) and patch [B,CLIP_TOKENS,CLIP_DIM] (unit)."""
        if self.processor is None:
            raise RuntimeError("This ClipTower was built with need_vision=False.")
        pixels = self.processor(images=images, return_tensors="pt")["pixel_values"].to(device)
        out = self.model.vision_model(pixel_values=pixels, output_hidden_states=True)
        hidden = out.last_hidden_state
        if hidden.shape[1] != CLIP_TOKENS + 1:
            raise ValueError(f"CLIP produced {hidden.shape[1]} tokens but spec expects "
                             f"{CLIP_TOKENS + 1}. Fix spec.CLIP_RESOLUTION and re-extract.")
        # Take the global row from the module's own pooler instead of slicing index 0 by hand:
        # `get_image_features` consumes exactly this tensor, and which row the pooler reads is
        # not part of the public contract across transformers versions.
        pooled_row = out.pooler_output if out.pooler_output is not None else hidden[:, 0, :]
        pooled = F.normalize(self.model.visual_projection(pooled_row).float(), dim=-1)
        patch = F.normalize(self.model.visual_projection(hidden[:, 1:, :]).float(), dim=-1)
        if not self._vision_checked:
            # One extra forward on the very first batch only. Compare by cosine, not by an
            # elementwise tolerance: a 1024-d unit vector in half precision can drift past
            # atol=1e-3 while still being the same direction.
            reference = F.normalize(
                self.model.get_image_features(pixel_values=pixels).float(), dim=-1)
            cosine = float((pooled * reference).sum(-1).min())
            if cosine < 0.999:
                raise RuntimeError(
                    f"the pooled image vector only reaches cosine {cosine:.4f} against "
                    "get_image_features; the visual pooler or projection changed. "
                    "Do not extract with this checkpoint.")
            self._vision_checked = True
        return pooled, patch


class DinoTower(nn.Module):
    """Frozen DINOv3 ViT: CLS for the near-duplicate check, patches for the part grid."""

    def __init__(self, path):
        super().__init__()
        from transformers import AutoImageProcessor, AutoModel

        self.model = AutoModel.from_pretrained(str(path))
        self.processor = AutoImageProcessor.from_pretrained(str(path))
        self.processor.size = {"height": DINO_RESOLUTION, "width": DINO_RESOLUTION}
        if getattr(self.processor, "crop_size", None) is not None:
            self.processor.crop_size = {"height": DINO_RESOLUTION, "width": DINO_RESOLUTION}
        self.registers = int(getattr(self.model.config, "num_register_tokens", 0))
        self.prefix = 1 + self.registers
        self.dim = int(self.model.config.hidden_size)
        if self.dim != 1024:
            raise ValueError(f"Expected a DINOv3 ViT-L backbone (hidden 1024), got {self.dim}.")

    @torch.no_grad()
    def encode(self, images, device, need_parts=True):
        """Returns cls [B,1024] (unit), plus mid/last patch tensors or None."""
        pixels = self.processor(images=images, return_tensors="pt")["pixel_values"].to(device)
        out = self.model(pixel_values=pixels, output_hidden_states=need_parts, return_dict=True)
        cls = F.normalize(out.last_hidden_state[:, 0, :].float(), dim=-1)
        if not need_parts:
            return cls, None, None
        last = out.last_hidden_state[:, self.prefix:, :]
        if last.shape[1] != DINO_TOKENS:
            raise ValueError(f"DINOv3 gave {last.shape[1]} patch tokens but spec expects "
                             f"{DINO_TOKENS}. Fix spec.DINO_RESOLUTION.")
        layers = out.hidden_states
        if len(layers) <= MID_DEPTH:
            raise ValueError(f"DINOv3 returned {len(layers)} hidden states, cannot read depth "
                             f"{MID_DEPTH}.")
        mid = layers[MID_DEPTH][:, self.prefix:, :]
        if mid.shape[1] != DINO_TOKENS:
            raise ValueError(f"DINOv3 depth {MID_DEPTH} gave {mid.shape[1]} patch tokens.")
        return cls, F.normalize(mid.float(), dim=-1), F.normalize(last.float(), dim=-1)
