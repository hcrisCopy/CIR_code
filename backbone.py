"""Single-tower CLIP-ViT-H/14 backbone exposing pre-pooling spatial and value tokens.

Loads `laion/CLIP-ViT-H-14-laion2B-s32B-b79K` via plain Hugging Face `transformers`
(`config.json` + `model.safetensors`). A single vision forward pass returns:
  * clip_global: final pooled global [CLS] projection [B, 1024]
  * clip_patch:  pre-pooling spatial patch tokens [B, 256, 1024]
  * clip_value:  last self-attention value projection tokens [B, 256, 1024]
"""

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from spec import CLIP_DIM, CLIP_RESOLUTION, CLIP_TOKENS

REQUIRED_FILES = ("config.json", "model.safetensors")
DOWNLOAD_HINT = (
    "hf download laion/CLIP-ViT-H-14-laion2B-s32B-b79K \\\n"
    '  --include "config.json" "model.safetensors" "preprocessor_config.json" \\\n'
    '            "tokenizer_config.json" "tokenizer.json" "vocab.json" \\\n'
    '            "merges.txt" "special_tokens_map.json" \\\n'
    "  --local-dir ../CIR_data/pretrained/CLIP-ViT-H-14-laion2B-s32B-b79K"
)


def check_checkpoint(path):
    directory = Path(path)
    missing = [name for name in REQUIRED_FILES if not (directory / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"{path} is missing {missing}; expected transformers CLIP bundle.\n{DOWNLOAD_HINT}"
        )
    return directory


class ClipTower(nn.Module):
    """CLIP dual-tower wrapper with top-K vision unfreezing and single-pass pre-pooling hooks."""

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
            raise ValueError(
                f"{path} projects to {self.dim}d but spec.CLIP_DIM is {CLIP_DIM}."
            )
        if need_text:
            from transformers import CLIPTokenizer

            self.tokenizer = CLIPTokenizer.from_pretrained(self.path)
            text_config = getattr(self.model.config, "text_config", self.model.config)
            self.text_width = int(text_config.hidden_size)
        else:
            self.tokenizer = None
            self.text_width = None

    @property
    def text_parameters(self):
        return [
            param
            for name, param in self.model.named_parameters()
            if name.startswith("text_model") or name.startswith("text_projection")
        ]

    @property
    def vision_parameters(self):
        return [
            param
            for name, param in self.model.named_parameters()
            if name.startswith("vision_model") or name.startswith("visual_projection")
        ]

    @property
    def vision_trainable_parameters(self):
        return [p for p in self.vision_parameters if p.requires_grad]

    @property
    def vision_num_layers(self):
        if not hasattr(self.model, "vision_model"):
            return 0
        return len(self.model.vision_model.encoder.layers)

    def text_trainable_named_parameters(self):
        return [
            (n, p)
            for n, p in self.model.named_parameters()
            if (n.startswith("text_model") or n.startswith("text_projection")) and p.requires_grad
        ]

    def vision_trainable_named_parameters(self):
        return [
            (n, p)
            for n, p in self.model.named_parameters()
            if (n.startswith("vision_model") or n.startswith("visual_projection")) and p.requires_grad
        ]

    def set_text_trainable(self, flag):
        for param in self.text_parameters:
            param.requires_grad = bool(flag)

    def set_vision_trainable(self, flag):
        for param in self.vision_parameters:
            param.requires_grad = bool(flag)

    def set_vision_top_k_trainable(self, num_layers, grad_checkpoint=False):
        """Freeze bottom (L - k) ViT blocks and unfreeze top k blocks + post_layernorm + projection."""
        if not hasattr(self.model, "vision_model"):
            raise RuntimeError("set_vision_top_k_trainable requires ClipTower(need_vision=True).")
        self.set_vision_trainable(False)
        k = int(num_layers)
        layers = self.model.vision_model.encoder.layers
        total = len(layers)
        if k <= 0:
            return
        if k >= total:
            self.set_vision_trainable(True)
        else:
            for layer in layers[total - k :]:
                for p in layer.parameters():
                    p.requires_grad = True
            for p in self.model.vision_model.post_layernorm.parameters():
                p.requires_grad = True
            for p in self.model.visual_projection.parameters():
                p.requires_grad = True
        if grad_checkpoint:
            try:
                self.model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            except TypeError:
                self.model.gradient_checkpointing_enable()

    def encode_images_online(self, pixel_values, need_tokens=True):
        """Differentiable single-pass vision forward returning (global, cpatch, cvalue)."""
        if not hasattr(self.model, "vision_model"):
            raise RuntimeError("This ClipTower was built with need_vision=False.")
        proj = self.model.visual_projection
        if not need_tokens:
            out = self.model.vision_model(pixel_values=pixel_values)
            hidden = out.last_hidden_state
            pooled_row = out.pooler_output if out.pooler_output is not None else hidden[:, 0, :]
            clip_global = F.normalize(proj(pooled_row).float(), dim=-1)
            return clip_global, None, None

        capture = {}

        def hook(_module, _inputs, output):
            capture["value"] = output

        try:
            target = self.model.vision_model.encoder.layers[-1].self_attn.v_proj
        except AttributeError as error:
            raise RuntimeError("Cannot locate last vision attention v_proj layer.") from error
        handle = target.register_forward_hook(hook)
        try:
            out = self.model.vision_model(pixel_values=pixel_values)
        finally:
            handle.remove()
        if "value" not in capture:
            raise RuntimeError("The last-attention value projection hook did not fire.")

        hidden = out.last_hidden_state
        if hidden.shape[1] != CLIP_TOKENS + 1:
            raise ValueError(
                f"CLIP produced {hidden.shape[1]} tokens, expected {CLIP_TOKENS + 1}."
            )
        pooled_row = out.pooler_output if out.pooler_output is not None else hidden[:, 0, :]
        patch_tokens = hidden[:, 1:, :]
        val_tokens = capture["value"][:, 1:, :]

        clip_global = F.normalize(proj(pooled_row).float(), dim=-1)
        clip_patch = F.normalize(proj(patch_tokens).float(), dim=-1)
        clip_value = F.normalize(proj(val_tokens).float(), dim=-1)
        return clip_global, clip_patch, clip_value

    def encode_text(self, captions, device):
        """Return unit per-token word embeddings [B, T, D], attention mask [B, T], and EOS [B, D]."""
        if self.tokenizer is None:
            raise RuntimeError("This ClipTower was built with need_text=False.")
        tokens = self.tokenizer(
            list(captions), padding=True, truncation=True, max_length=77, return_tensors="pt"
        )
        tokens = {key: value.to(device) for key, value in tokens.items()}
        mask = tokens["attention_mask"].bool()
        output = self.model.text_model(**tokens)
        hidden = output.last_hidden_state
        if hidden.shape[-1] != self.text_width:
            raise ValueError(f"text hidden is {hidden.shape[-1]}d, expected {self.text_width}d")
        word = F.normalize(self.model.text_projection(hidden), dim=-1)
        index = mask.sum(-1) - 1
        pooled = word[torch.arange(word.shape[0], device=word.device), index]
        reference = F.normalize(
            self.model.text_projection(output.pooler_output).detach().float(), dim=-1
        )
        cosine = float((pooled.detach().float() * reference).sum(-1).min().item())
        if cosine < 0.999:
            raise RuntimeError(
                f"EOS pooling cosine {cosine:.4f} disagrees with pooler_output; check tokenizer."
            )
        return word, mask, pooled

    @torch.inference_mode()
    def encode_global_images(self, images, device):
        """Frozen global image embedding extraction used by extract.py."""
        if self.processor is None:
            raise RuntimeError("This ClipTower was built with need_vision=False.")
        pixels = self.processor(images=images, return_tensors="pt")["pixel_values"].to(device)
        out = self.model.vision_model(pixel_values=pixels)
        hidden = out.last_hidden_state
        if hidden.shape[1] != CLIP_TOKENS + 1:
            raise ValueError(
                f"CLIP produced {hidden.shape[1]} tokens, expected {CLIP_TOKENS + 1}."
            )
        pooled_row = out.pooler_output if out.pooler_output is not None else hidden[:, 0, :]
        pooled = F.normalize(self.model.visual_projection(pooled_row).float(), dim=-1)
        if not self._vision_checked:
            reference = F.normalize(
                self.model.get_image_features(pixel_values=pixels).float(), dim=-1
            )
            cosine = float((pooled * reference).sum(-1).min())
            if cosine < 0.999:
                raise RuntimeError(
                    f"Pooled image vector cosine {cosine:.4f} disagrees with get_image_features."
                )
            self._vision_checked = True
        return pooled
