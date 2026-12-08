"""CLIP and DINOv3 towers, in whichever format their checkpoint was published in.

COMBINER's backbone is `laion/CLIP-ViT-H-14-laion2B-s32B-b79K`, which open_clip ships as a
single `open_clip_pytorch_model.bin` state dict. This project needs per-token text hidden
states (the magnitude head reads one word at a time, the rerank matches words to parts), and
open_clip's `encode_text` only returns the pooled vector. So the open_clip path here reads
the token tensor with a forward hook on `text.ln_final` and projects it with the same matrix
open_clip uses for pooling.

Both paths are pinned by a numerical self-check at load time: the token tensor's EOT row must
reproduce the model's own pooled output, and the patch tensor's CLS row must reproduce its
own image embedding. A wrong attribute name or a changed projection therefore raises at
startup instead of silently producing garbage features.
"""

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from spec import CLIP_RESOLUTION, CLIP_TOKENS, DINO_RESOLUTION, DINO_TOKENS, MID_DEPTH


def detect_format(path):
    """open_clip first: an HF mirror of an open_clip release can also ship a config.json."""
    directory = Path(path)
    if (directory / "open_clip_pytorch_model.bin").is_file():
        return "open_clip"
    if (directory / "config.json").is_file():
        return "transformers"
    if (directory / "open_clip_model.safetensors").is_file():
        raise ValueError(
            f"{directory} only ships open_clip_model.safetensors; download the "
            "open_clip_pytorch_model.bin release of the same tag instead.")
    raise FileNotFoundError(
        f"{path} is neither a transformers CLIP (needs config.json) nor an open_clip "
        "checkpoint (needs open_clip_pytorch_model.bin).")


class ClipTower(nn.Module):
    """Text and/or vision half of one CLIP checkpoint, exposed as token tensors."""

    def __init__(self, path, need_text=True, need_vision=True):
        super().__init__()
        self.format = detect_format(path)
        self.dim = None
        self._tokenizer = None
        if self.format == "transformers":
            self._load_transformers(path, need_text, need_vision)
        else:
            self._load_open_clip(path, need_text, need_vision)

    # ---------------------------------------------------------------- loading
    def _load_transformers(self, path, need_text, need_vision):
        if need_vision:
            from transformers import CLIPImageProcessor, CLIPModel

            self.model = CLIPModel.from_pretrained(str(path))
            self.processor = CLIPImageProcessor.from_pretrained(str(path))
            self.processor.size = {"height": CLIP_RESOLUTION, "width": CLIP_RESOLUTION}
            self.dim = self.model.config.projection_dim
        else:
            from transformers import CLIPTextModelWithProjection, CLIPTokenizer

            self.model = CLIPTextModelWithProjection.from_pretrained(str(path))
            self._tokenizer = CLIPTokenizer.from_pretrained(str(path))
            self.dim = self.model.config.projection_dim
        if need_text and self._tokenizer is None:
            from transformers import CLIPTokenizer

            self._tokenizer = CLIPTokenizer.from_pretrained(str(path))

    def _load_open_clip(self, path, need_text, need_vision):
        import open_clip

        weights = Path(path) / "open_clip_pytorch_model.bin"
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            "ViT-H-14", pretrained=str(weights))
        self._tokenizer = open_clip.get_tokenizer("ViT-H-14")
        self.dim = self.model.text.text_projection.shape[-1]
        if not need_text or not need_vision:
            # open_clip loads both towers from one file; the caller simply does not use half.
            pass

    # ------------------------------------------------------------------- text
    def text_parameters(self):
        if self.format == "transformers":
            return list(self.model.parameters())
        return list(self.model.text.parameters())

    def set_text_trainable(self, flag):
        for param in self.text_parameters():
            param.requires_grad = bool(flag)

    def set_vision_trainable(self, flag):
        for param in self.vision_parameters:
            param.requires_grad = bool(flag)

    def tokenize(self, captions, device):
        if self.format == "transformers":
            tokens = self._tokenizer(list(captions), padding=True, truncation=True,
                                     max_length=77, return_tensors="pt")
            return {key: value.to(device) for key, value in tokens.items()}
        tokens = self._tokenizer(list(captions))
        input_ids = tokens if torch.is_tensor(tokens) else torch.as_tensor(tokens)
        input_ids = input_ids[:, :77].to(device)
        mask = torch.zeros_like(input_ids, dtype=torch.bool)
        mask[input_ids != 0] = True
        return {"input_ids": input_ids, "attention_mask": mask}

    @torch.no_grad()
    def encode_text_reference(self, captions, device):
        """Untouched pooled output, used only to validate the token path."""
        tokens = self.tokenize(captions, device)
        if self.format == "transformers":
            return F.normalize(self.model(**tokens).text_embeds, dim=-1)
        return F.normalize(self.model.encode_text(tokens["input_ids"]), dim=-1)

    def encode_text(self, captions, device):
        """Returns word [B,T,D] (unit), mask [B,T], pooled [B,D] (unit)."""
        tokens = self.tokenize(captions, device)
        mask = tokens["attention_mask"].bool()
        if self.format == "transformers":
            hidden = self.model(**tokens).last_hidden_state
            word = F.normalize(self.model.text_projection(hidden), dim=-1)
            index = mask.sum(-1) - 1
            pooled = word[torch.arange(word.shape[0], device=word.device), index]
            return word, mask, pooled

        captured = {}

        def hook(module, inputs, output):
            captured["hidden"] = output

        handle = self.model.text.ln_final.register_forward_hook(hook)
        try:
            pooled_raw = self.model.text(tokens["input_ids"])
        finally:
            handle.remove()
        hidden = captured["hidden"]
        projection = self.model.text.text_projection
        word = hidden @ projection if projection.dim() == 2 else projection(hidden)
        index = mask.sum(-1) - 1
        rows = torch.arange(word.shape[0], device=word.device)
        if not torch.allclose(word[rows, index], pooled_raw, atol=1e-4):
            raise RuntimeError("open_clip text token path does not reproduce its pooled output; "
                               "the ln_final hook or text_projection layout changed.")
        return F.normalize(word, dim=-1), mask, F.normalize(pooled_raw, dim=-1)

    # ----------------------------------------------------------------- vision
    @property
    def vision_parameters(self):
        return list(self.model.visual.parameters())

    def encode_images(self, images, device):
        """Returns pooled [B,D] (unit) and patch [B,CLIP_TOKENS,D] (unit)."""
        if self.format == "transformers":
            pixels = self.processor(images=images, return_tensors="pt")["pixel_values"].to(device)
            hidden = self.model.vision_model(pixel_values=pixels,
                                             output_hidden_states=True).last_hidden_state
            if hidden.shape[1] != CLIP_TOKENS + 1:
                raise ValueError(f"CLIP produced {hidden.shape[1]} tokens, expected {CLIP_TOKENS + 1}. "
                                 "Check spec.CLIP_RESOLUTION against the checkpoint.")
            pooled = F.normalize(self.model.visual_projection(hidden[:, 0, :]).float(), dim=-1)
            patch = F.normalize(self.model.visual_projection(hidden[:, 1:, :]).float(), dim=-1)
            return pooled, patch

        pixels = self.preprocess(images).to(device)
        captured = {}

        def hook(module, inputs, output):
            captured["tokens"] = output

        trunk = self.model.visual.trunk
        handle = trunk.norm.register_forward_hook(hook)
        try:
            pooled_raw = self.model.encode_image(pixels)
        finally:
            handle.remove()
        tokens = captured["tokens"]
        if tokens.shape[1] != CLIP_TOKENS + 1:
            raise ValueError(f"open_clip produced {tokens.shape[1]} tokens, expected {CLIP_TOKENS + 1}. "
                             "Check spec.CLIP_RESOLUTION against the checkpoint.")
        project = self._open_clip_vision_projection(tokens.shape[-1])
        cls = project(tokens[:, 0])
        patch = project(tokens[:, 1:])
        if not torch.allclose(F.normalize(cls, dim=-1), F.normalize(pooled_raw, dim=-1), atol=1e-4):
            raise RuntimeError("open_clip vision token path does not reproduce encode_image; "
                               "the head layout changed, check _open_clip_vision_projection.")
        return F.normalize(pooled_raw, dim=-1), F.normalize(patch, dim=-1)

    def _open_clip_vision_projection(self, width):
        visual = self.model.visual
        head = getattr(visual, "head", None)
        if isinstance(head, nn.Linear):
            return head
        project = getattr(visual, "proj", None)
        if project is not None and torch.is_tensor(project) and project.shape[0] == width:
            return lambda x: x @ project
        raise ValueError(f"Cannot find open_clip's image projection (head={type(head).__name__}, "
                         f"proj={getattr(project, 'shape', None)}).")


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
        registers = int(getattr(self.model.config, "num_register_tokens", 0))
        self.prefix = 1 + registers
        self.dim = int(self.model.config.hidden_size)
        if self.dim != 1024:
            raise ValueError(f"Expected a DINOv3 ViT-L backbone (hidden 1024), got {self.dim}.")
        self.registers = registers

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
            raise ValueError(f"DINOv3 gave {last.shape[1]} patch tokens, expected {DINO_TOKENS}. "
                             "Check spec.DINO_RESOLUTION against the checkpoint.")
        layers = out.hidden_states
        if len(layers) <= MID_DEPTH:
            raise ValueError(f"DINOv3 returned {len(layers)} hidden states, cannot read depth "
                             f"{MID_DEPTH}.")
        mid = layers[MID_DEPTH][:, self.prefix:, :]
        if mid.shape[1] != DINO_TOKENS:
            raise ValueError(f"DINOv3 depth {MID_DEPTH} gave {mid.shape[1]} patch tokens.")
        return (cls, F.normalize(mid.float(), dim=-1), F.normalize(last.float(), dim=-1))
