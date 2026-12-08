"""Qwen3-VL-Embedding image retrieval with an optional decoder intervention.

Image sizing, chat formatting and last-token pooling follow Qwen's image demo:
https://github.com/QwenLM/Qwen3-VL-Embedding/blob/main/src/models/qwen3_vl_embedding.py
The intervention uses the native Qwen3-VL decoder from Transformers 4.57.1.
"""

import os
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, inject_adapter_in_model
from qwen_vl_utils import process_vision_info
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor
from transformers.modeling_layers import GradientCheckpointingLayer

from method import VisualEdit


INSTRUCTION = "Represent the user's input."
MIN_PIXELS = 4 * 32**2
MAX_PIXELS = 1800 * 32**2


@dataclass
class TokenSpan:
    """Packed positions and valid columns of one contiguous span per example."""

    columns: torch.Tensor
    valid: torch.Tensor

    @classmethod
    def from_bounds(cls, start, length, device):
        offsets = torch.arange(int(length.max()), dtype=torch.long)[None, :]
        valid = offsets < length[:, None]
        columns = torch.where(valid, start[:, None] + offsets, 0)
        return cls(columns.to(device), valid.to(device))

    def read(self, hidden):
        rows = torch.arange(hidden.size(0), device=hidden.device)
        return hidden[rows[:, None], self.columns].float()


@dataclass
class TokenLayout:
    terminal: torch.Tensor
    visual: TokenSpan
    edit: TokenSpan


class CIRModel(nn.Module):
    def __init__(self, model_path, mode="base", layer=14, visual_dim=256, rank=16,
                 lora_rank=8, lora_alpha=16):
        super().__init__()
        if mode not in {"base", "lora", "full"}:
            raise ValueError("mode must be base, lora or full")
        # The checkpoint is packaged in the conditional-generation layout. The
        # Qwen embedding wrapper calls this same .model and discards the LM head.
        packaged, info = Qwen3VLForConditionalGeneration.from_pretrained(
            model_path, dtype=torch.bfloat16, attn_implementation="sdpa",
            local_files_only=True, output_loading_info=True,
        )
        problems = {key: info[key] for key in ("unexpected_keys", "mismatched_keys", "error_msgs")
                    if info.get(key)}
        missing = set(info["missing_keys"]) - {"lm_head.weight"}
        if missing or problems:
            raise RuntimeError(f"Incomplete Qwen checkpoint: missing={sorted(missing)}, {problems}")
        self.backbone = packaged.model.requires_grad_(False)
        self.processor = Qwen3VLProcessor.from_pretrained(
            model_path, padding_side="right", local_files_only=True,
        )
        self.mode = mode
        self.layer = layer
        language = self.backbone.language_model
        self.depth = len(language.layers)
        self.hidden_size = language.config.hidden_size
        if not 1 <= layer < self.depth:
            raise ValueError(f"layer must be in [1, {self.depth - 1}] with downstream blocks remaining")
        if mode != "base":
            if lora_rank < 1 or lora_alpha <= 0:
                raise ValueError("LoRA rank and alpha must be positive")
            targets = [
                f"layers.{index}.self_attn.{projection}"
                for index in range(layer)
                for projection in ("q_proj", "k_proj", "v_proj", "o_proj")
            ]
            # Inject in the text decoder only. Keep one shared set of adapters
            # across query and gallery, with FP32 optimizer parameters.
            inject_adapter_in_model(LoraConfig(r=lora_rank, lora_alpha=lora_alpha,
                                               target_modules=targets), language)
            for parameter in language.parameters():
                if parameter.requires_grad:
                    parameter.data = parameter.data.float()
        self.editor = VisualEdit(self.hidden_size, visual_dim, rank) if mode == "full" else None
        self._reported = set()

    def enable_decoder_checkpointing(self):
        """Use the native Transformers 4.57.1 decoder-layer checkpoint mechanism."""
        recompute = partial(checkpoint, use_reentrant=False)
        active = []
        for number, block in enumerate(self.backbone.language_model.layers, start=1):
            if not isinstance(block, GradientCheckpointingLayer):
                raise TypeError(f"Decoder block {number} does not support native activation checkpointing")
            # The intervention pre-hook is removed before backward. Keep its original
            # autograd graph so replay never sees a different query or target forward.
            block.gradient_checkpointing = self.editor is None or number != self.layer + 1
            if block.gradient_checkpointing:
                block._gradient_checkpointing_func = recompute
                active.append(number)
        return active

    def describe(self):
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        readout = f"after block {self.layer}, before block {self.layer + 1}" if self.editor else "none"
        lora = f"blocks 1..{self.layer} (Q/K/V/O)" if self.mode != "base" else "none"
        visual = (f" | visual projection={self.hidden_size}->{self.editor.visual_basis.shape[0]} "
                  f"| transform rank={self.editor.transform.down.out_features}" if self.editor else "")
        return (f"mode={self.mode} | vision encoder blocks={self.backbone.config.vision_config.depth} "
                f"| decoder blocks={self.depth} | decoder HS levels={self.depth + 1} "
                f"(input + {self.depth} block outputs; final output normalized) | hidden={self.hidden_size}\n"
                f"intermediate HS={readout} | embedding=last valid token after final RMSNorm "
                f"| LoRA={lora}{visual} | trainable/total parameters={trainable:,}/{total:,}")

    def _adapter_tensors(self):
        weights = {name: p for name, p in self.named_parameters() if p.requires_grad}
        if self.editor is not None:
            for name, value in self.editor.state_dict(keep_vars=True).items():
                weights[f"editor.{name}"] = value
        return weights

    def adapter_state(self):
        return {key: tensor.detach().cpu() for key, tensor in self._adapter_tensors().items()}

    @torch.no_grad()
    def load_adapter_state(self, state):
        expected = self._adapter_tensors()
        if expected.keys() != state.keys():
            raise ValueError(f"Checkpoint adapter keys differ: missing={sorted(expected.keys() - state.keys())}, "
                             f"unexpected={sorted(state.keys() - expected.keys())}")
        for name, weight in expected.items():
            if weight.shape != state[name].shape or weight.dtype != state[name].dtype:
                raise ValueError(f"Checkpoint tensor {name} must be {tuple(weight.shape)} {weight.dtype}")
        for name, weight in expected.items():
            weight.copy_(state[name])

    def _inputs(self, image_paths, edits):
        if not len(image_paths) or (edits is not None and len(edits) != len(image_paths)):
            raise ValueError("Expected one image per example and, for queries, one edit per image")
        chats = []
        for index, path in enumerate(image_paths):
            content = [{"type": "image", "image": str(Path(path)), "min_pixels": MIN_PIXELS,
                        "max_pixels": MAX_PIXELS}]
            if edits is not None and edits[index].strip():
                content.append({"type": "text", "text": edits[index]})
            chats.append([{"role": "system", "content": [{"type": "text", "text": INSTRUCTION}]},
                          {"role": "user", "content": content}])
        prompts = self.processor.apply_chat_template(chats, tokenize=False, add_generation_prompt=True)
        images, _ = process_vision_info(chats, image_patch_size=16)
        inputs = self.processor(text=prompts, images=images, do_resize=False, padding=True,
                                truncation=False, return_tensors="pt")
        if inputs.input_ids.shape[1] > 8192:
            raise ValueError("An input exceeds Qwen's official 8192-token preprocessing limit")
        layout = self._layout(inputs, "gallery" if edits is None else "query")
        return inputs.to(self.backbone.device), layout

    def _layout(self, inputs, role):
        ids = inputs.input_ids
        config = self.backbone.config
        image = ids.eq(config.image_token_id)
        visual_end = ids.eq(config.vision_end_token_id)
        if not visual_end.sum(1).eq(1).all():
            raise ValueError("Each CIR example must contain one complete image")
        visual_count = image.sum(1)
        merge = config.vision_config.spatial_merge_size
        if not torch.equal(visual_count, inputs.image_grid_thw.prod(1) // merge**2):
            raise ValueError("Qwen image token count differs from the processor grid")

        # Native Qwen template orders the content as image, edit, user-turn
        # terminator, then the assistant prefix. Only the actual edit is read.
        positions = torch.arange(ids.shape[1])[None, :]
        image_end = visual_end.long().argmax(1)
        turn_end_id = self.processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
        user_end_mask = ids.eq(turn_end_id) & positions.gt(image_end[:, None])
        if not user_end_mask.sum(1).eq(1).all():
            raise ValueError("Could not isolate the Qwen user edit between image and turn terminators")
        edit_start = image_end + 1
        edit_count = user_end_mask.long().argmax(1) - edit_start
        # The official aggregation token is the last non-padding token of the
        # rendered assistant prefix. It is not selected by a literal EOS ID.
        terminal = positions.expand_as(ids).masked_fill(inputs.attention_mask.eq(0), -1).amax(1)
        if role not in self._reported and int(os.environ.get("RANK", 0)) == 0:
            self._reported.add(role)
            final_ids = ids[torch.arange(ids.size(0)), terminal].unique().tolist()
            print(f"[first {role} batch] visual tokens={visual_count.tolist()}, "
                  f"edit tokens={edit_count.tolist()}, last valid positions={terminal.tolist()} "
                  f"(0-based), pooled token ids={final_ids}", flush=True)
        device = self.backbone.device
        return TokenLayout(terminal.to(device), TokenSpan.from_bounds(image_end - visual_count, visual_count, device),
                           TokenSpan.from_bounds(edit_start, edit_count, device))

    def _encode(self, image_paths, edits=None, supervise_target=False, collect_reference=False):
        inputs, layout = self._inputs(image_paths, edits)
        rows = torch.arange(len(image_paths), device=self.backbone.device)
        state = None
        reference = None

        def intervene(module, args):
            nonlocal state, reference
            # This is the INPUT of block l+1, so early Qwen DeepStack additions
            # following block l have already been incorporated, even for l=1..3.
            hidden = args[0]
            visual = layout.visual.read(hidden)
            if supervise_target:
                state = self.editor.target(visual)
                return None
            updated, state, inherited = self.editor.edit_with_reference(
                hidden[rows, layout.terminal].float(), layout.edit.read(hidden), layout.edit.valid,
                visual, layout.visual.valid,
            )
            if collect_reference:
                reference = inherited.detach()
            rewritten = hidden.clone()
            rewritten[rows, layout.terminal] = updated.to(hidden.dtype)
            return (rewritten, *args[1:])

        use_hook = self.editor is not None and (edits is not None or supervise_target)
        handle = None
        if use_hook:
            # Blocks are zero-indexed; the public layer argument counts blocks from one.
            handle = self.backbone.language_model.layers[self.layer].register_forward_pre_hook(intervene)
        try:
            output = self.backbone(**inputs, use_cache=False, return_dict=True)
        finally:
            if handle is not None:
                handle.remove()
        pooled = output.last_hidden_state[rows, layout.terminal]
        # Qwen normalizes the native output dtype. Promote afterwards so the
        # retrieval dot product and InfoNCE accumulate in FP32 in every mode.
        return F.normalize(pooled, dim=-1).float(), state, layout.visual.valid, reference

    def encode_query(self, image_paths, edits):
        return self._encode(image_paths, edits)[0]

    def encode_gallery(self, image_paths):
        return self._encode(image_paths)[0]

    def forward(self, reference_paths, edits, target_paths, *, diagnostics=False):
        query, prediction, query_mask, reference = self._encode(reference_paths, edits, collect_reference=diagnostics)
        target, supervision, target_mask, _ = self._encode(target_paths, supervise_target=self.editor is not None)
        alignment = query.new_zeros(())
        metrics = {}
        if self.editor is not None:
            alignment, metrics = self.editor.alignment_metrics(
                prediction, query_mask, supervision, target_mask, reference=reference,
            )
        if diagnostics:
            return query, target, alignment, metrics
        return query, target, alignment
