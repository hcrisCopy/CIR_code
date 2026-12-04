"""Expose the last Qwen token's native attention grouped by independently measured visual parts."""
from contextlib import ExitStack

import torch
from torch.nn import functional as F
from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb

from sr_lka.platonic.patch_alignment import overlap_weights
from sr_lka.platonic.target_intent import PROMPT


def membership(footprint, mass, h, w):
    # Bayes' rule maps each 7x7 cell to a distribution over the nine physical parts.
    joint = (footprint.float() * mass[:, None]).T
    coarse = joint / joint.sum(-1, keepdim=True)
    lift = torch.kron(overlap_weights(h), overlap_weights(w)).T.to(coarse)
    out = (h * w / 49) * lift @ coarse
    if (out.sum(1) - 1).abs().max() > 1e-5:
        raise ValueError("Region coverage is not a partition of visual attention")
    return out


def finish(decoder, post_attention):
    layer = decoder.layers[-1]
    last = post_attention + layer.mlp(layer.post_attention_layernorm(post_attention))
    return F.normalize(F.normalize(decoder.norm(last), dim=-1).float(), dim=-1)


@torch.no_grad()
def extract(wrapper, images, edits, regions):
    chats = [wrapper.format_model_input(image=str(p.resolve()), text=t if t.strip() else None, instruction=PROMPT)
             for p,t in zip(images, edits, strict=True)]
    inp = wrapper._preprocess_inputs(chats).to(wrapper.model.device)
    decoder = wrapper.model.language_model
    layer = decoder.layers[-1]
    cfg = wrapper.model.config
    last = inp.attention_mask.size(1) - 1 - inp.attention_mask.flip([1]).argmax(1)
    rows = torch.arange(len(edits), device=last.device)
    saved = {}

    def capture(module, args, kwargs):
        x = kwargs["hidden_states"]
        shape = (*x.shape[:2], -1, module.head_dim)
        q = module.q_norm(module.q_proj(x).view(shape)).transpose(1, 2)
        k = module.k_norm(module.k_proj(x).view(shape)).transpose(1, 2)
        v = module.v_proj(x).view(shape).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, *kwargs["position_embeddings"])
        q = q.transpose(1, 2)[rows, last]
        heads = q.size(1)
        k = k.repeat_interleave(heads // k.size(1), dim=1)
        v = v.repeat_interleave(heads // v.size(1), dim=1)
        att = (q[:, :, None].float() * k.float()).sum(-1) * module.scaling
        att = att.masked_fill(~inp.attention_mask[:, None].bool(), -torch.inf).softmax(-1)
        native = torch.einsum("bhn,bhnd->bhd", att, v.float())
        saved["expected"] = native
        for key, (footprint, mass) in regions.items():
            pm, pv = [], []
            for i, (t,h,w) in enumerate(inp.image_grid_thw.tolist()):
                merge = cfg.vision_config.spatial_merge_size
                mask = inp.input_ids[i].eq(cfg.image_token_id)
                if t != 1 or mask.sum() != h*w//merge**2:
                    raise ValueError("Incorrect Qwen image span")
                m = membership(footprint[i], mass[i], h//merge, w//merge)
                buckets = att.new_zeros((mask.numel(), 10))
                buckets[:, 0] = (~mask).float()
                buckets[mask, 1:] = m
                pm.append(att[i] @ buckets)
                pv.append(torch.einsum("hn,nj,hnd->hjd", att[i], buckets, v[i].float()))
                if i == 0:
                    weights = torch.linspace(-1., 1., 10, device=att.device).exp()
                    explicit = att[i] * (buckets @ weights)
                    explicit = F.normalize(explicit, p=1, dim=-1)
                    direct = torch.einsum("hn,hnd->hd", explicit, v[i].float())
                    grouped = (pv[-1] * weights[None,:,None]).sum(1) / (pm[-1] @ weights)[:,None]
                    torch.testing.assert_close(grouped, direct, atol=2e-4, rtol=2e-4)
            prob, val = torch.stack(pm), torch.stack(pv)
            if (prob.sum(-1)-1).abs().max() > 1e-5 or (val.sum(2)-native).abs().max() > 2e-4:
                raise ValueError("Part sufficient statistics lost native attention")
            saved[key + "_p"] = prob.cpu()
            saved[key + "_v"] = val.half().cpu()

    def capture_native(module, args):
        value = args[0][rows, last]
        exact = value.float().reshape_as(saved["expected"])
        if F.cosine_similarity(exact.flatten(1), saved.pop("expected").flatten(1)).min() < .999:
            raise ValueError("Grouped terminal attention differs from the native SDPA output")

    def capture_residual(module, args):
        saved["residual"] = args[0][rows, last].cpu()

    with ExitStack() as hooks:
        hooks.enter_context(layer.self_attn.register_forward_pre_hook(capture, with_kwargs=True))
        hooks.enter_context(layer.self_attn.o_proj.register_forward_pre_hook(capture_native))
        hooks.enter_context(layer.post_attention_layernorm.register_forward_pre_hook(capture_residual))
        raw = wrapper.forward(inp)
    output = wrapper._pooling_last(raw["last_hidden_state"], raw["attention_mask"])
    saved["native"] = F.normalize(F.normalize(output, dim=-1).float(), dim=-1).cpu()
    replay = finish(decoder, saved["residual"].to(last.device))
    if (replay * saved["native"].to(last.device)).sum(1).min() < .9999:
        raise ValueError("Terminal residual replay differs from the official query")
    return saved


def read(decoder, residual, prob, val, gates):
    # Each token keeps its own key and value. Reweight only the marginal over parts.
    weight = F.pad(gates, (1, 0)).exp()
    post = weight / (weight * prob).sum(-1, keepdim=True)
    delta = ((post-1).unsqueeze(-1) * val.float()).sum(-2).flatten(1)
    output = decoder.layers[-1].self_attn.o_proj(delta.to(residual.dtype))
    return finish(decoder, residual + output)
