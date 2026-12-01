"""Load TIP26-COMBINER and stream this project's original images on demand."""

from contextlib import chdir
import importlib.util
from pathlib import Path

from PIL import Image
import torch
from torch import nn
import torch.distributed as dist
from torch.distributed.nn.functional import all_gather
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from torch.utils.data import Dataset
from open_clip.transform import PreprocessCfg, image_transform_v2

from .prepare import SOURCE, verify


WEIGHT = Path("Pretrain_Model/CLIP-ViT-H-14-laion2B-s32B-b79K/open_clip_pytorch_model.bin")


def author_module(name):
    spec = importlib.util.spec_from_file_location(f"tip26_{name}", SOURCE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def create_model(path, global_tokens=4, local_tokens=4, temperature=0.1):
    verify()
    # The released model uses a path relative to cwd. Resolve the parent before
    # following any symlink to our shared data volume.
    path = Path(path).absolute()
    if not path.is_file() or path.parts[-len(WEIGHT.parts):] != WEIGHT.parts:
        raise FileNotFoundError(f"Expected the published weight layout ending in {WEIGHT}, got {path}")
    with chdir(path.parents[len(WEIGHT.parts) - 1]):
        model = author_module("model").COMBINER(
            hidden_dim=1024, global_token_num=global_tokens, local_token_num=local_tokens, t=temperature
        )
    # Exactly the two transforms returned by open_clip 2.24's factory.
    pp = PreprocessCfg(**model.backbone.clip.visual.preprocess_cfg)
    return model, image_transform_v2(pp, is_train=True), image_transform_v2(pp, is_train=False)


class Images(Dataset):
    def __init__(self, bench, rows, transform, role):
        self.paths, self.rows, self.transform, self.role = bench.image_paths, rows, transform, role

    def image(self, name):
        with Image.open(self.paths[name]) as img:
            return self.transform(img.convert("RGB"))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        if self.role == "gallery":
            return self.image(row)
        if self.role == "query":
            return self.image(row.reference), row.caption
        return self.image(row.reference), row.caption, self.image(row.target)


class TrainingObjective(nn.Module):
    """Preserve the global similarity matrices when replaying encoder microbatches."""

    def __init__(self, model, microbatch):
        super().__init__()
        self.model, self.microbatch = model, microbatch

    def prototypes(self, reference, captions, target):
        return self.model.compose_feature(reference, captions)[0], self.model.target_fea(target)[0]

    def forward(self, reference, captions, target, centers):
        size = len(reference)
        # On one GPU with an unsplit batch, run the authors' complete forward/loss.
        distributed = dist.is_initialized() and dist.get_world_size() > 1
        if not distributed and (not self.microbatch or self.microbatch >= size):
            cluster = None
            if centers is not None:
                cluster = {"im2cluster": [torch.arange(size, device=target.device)],
                           "centroids": [centers], "density": [None]}
            return self.model.compute_loss(reference, captions, target, cluster, 0)

        step = self.microbatch or size
        chunks = []
        for start in range(0, size, step):
            idx = slice(start, start + step)
            inputs = (reference[idx], captions[idx], target[idx])
            if step < size:
                chunks.append(checkpoint(self.prototypes, *inputs, use_reentrant=False))
            else:
                chunks.append(self.prototypes(*inputs))
        query_proto, target_proto = (torch.cat(items) for items in zip(*chunks))
        if distributed:
            query_proto = torch.cat(all_gather(query_proto.contiguous()))
            target_proto = torch.cat(all_gather(target_proto.contiguous()))

        # The four losses and detach direction follow COMBINER.compute_loss.
        query = F.normalize(query_proto.mean(1), dim=-1)
        target = F.normalize(target_proto.mean(1), dim=-1)
        teacher = (F.normalize(target_proto, dim=-1) * self.model.local_weight[None, :, None]).flatten(1)
        losses = {"rank": self.model.info_nce(query, target),
                  "kl_p": self.model.kl_div(query, target, teacher, teacher, self.model.t),
                  "cls": query.new_zeros(()), "kl_c": query.new_zeros(())}
        if centers is not None:
            target_logits, query_logits = target @ centers.T, query @ centers.T
            losses["cls"] = F.cross_entropy(target_logits, torch.arange(len(target), device=target.device))
            losses["kl_c"] = F.kl_div(query_logits.log_softmax(-1), target_logits.softmax(-1), reduction="batchmean")
        return losses
