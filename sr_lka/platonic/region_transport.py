"""Read DINO patch residuals through text-conditioned shared visual coordinates."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm

from sr_lka.platonic.patch_constraints import linear, ridge


def region_table(patches, centers):
    # NetVLAD's soft assignment and within-word residual, retaining individual visual words.
    # https://www.di.ens.fr/willow/research/netvlad/
    result = []
    for block in tqdm(patches.split(256), desc="Pool local visual residuals by training visual word"):
        x = block.to(centers)
        prob = (x @ centers.T / .07).softmax(-1)
        mass = prob.mean(1)
        local = (prob.transpose(1,2) @ x[:,:,:32]) / x.size(1) - mass[:,:,None]*centers[None,:,:32]
        # Suppress bursty repeated texture with a signed square root (improved Fisher vectors).
        local = local.sign() * local.abs().sqrt()
        result.append(torch.cat((mass.sqrt().unsqueeze(2), local), dim=2))
    return torch.cat(result)


def bridge(images, regions, fit_images):
    flat = regions.flatten(1)
    avg, var = flat[fit_images].mean(0), flat[fit_images].var(0)
    scale = (var + .1*var.mean()).sqrt()
    model = ridge(images[fit_images], ((flat-avg)/scale)[fit_images], .5)
    return dict(avg=avg, scale=scale, ridge=model)


def fields(images, regions, state, mode):
    shared = linear(images, state["ridge"]).view_as(regions)
    observed = ((regions.flatten(1)-state["avg"])/state["scale"]).view_as(regions)
    if mode == "shared":
        observed = shared
    return shared, observed


class Transport(nn.Module):
    """The query edits the local field; reference and target use the same visual decoder."""

    def __init__(self, tokens, slots=48, channels=33, hidden=320):
        super().__init__()
        self.image = nn.Sequential(nn.LayerNorm(2048), nn.Linear(2048,hidden), nn.GELU())
        self.regions = nn.Linear(slots*channels,hidden,bias=False)
        self.word = nn.Linear(2*tokens,hidden)
        self.task = nn.Sequential(nn.LayerNorm(2048),nn.Linear(2048,hidden),nn.GELU())
        self.keys = nn.Linear(channels,hidden,bias=False)
        self.slot_keys = nn.Parameter(torch.randn(slots,hidden) / math.sqrt(hidden))
        self.edit = nn.Sequential(nn.LayerNorm(3*hidden),nn.Linear(3*hidden,hidden),nn.GELU(),nn.Dropout(.2))
        self.decode = nn.Sequential(nn.LayerNorm(hidden),nn.Dropout(.1),nn.Linear(hidden,2048,bias=False))
        self.output_dim = 2048

    def decode_state(self, original, latent):
        return F.normalize(original + self.decode(latent) / math.sqrt(self.output_dim), dim=1)

    def gallery(self, images, observed):
        state = self.image(images) + self.regions(observed.flatten(1))
        return self.decode_state(images,state)

    def query(self, task, ref, shared, observed, late, early, mask):
        cue = self.task(task - ref)
        words = self.word(torch.cat((late.float(),early.float()),dim=-1) * math.sqrt(late.size(-1)))
        weights = ((words*cue[:,None]).sum(-1)/math.sqrt(cue.size(-1))).masked_fill(~mask,-1e4).softmax(1)
        wording = ((weights*mask)[:,:,None]*words).sum(1)
        # Address slots using only the part predicted by the same image in Qwen space.
        # The selected values may contain visual detail that the bridge failed to predict.
        keys = self.keys(shared) + self.slot_keys
        keep = torch.sigmoid((keys*(cue+wording)[:,None]).sum(-1)/math.sqrt(cue.size(-1)))
        retained = self.regions((observed*keep[:,:,None]).flatten(1))
        changed = self.edit(torch.cat((cue,wording,self.image(ref)),dim=1))
        return self.decode_state(task,changed+retained)
