"""A candidate-specific tangent space from DINO patch affinities and co-located Qwen values."""
import math

import torch
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm


PARTS = 4


def spatial_modes(keys):
    # A centered diffusion kernel on the image. Its eigenspaces depend only on inner products.
    keys = F.normalize(keys.float(), dim=-1)
    kernel = ((keys @ keys.transpose(1, 2) - 1) / .2).exp()
    kernel = kernel - kernel.mean(1, keepdim=True) - kernel.mean(2, keepdim=True) + kernel.mean((1, 2), keepdim=True)
    _, eigenvectors = torch.linalg.eigh(kernel.double())
    return eigenvectors[:, :, -PARTS:].transpose(1, 2).float()


@torch.no_grad()
def build(q, d):
    rng = torch.Generator().manual_seed(42)
    perm = torch.rand(d.shape[:2],generator=rng).argsort(1).to(d.device)
    result = {k:[] for k in ("aligned","shuffled","qwen","qwen_shuffled")}
    for rows in tqdm(torch.arange(len(q),device=q.device).split(256),desc="Resolve image regions"):
        x,y = q[rows],d[rows]
        value = F.normalize(x.float(),dim=-1)
        value = value-value.mean(1,keepdim=True)
        shuffled = value.gather(1,perm[rows,:,None].expand_as(value))
        for clean,corrupt,keys in (("aligned","shuffled",y),("qwen","qwen_shuffled",x)):
            region = spatial_modes(keys)
            result[clean].append((region @ value).half())
            result[corrupt].append((region @ shuffled).half())
    return {k:torch.cat(v) for k,v in result.items()}


class PartChart(nn.Module):
    def __init__(self, basis):
        super().__init__()
        width = basis.size(1)
        self.register_buffer("basis",basis)
        self.context = nn.Sequential(nn.Linear(2048,192,bias=False),nn.LayerNorm(192),nn.GELU())
        self.center = nn.Linear(192,width,bias=False)
        self.edit = nn.Linear(192,width,bias=False)
        self.axes = nn.Linear(96,width,bias=False)
        nn.init.zeros_(self.center.weight)
        nn.init.zeros_(self.edit.weight)
        nn.init.orthogonal_(self.axes.weight)

    @staticmethod
    def bounded(raw):
        return raw/(1+raw.norm(dim=1,keepdim=True))

    def query(self, task, ref):
        h = self.context((task-ref)*math.sqrt(task.size(1)))
        velocity = self.bounded(self.center(h)) @ self.basis.T
        center = F.normalize(task+velocity-(velocity*task).sum(1,keepdim=True)*task,dim=1)
        return center,self.bounded(self.edit(h))

    def gallery(self, image, measured):
        # Soft projection A^T(AA^T + eps I)^-1 A is invariant to eigenvector sign and basis rotation.
        raw = self.axes(measured.float())
        gram = raw @ raw.transpose(1,2)
        ridge = .01*gram.diagonal(dim1=1,dim2=2).mean(1).clamp_min(1e-7)
        factor = torch.linalg.cholesky(gram+ridge[:,None,None]*torch.eye(PARTS,device=raw.device))
        axes = torch.linalg.solve_triangular(factor,raw,upper=False)
        gi = (axes*(image@self.basis)[:,None]).sum(2)
        return axes,gi,axes @ axes.transpose(1,2)

    def score(self, query, edit, image, chart, point=False):
        similarity = query @ image.T
        if point:
            return similarity
        axes,gi,gram = chart
        def coordinates(v):
            return (v @ axes.flatten(0,1).T).reshape(len(v),len(image),PARTS)
        a,b = coordinates(edit),coordinates(query@self.basis)
        gu = (a*gi).sum(-1)
        qu = (a*b).sum(-1)
        norm2 = torch.einsum("qci,cij,qcj->qc",a,gram,a) - gu.square()
        # Exact cosine with normalize(g + (I - gg^T) B P_c e); no second retrieval score.
        return (similarity*(1-gu)+qu)/(1+norm2.clamp_min(0)).sqrt()
