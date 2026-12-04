"""Constrain a text-conditioned rotation to the image-edit subspace seen by both encoders."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from sr_lka.platonic.local_rotation import rotate


@torch.no_grad()
def edit_axes(q_images,d_images,ref,target,width=96):
    q = F.normalize(q_images[target]-q_images[ref],dim=1)
    d = F.normalize(d_images[target]-d_images[ref],dim=1)
    q,d = q-q.mean(0),d-d.mean(0)
    # PLS directions maximize the cross-view covariance of observed edit chords.
    shared = torch.linalg.svd((q.T @ d).double(),full_matrices=False)[0][:,:width].float()
    single = torch.linalg.eigh((q.T @ q).double())[1][:,-width:].flip(1).float()
    return shared,single


class SharedRotation(nn.Module):
    def __init__(self,basis,heads=3):
        super().__init__()
        width = basis.size(1)
        self.register_buffer("basis",basis)
        self.heads = heads
        self.cue = nn.Sequential(nn.Linear(2048,192,bias=False),nn.LayerNorm(192),nn.GELU())
        self.axes = nn.Linear(192,2*heads*width,bias=False)
        self.local = nn.Linear(width,width,bias=False)
        self.turn = nn.Linear(192,heads,bias=False)
        self.part = nn.Linear(192,heads,bias=False)
        nn.init.zeros_(self.turn.weight)

    def forward(self,task,ref,q,d,mode,valid):
        if mode=="qwen":
            d = q
        source,initial = ref@self.basis,task@self.basis
        v = initial
        h = self.cue(math.sqrt(task.size(1))*(task-ref))
        query,end = self.axes(h).reshape(len(q),2,self.heads,q.size(-1)).unbind(1)
        field = .5*(q+d)
        w = (10*torch.einsum("bpc,bhc->bhp",field,F.normalize(query,dim=-1))).softmax(-1)
        if mode=="global":
            w = torch.full_like(w,1/w.size(-1))
        center = self.local(torch.einsum("bhp,bpc->bhc",w,field))
        # The sum of absolute local turns cannot exceed the observed editing arc.
        dot = (F.normalize(source,dim=1)*F.normalize(initial,dim=1)).sum(1)
        budget = dot.clamp(-1,1).acos()*valid
        angle = budget[:,None]*self.part(h).softmax(1)*self.turn(h).tanh()
        for i in range(self.heads):
            a = F.normalize(source+center[:,i],dim=1)
            k = F.normalize(initial+end[:,i],dim=1)
            b = F.normalize(k-(a*k).sum(1,keepdim=True)*a,dim=1)
            v = rotate(v[:,None,:],a,b,angle[:,i:i+1],linear=mode=="linear")[:,0]
            if mode=="linear":
                v = F.normalize(v,dim=1)*initial.norm(dim=1,keepdim=True)
        # A block-orthogonal map in native gallery coordinates: identity on the orthogonal
        # complement. There is no learned projection after the rotation.
        return task+(v-initial)@self.basis.T
