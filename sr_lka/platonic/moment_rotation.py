"""Transport the local cross-encoder second moment by a shared field of proper rotations."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from sr_lka.platonic.local_rotation import rotate


WIDTH = 24


def moment(q,d):
    # Polarization of two co-located observations. The result transforms as O S O^T.
    cov = q.transpose(-1,-2)@d/q.size(-2)
    return .5*(cov+cov.transpose(-1,-2))


def packed(c):
    i,j = torch.triu_indices(WIDTH,WIDTH,device=c.device)
    return c[...,i,j]*torch.where(i==j,1.,math.sqrt(2.))


class FieldEdit(nn.Module):
    """Apply the same local Givens action to both measurements before composing the target statistic."""
    def __init__(self,heads=3):
        super().__init__()
        self.heads = heads
        self.intent = nn.Sequential(nn.Linear(2048,128,bias=False),nn.LayerNorm(128),nn.GELU())
        self.plane = nn.Linear(128,2*heads*WIDTH,bias=False)
        self.turn = nn.Linear(128,heads,bias=False)
        nn.init.zeros_(self.turn.weight)

    def forward(self,task,ref,q,d,valid,mode):
        h = self.intent(math.sqrt(task.size(1))*(task-ref))
        keys,goals = F.normalize(self.plane(h).reshape(len(q),2,self.heads,WIDTH),dim=-1).unbind(1)
        turns = math.pi*self.turn(h).tanh()*valid[:,None]
        for i in range(self.heads):
            avg = .5*(q+d)
            activation = (avg*keys[:,i,None]).sum(-1)*math.sqrt(WIDTH)
            att = activation.softmax(1)
            a = F.normalize((avg*att[:,:,None]).sum(1),dim=1)
            v = goals[:,i]
            b = F.normalize(v-(v*a).sum(1,keepdim=True)*a,dim=1)
            angle = turns[:,i,None]*activation.sigmoid()
            if mode=="rigid":
                angle = angle.mean(1,keepdim=True).expand_as(angle)
            q = rotate(q,a,b,angle)
            d = rotate(d,a,b,angle)
        return packed(moment(q,d))


class Chart(nn.Module):
    """Use one angular chart for observed gallery moments and predicted query moments."""
    def __init__(self,basis):
        super().__init__()
        self.register_buffer("basis",basis)
        self.axis = nn.Linear(WIDTH*(WIDTH+1)//2,basis.size(1),bias=False)
        self.fraction = nn.Parameter(torch.tensor(-1.4))

    def forward(self,x,z):
        coord = x@self.basis
        start = F.normalize(coord,dim=1)
        dest = F.normalize(self.axis(z),dim=1)
        cosine = (start*dest).sum(1,keepdim=True).clamp(-1+1e-6,1-1e-6)
        tangent = F.normalize(dest-cosine*start,dim=1)
        angle = self.fraction.sigmoid()*cosine.acos()
        moved = coord.norm(dim=1,keepdim=True)*(angle.cos()*start+angle.sin()*tangent)
        return x+(moved-coord)@self.basis.T
