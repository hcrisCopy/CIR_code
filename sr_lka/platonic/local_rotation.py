"""Learn localized orthogonal edits in the common coordinates of two frozen visual encoders."""
import math

import torch
from torch import nn
from torch.nn import functional as F


def centered(field):
    return field-field.mean(1,keepdim=True)


def whiten(x):
    g = x.flatten(0,1).double()
    cov = g.T@g/len(g)
    val,vec = torch.linalg.eigh(cov)
    return ((vec*(val.clamp_min(.03*val[-1]).rsqrt()))@vec.T).float()


@torch.no_grad()
def bridge(q,d):
    """Orthogonal Procrustes on within-image variation after removing average position effects."""
    q,d = centered(q.float()),centered(d.float())
    qp,dp = q.mean(0),d.mean(0)
    q,d = q-qp,d-dp
    qw,dw = whiten(q),whiten(d)
    x,y = (d@dw).flatten(0,1),(q@qw).flatten(0,1)
    u,_,vh = torch.linalg.svd((x.T@y).double(),full_matrices=False)
    # Dataset transfer carries all four source-fitted statistics with the same weights.
    return dict(qp=qp,dp=dp,qw=qw,dw=dw@(u@vh).float())


def coordinates(q,d,frame):
    q = F.normalize((centered(q.float())-frame["qp"])@frame["qw"],dim=-1)
    d = F.normalize((centered(d.float())-frame["dp"])@frame["dw"],dim=-1)
    return q,d


def rotate(x,a,b,angle,linear=False):
    """Exact Givens action in the oriented plane (a,b), fixing its orthogonal complement."""
    xa,xb = (x*a[:,None]).sum(-1),(x*b[:,None]).sum(-1)
    if linear:
        return x+angle[:,:,None]*(xa[:,:,None]*b[:,None]-xb[:,:,None]*a[:,None])
    s,c = angle.sin(),angle.cos()-1
    return x+(c*xa-s*xb)[:,:,None]*a[:,None]+(s*xa+c*xb)[:,:,None]*b[:,None]


class LocalRotation(nn.Module):
    def __init__(self,width=96,heads=3):
        super().__init__()
        self.heads = heads
        self.edit = nn.Sequential(nn.Linear(2048,192,bias=False),nn.LayerNorm(192),nn.GELU())
        self.planes = nn.Linear(192,2*heads*width,bias=False)
        self.turn = nn.Linear(192,heads,bias=False)
        self.read = nn.Linear(width*heads,2048,bias=False)
        # Identity on every input at initialization, independent of the random frame.
        nn.init.zeros_(self.turn.weight)

    def forward(self,task,ref,q,d,mode,valid):
        if mode=="qwen":
            d = q
        h = self.edit(math.sqrt(task.size(1))*(task-ref))
        query,key = self.planes(h).reshape(len(q),2,self.heads,q.size(-1)).unbind(1)
        query,key = F.normalize(query,dim=-1),F.normalize(key,dim=-1)
        # A region must match the edit in both coordinate systems. Averaging these two
        # inner products is the log of the geometric mean of their soft attention weights.
        field = .5*(q+d)
        log_attention = 10*torch.einsum("bpc,bhc->bhp",field,query)
        support = log_attention.softmax(-1)
        turn = math.pi*torch.tanh(self.turn(h))*valid[:,None]
        displacements = []
        for i in range(self.heads):
            weights = support[:,i]
            a = F.normalize(torch.einsum("bp,bpc->bc",weights,field),dim=-1)
            k = key[:,i]
            b = F.normalize(k-(k*a).sum(1,keepdim=True)*a,dim=-1)
            angle = turn[:,i,None]*torch.sigmoid(log_attention[:,i])
            # The identical local rotation acts on both registered fields. Linearity
            # lets us apply it once to their barycenter.
            moved = rotate(field,a,b,angle,linear=mode=="linear")-field
            displacements.append(torch.einsum("bp,bpc->bc",weights,moved))
        v = self.read(torch.cat(displacements,dim=1))
        # Lift the local displacement to the tangent of the Qwen query sphere, then
        # follow its geodesic; the gallery remains a single precomputed unit vector.
        v = v-(v*task).sum(1,keepdim=True)*task
        angle = v.norm(dim=1,keepdim=True)
        return F.normalize(angle.cos()*task+torch.sinc(angle/math.pi)*v,dim=1)
