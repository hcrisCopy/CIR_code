"""Principal angles of the Qwen and DINO patch eigenspaces, expressed in pixel coordinates."""
import torch
from torch.nn import functional as F
from tqdm import tqdm

from sr_lka.platonic.part_chart import PARTS, spatial_modes


def consensus(q, d):
    # Left and right principal vectors are matched directions in the two spatial subspaces.
    a,s,bh = torch.linalg.svd(q @ d.transpose(1,2),full_matrices=False)
    left = a.transpose(1,2) @ q
    right = bh @ d
    middle = (left+right)/(2*(1+s[:,:,None])).sqrt()
    return middle*s[:,:,None],s


@torch.no_grad()
def build(q,d):
    gen = torch.Generator().manual_seed(42)
    perm = torch.rand(q.shape[:2],generator=gen).argsort(1).to(q.device)
    values = {k:[] for k in ("aligned","shuffled","qwen","qwen_shuffled","dino","dino_shuffled")}
    measurements = []
    max_invariance_error = 0.
    for rows in tqdm(torch.arange(len(q),device=q.device).split(256),desc="Compare local eigenspaces"):
        x,y = q[rows],d[rows]
        a,b = spatial_modes(x),spatial_modes(y)
        joint,s = consensus(a,b)
        value = F.normalize(x.float(),dim=-1)
        value -= value.mean(1,keepdim=True)
        other = value.gather(1,perm[rows,:,None].expand_as(value))
        for k,c,region in (("aligned","shuffled",joint),("qwen","qwen_shuffled",a),("dino","dino_shuffled",b)):
            values[k].append((region@value).half())
            values[c].append((region@other).half())
        # Keep absolute positions in the wrong-image control; keep image identity in the position permutation.
        # The final block can contain a single image. Match images from the preceding block in that case.
        wrong = b.roll(1,0) if len(rows)>1 else previous[:1]
        shuffled = b.gather(2,perm[rows,None,:].expand_as(b))
        base = lambda u: (a@u.transpose(1,2)).square().sum((1,2))/PARTS
        measurements.append(torch.stack((s.square().mean(1),base(wrong),base(shuffled)),1).cpu())
        if int(rows[0])==0:
            rotation = torch.linalg.qr(torch.randn(y.size(2),y.size(2),generator=gen))[0].to(y.device)
            rotated = spatial_modes(y[:8].float()@rotation)
            max_invariance_error = float((b[:8].transpose(1,2)@b[:8]-rotated.transpose(1,2)@rotated).abs().max())
        previous = b
    stats = torch.cat(measurements)
    report = dict(images=len(stats),matched=float(stats[:,0].mean()),same_position_other_image=float(stats[:,1].mean()),
                  shuffled_positions=float(stats[:,2].mean()),rotation_projector_error=max_invariance_error)
    return {k:torch.cat(v) for k,v in values.items()},report
