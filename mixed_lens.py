"""Experiment 13. Physical prescription -> adjacent frames -> differentiable trace."""
import torch
import triplet
from kernel_trace import KernelSystem

GROUPS = (36,39,41,44,50,56,57)


class Rigid(KernelSystem):
    def __init__(self,m):
        if not m.lens or m.rays[0].ndim!=4 or m.rays[0].shape[2]%32:
            raise ValueError('Need full monochromatic warps')
        super().__init__(m,rigid=True)

    def tag(self,c):
        return 'rigid'

    def shapes(self):
        return ((138,),)


def rotation(ab):
    # Local to global, Ry(beta) Rx(alpha).
    a,b = ab.sin().unbind(1)
    c,d = ab.cos().unbind(1)
    return torch.stack((d,b*a,b*c,torch.zeros_like(a),c,-a,-b,d*a,d*c),1).view(-1,3,3)


class Layout:
    def __init__(self,m):
        self.m = m
        self.faces = torch.stack(m.faces)
        self.dist = torch.stack([s[2] for s in m.shifts])
        self.n = torch.stack([t.flatten() for t in m.indices_ratio[1::2]])
        self.scale = m.c.new_tensor([.0015,.75,.04,.02,.01,.005]*6+
                                    [1.]*3+[1.]*2+[.01]*3+[.5]*6+[.02]*6+[1.])
        self.eye = torch.eye(3,device=m.c.device,dtype=m.c.dtype)[None]
        self.zero = m.c.new_zeros(1)

    def physical(self,x):
        if x.ndim!=1 or len(x) not in GROUPS:
            raise ValueError('Select a complete parameter group')
        z = torch.nn.functional.pad(x,(0,57-len(x)))*self.scale
        return (self.faces+z[:36].view(6,6),self.dist[::2]+z[36:39],
                self.dist[1:4:2]+z[39:41],self.n+z[41:44,None],
                z[44:50].view(3,2),z[50:56].view(3,2),self.dist[-1]+z[56])

    def frames(self,x):
        f,t,g,n,xy,ab,bfl = self.physical(x)
        r = rotation(ab)
        starts = torch.cat((self.zero,(t[:2]+g).cumsum(0)))
        front = torch.cat((xy,starts[:,None]),1)
        back = front+r[:,:,2]*t[:,None]
        origin = torch.stack((front,back),1).reshape(6,3)
        orient = torch.stack((r,r),1).reshape(6,3,3)
        image = torch.stack((self.zero[0],self.zero[0],starts[-1]+t[-1]+bfl))
        eta = torch.stack((n.reciprocal(),n),1).reshape(6,3)
        return f,eta,origin,orient,image

    def pack(self,x):
        f,eta,o,r,image = self.frames(x)
        centers = torch.cat((o.new_zeros(1,3),o,image[None]))
        axes = torch.cat((self.eye,r,self.eye))
        to_local = axes[1:].transpose(1,2)
        shift = (centers[:-1]-centers[1:]).unsqueeze(2)
        maps = to_local@torch.cat((axes[:-1],shift),2)
        return torch.cat((f.flatten(),eta.flatten(),maps.flatten()))

    def reference(self,x,check=True):
        # Independent world-coordinate propagation, implicit PyTorch intersections.
        f,eta,o,r,image = self.frames(x)
        p,d = self.m.rays
        for j in range(6):
            h,n = self.m.hit(f[j],(p-o[j])@r[j],d@r[j],False,check)
            p = h@r[j].T+o[j]
            n = n@r[j].T
            tangent = eta[j][None,:,None,None]*(d-n*triplet.dot(d,n))
            d = tangent+n*(1-triplet.dot(tangent,tangent)).sqrt()
            if j:
                d = torch.nn.functional.normalize(d,dim=-1)
        return p[...,:2]+(image[2]-p[...,2:])*d[...,:2]/d[...,2:]
