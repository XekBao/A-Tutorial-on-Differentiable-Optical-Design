"""Experiment 09: matched Newton paths for native and spline surface models."""
import torch
import mirror
import triplet
from aiming import design, disk, launch
from fit_surface import basis, grid, evaluate, reference
from optics import field_mse


class Projection:
    """Map native coefficients to the Experiment 08 least-squares spline."""
    def __init__(self,k,asphere,n=512):
        x = grid(n)
        q,r = torch.linalg.qr(basis(x,k),mode='reduced')
        p = torch.linalg.solve_triangular(r,q.T,upper=True)
        self.asphere = asphere
        if asphere:
            self.p = p
            self.r2 = x[:,None].square()+x[None,:].square()
            self.high = torch.stack([p @ (self.r2/100)**i @ p.T for i in range(2,6)])
        else:
            self.t = p @ mirror.powers(x/10)

    def __call__(self,c):
        if self.asphere:
            curvature,conic = c[:2].unbind()
            sag = curvature*self.r2/(1+(1-(1+conic)*curvature.square()*self.r2).sqrt())
            return self.p@sag@self.p.T + (c[2:,None,None]*self.high).sum(0)
        a = c.new_zeros(11,11).index_put((mirror.IX,mirror.IY),c)
        return self.t@a@self.t.T


class System:
    def __init__(self,name):
        self.c = reference(name)
        self.lens = name=='asphere'
        self.z0 = 0. if self.lens else 40.
        if self.lens:
            self.rays = launch(disk(24,.029))
            self.x = design()
            self.eta = 1/self.c.new_tensor(triplet.S.indices)[None,:,None,None]
        else:
            self.rays = mirror.launch(48,.031)

    def residual(self,c,h):
        if c.ndim==1:
            if self.lens:
                return triplet.residual(h,c)
            f,n = mirror.surface(c,h)
            return f[:,None],n
        sag,s = evaluate((c,None),h[...,:2])
        return h[...,2:]-self.z0-sag[...,None],torch.cat((-s,torch.ones_like(s[...,:1])),-1)

    def intersect(self,c):
        p,d = self.rays
        with torch.no_grad():
            t = (self.z0-p[...,2:])/d[...,2:]
            for _ in range(4):
                f,n = self.residual(c,p+t*d)
                t = t-f/triplet.dot(n,d)
        if torch.is_grad_enabled() and c.requires_grad:
            f,n = self.residual(c,p+t*d)
            t = t-(f-f.detach())/triplet.dot(n,d).detach()
        h = p+t*d
        f,n = self.residual(c,h)
        if not ((t>0)&(f.abs()<1e-11)&(triplet.dot(n,d)>1e-6)).all():
            raise ValueError('Invalid root')
        return h,torch.nn.functional.normalize(n,dim=-1)

    def detector(self,c):
        h,n = self.intersect(c)
        d = self.rays[1]
        if self.lens:
            tangent = self.eta*(d-n*triplet.dot(n,d))
            out = tangent+n*(1-triplet.dot(tangent,tangent)).sqrt()
            return triplet.trace(self.x,(h-h.new_tensor([0.,0.,6.]),out),True,start=1)
        out = mirror.reflect(d,n,False)
        if not (out[:,2]<0).all():
            raise ValueError('Invalid outgoing direction')
        return h[:,:2]+(-10-h[:,2:])*out[:,:2]/out[:,2:]

    def loss(self,xy):
        if self.lens:
            return field_mse(xy).mean()
        return (xy-xy.new_tensor([10.,5.])).square().sum(1).mean()
