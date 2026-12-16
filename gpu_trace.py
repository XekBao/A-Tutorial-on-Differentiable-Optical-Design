"""Experiment 10. Device-resident version of the Experiment 09 forward model."""
import torch
import mirror
import triplet
from aiming import disk, launch
from scaling import cubic
from trace_compare import Projection, System


class DeviceProjection(Projection):
    def __init__(self,k,lens,device):
        super().__init__(k,lens)
        for key,value in vars(self).items():
            if isinstance(value,torch.Tensor):
                setattr(self,key,value.to(device))
        if not lens:
            self.indices = (mirror.IX.to(device),mirror.IY.to(device))

    def __call__(self,c):
        if self.asphere:
            return super().__call__(c)
        a = c.new_zeros(11,11).index_put(self.indices,c)
        return self.t@a@self.t.T


class DeviceSystem(System):
    """Precompute fixed glass and layout data. Validate paths outside timed passes."""
    def __init__(self,name,device='cuda',factor=1):
        super().__init__(name)
        if factor!=1:
            self.rays = (launch(disk(24*factor,.029)) if self.lens
                         else mirror.launch(48*factor,.031))
        self.rays = tuple(t.to(device) for t in self.rays)
        self.c = self.c.to(device)
        self.offset = torch.arange(4,device=device)
        self.indices = (mirror.IX.to(device),mirror.IY.to(device))
        self.degree = torch.arange(1,11,dtype=self.c.dtype,device=device)/10
        self.target = self.c.new_tensor([10.,5.])
        if self.lens:
            faces,gaps = triplet.prescription(self.x)
            self.faces = faces.to(device).unbind()
            bk,fl = (self.c.new_tensor(ns)[None,:,None,None] for ns in (triplet.S.indices,triplet.F2))
            self.indices_ratio = (1/bk,bk,1/fl,fl,1/bk,bk)
            self.shifts = tuple(self.c.new_tensor([0.,0.,float(z)])
                                for z in (6.,gaps[0],3.,gaps[1],6.,gaps[2]))

    def table(self,c):
        if not self.lens and c.ndim==1:
            return c.new_zeros(11,11).index_put(self.indices,c)
        return c

    def residual_at(self,c,h,spline,check):
        if not spline and self.lens:
            return triplet.residual(h,c)
        p = h.reshape(-1,3)
        if spline:
            if check and not ((p[:,:2]>=-10.5)&(p[:,:2]<10.5)).all():
                raise ValueError("Outside fitted domain")
            scale = (len(c)-3)/21
            i,a,da,_ = cubic(p[:,0],scale,False)
            j,b,db,_ = cubic(p[:,1],scale,False)
            rows = i[:,None]+self.offset
            cols = j[:,None]+self.offset
            patch = c[rows[:,:,None],cols[:,None,:]]
            ab = torch.bmm(a[:,None,:],patch).squeeze(1)
            sx = (torch.bmm(da[:,None,:],patch).squeeze(1)*b).sum(1)
            sy = (ab*db).sum(1)
        else:
            a,b = mirror.powers(p[:,0]/10),mirror.powers(p[:,1]/10)
            ab = a@c
            sx = (((a[:,:10]*self.degree)@c[1:])*b).sum(1)
            sy = (ab[:,1:]*(b[:,:10]*self.degree)).sum(1)
        sag = (ab*b).sum(1)
        raw = torch.stack((-sx,-sy,torch.ones_like(sag)),1).reshape_as(h)
        f = h[...,2:]-self.z0-sag.reshape(h[...,2:].shape)
        return f,raw

    def hit(self,c,p,d,spline,check):
        with torch.no_grad():
            t = (self.z0-p[...,2:])/d[...,2:]
            for _ in range(4):
                f,n = self.residual_at(c,p+t*d,spline,check)
                t = t-f/triplet.dot(n,d)
        if torch.is_grad_enabled() and (c.requires_grad or p.requires_grad or d.requires_grad):
            f,n = self.residual_at(c,p+t*d,spline,check)
            t = t-(f-f.detach())/triplet.dot(n,d).detach()
        h = p+t*d
        f,n = self.residual_at(c,h,spline,check)
        if check:
            if not ((t>0)&(f.abs()<1e-11)&(triplet.dot(n,d)>1e-6)).all():
                raise ValueError('Invalid root')
            if self.lens and not (h[...,:2].square().sum(-1)<=triplet.S.clear_radius**2).all():
                raise ValueError('Clipped ray')
        return h,torch.nn.functional.normalize(n,dim=-1)

    def detector(self,c,check=False):
        p,d = self.rays
        spline = c.ndim==2
        c = self.table(c)
        if self.lens:
            for j in range(6):
                h,n = self.hit(c if j==0 else self.faces[j],p,d,j==0 and spline,check)
                tangent = self.indices_ratio[j]*(d-n*triplet.dot(n,d))
                k = 1-triplet.dot(tangent,tangent)
                if check and not (k>0).all():
                    raise ValueError("Total internal reflection")
                d = tangent+n*k.sqrt()
                if j:
                    d = torch.nn.functional.normalize(d,dim=-1)
                p = h-self.shifts[j]
            if check and not ((p[...,2:]<0)&(d[...,2:]>0)).all():
                raise ValueError("Invalid focus")
            return p[...,:2]-p[...,2:]*d[...,:2]/d[...,2:]
        h,n = self.hit(c,p,d,spline,check)
        out = mirror.reflect(d,n,False)
        if check and not (out[:,2]<0).all():
            raise ValueError("Invalid reflection")
        return h[:,:2]+(-10-h[:,2:])*out[:,:2]/out[:,2:]

    def loss(self,xy):
        return super().loss(xy) if self.lens else (xy-self.target).square().sum(1).mean()
