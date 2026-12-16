"""Experiment 06. Lengths in mm. Normalized XY monomials of total degree <= 10."""
import math
import torch

DT = torch.float64
TERMS = [(k-j,j) for k in range(11) for j in range(k+1)]
IX, IY = torch.tensor(TERMS).T
METHODS = dict(A=(False,False), B=(True,False), C=(False,True), D=(True,True))


def initial():
    c = torch.tensor([.002*math.sin(i+1) for i in range(len(TERMS))], dtype=DT)
    c[:6] = torch.tensor([0., .012, -.009, -.46, .015, -.54], dtype=DT)
    return c


def launch(n, rotation=.013):
    r = 10*((torch.arange(n, dtype=DT)+.5)/n).sqrt()
    a = math.pi*torch.arange(4*n, dtype=DT)/(2*n)+rotation
    xy = (r[:,None,None]*torch.stack((a.cos(),a.sin()),-1)).reshape(-1,2)
    d = xy.new_tensor([.2,.1,1.])
    d = d/d.norm()
    p = torch.cat((xy,torch.full_like(xy[:,:1],40.)),1)-40*d/d[2]
    return p, d.expand_as(p)


def powers(x):
    cols = [torch.ones_like(x), x]
    for _ in range(9):
        cols.append(cols[-1]*x)
    return torch.stack(cols,1)


def surface(c, h):
    # The dense triangular coefficient table permits batched 11-column products.
    table = c.new_zeros(11,11).index_put((IX,IY), c)
    u,v,z = h.unbind(-1)
    a,b = powers(u/10),powers(v/10)
    ab = a @ table
    f = z-40-(ab*b).sum(-1)
    k = torch.arange(1,11, dtype=c.dtype)/10
    fx = -((a[:,:10]*k @ table[1:])*b).sum(-1)
    fy = -(ab[:,1:]*(b[:,:10]*k)).sum(-1)
    return f, torch.stack((fx,fy,torch.ones_like(z)),1)


def dot(a,b):
    return (a*b).sum(-1, keepdim=True)


def intersect(c, rays, implicit):
    p,d = rays
    with torch.set_grad_enabled(torch.is_grad_enabled() and not implicit):
        t = (40-p[:,2:])/d[:,2:]
        for _ in range(4):
            f,n = surface(c,p+t*d)
            t = t-f[:,None]/dot(n,d)
    if implicit and torch.is_grad_enabled():
        f,n = surface(c,p+t*d)
        t = t-(f-f.detach())[:,None]/dot(n,d).detach()
    h = p+t*d
    f,n = surface(c,h)
    if not ((f.abs()<1e-11) & (t[:,0]>0) & (dot(n,d)[:,0]>.5)).all():
        raise ValueError("Invalid mirror intersection")
    return h, torch.nn.functional.normalize(n,dim=1)


def reflect(d,n,matrix):
    if matrix:
        R = torch.eye(3,dtype=n.dtype)-2*n[:,:,None]*n[:,None,:]
        return (R @ d[:,:,None]).squeeze(-1)
    return d-2*dot(d,n)*n


def trace(c,rays,implicit,matrix):
    h,n = intersect(c,rays,implicit)
    out = reflect(rays[1],n,matrix)
    if not ((out[:,2]<0) & (h[:,2]>-10)).all():
        raise ValueError("Detector behind ray")
    return h[:,:2]+(-10-h[:,2:])*out[:,:2]/out[:,2:]


def loss(c,rays,method):
    xy = trace(c,rays,*METHODS[method])
    return (xy-xy.new_tensor([10.,5.])).square().sum(1).mean()
