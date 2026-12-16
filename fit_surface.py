"""Experiment 08. Fit local sag in mm; evaluate heights, slopes and detector hits."""
import json
import math
import torch
import mirror
import triplet
from aiming import ROOT, DT, design, launch, disk
from scaling import cubic


def reference(name):
    if name == 'asphere':
        return triplet.prescription(design())[0][0]
    if name == 'initial':
        return mirror.initial()
    if name != 'mirror':
        raise ValueError(name)
    data = json.loads((ROOT/'reports/data/mirror.json').read_text(encoding='utf8'))
    return torch.tensor(data['optimization']['B'][0]['params'],dtype=DT)


def analytic(c,xy):
    if len(c)==6:
        z,slope = triplet.sag(xy.square().sum(-1),c)
        return z,xy*slope[...,None]
    h = torch.cat((xy.flatten(0,-2),xy.new_zeros(xy.numel()//2,1)),1)
    f,raw = mirror.surface(c,h)
    return (-f-40).reshape(xy.shape[:-1]), -raw[:,:2].reshape(xy.shape)


def axis(x,k):
    if not ((x>=-10.5)&(x<10.5)).all():
        raise ValueError("Outside fitted domain")
    j,b,d,_ = cubic(x,(k-3)/21,False)
    return j[:,None]+torch.arange(4),b,d


def basis(x,k):
    idx,b,_ = axis(x,k)
    return x.new_zeros(len(x),k).scatter_(1,idx,b)


def grid(n):
    return 21*((torch.arange(n,dtype=DT)+.5)/n-.5)


def fit(c,k,n=512,hybrid=False):
    if n<k:
        raise ValueError("Insufficient samples per axis")
    base = None
    if hybrid:
        base = c.clone()
        base[2 if len(c)==6 else 6:] = 0
    x = grid(n)
    points = torch.cartesian_prod(x,x)
    def sample(p):
        z = analytic(c,p)[0]
        return z if base is None else z-analytic(base,p)[0]
    z = torch.cat([sample(p) for p in points.split(32768)]).view(n,n)
    # Both axes use the same design matrix. Two QR solves avoid a Kronecker product.
    b = basis(x,k)
    left = torch.linalg.lstsq(b,z,driver='gels').solution
    table = torch.linalg.lstsq(b,left.T,driver='gels').solution.T.contiguous()
    return table,base


def evaluate(model,xy):
    table,base = model
    p = xy.reshape(-1,2)
    i,a,da = axis(p[:,0],len(table))
    j,b,db = axis(p[:,1],len(table))
    block = table[i[:,:,None],j[:,None,:]]
    def mul(v):
        return torch.bmm(v[:,None,:],block).squeeze(1)
    ab = mul(a)
    z = (ab*b).sum(1).reshape(xy.shape[:-1])
    slopes = torch.stack(((mul(da)*b).sum(1),(ab*db).sum(1)),1).reshape(xy.shape)
    if base is not None:
        zb,sb = analytic(base,xy)
        z,slopes = z+zb,slopes+sb
    return z,slopes


def normal(s):
    return torch.nn.functional.normalize(torch.cat((-s,torch.ones_like(s[...,:1])),-1),dim=-1)


def intersection(model,p,d,z0):
    t = (z0-p[...,2])/d[...,2]
    for _ in range(8):
        h = p+t[...,None]*d
        z,s = evaluate(model,h[...,:2])
        f = h[...,2]-z0-z
        denom = d[...,2]-(s*d[...,:2]).sum(-1)
        if not (denom>1e-6).all():
            raise ValueError("Grazing hit")
        if f.abs().max()<1e-12 and (t>0).all():
            return h,normal(s)
        t = t-f/denom
    raise ValueError("Intersection did not converge")


def detector(c,model=None):
    if len(c)==6:
        x = design()
        p,d = launch(disk(24,.029))
        if model is None:
            return triplet.trace(x,(p,d),True)
        h,n = intersection(model,p,d,0.)
        eta = 1/d.new_tensor(triplet.S.indices)[None,:,None,None]
        tangent = eta*(d-n*triplet.dot(n,d))
        out = tangent+n*(1-triplet.dot(tangent,tangent)).sqrt()
        return triplet.trace(x,(h-h.new_tensor([0.,0.,6.]),out),True,start=1)
    rays = mirror.launch(48,.031)
    if model is None:
        return mirror.trace(c,rays,True,False)
    h,n = intersection(model,*rays,40.)
    out = mirror.reflect(rays[1],n,False)
    if not (out[:,2]<0).all():
        raise ValueError("Invalid reflection")
    return h[:,:2]+(-10-h[:,2:])*out[:,:2]/out[:,2:]


def validation(n=65536,rim=False):
    i = torch.arange(n,dtype=DT)
    a = i*(2*math.pi/n if rim else math.pi*(3-math.sqrt(5)))+.037
    r = 10 if rim else 10*((i[:,None]+.5)/n).sqrt()
    return r*torch.stack((a.cos(),a.sin()),1)
