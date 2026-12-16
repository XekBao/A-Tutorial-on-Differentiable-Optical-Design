"""First-order transport of a fixed stop in entrance coordinates."""
import numpy as np
import torch
from aiming import AREA, DT, RECTS, aim, evaluate, mapping, prefix, targets


def edges(n):
    l, r, b, s = RECTS[0]
    _, k, _, t = RECTS[1]
    vertices = torch.tensor([(l,b),(r,b),(r,s),(k,s),(k,t),(l,t)], dtype=DT)
    delta = vertices.roll(-1, 0) - vertices
    length = delta.norm(dim=-1)
    normal = torch.stack((delta[:,1], -delta[:,0]), -1)/length[:,None]
    a, w = map(torch.from_numpy, np.polynomial.legendre.leggauss(n))
    points = vertices[:,None] + delta[:,None]*((1+a[:,None])/2)
    return (points.flatten(0,1).expand(3,3,-1,-1), normal.repeat_interleave(n,0),
            (length[:,None]*w/2).flatten())


def boundary(x, n, m=None, include_edge=True):
    """n per interior axis, m per edge. Rebuild frozen quadrature each forward."""
    inside, area = targets(n)
    rim, normal, ds = edges(m or n)
    target = torch.cat((inside, rim), 2)
    p, steps = aim(x.detach(), target, True)
    actual, _, jac = mapping(x.detach(), p, False)
    det = torch.linalg.det(jac)
    if not (det > 0).all():
        raise ValueError("Stop map must preserve orientation")
    hit, rays = prefix(x, p)
    u = area.numel()
    # At fixed entrance coordinates, outward motion of hits removes flux.
    h = hit[:,:,u:]
    motion = ((h-h.detach())*normal).sum(-1)
    line = -ds*motion if include_edge else 0*motion
    weights = torch.cat((area.expand_as(det[:,:,:u]), line), -1)/(AREA*det)
    return evaluate(x, rays, weights, hit, dict(interior=9*u, edge=9*len(ds),
                    aiming_steps=steps, min_det=float(det.min()),
                    max_radius_mm=float(p.norm(dim=-1).max()),
                    max_residual_mm=float((actual-target).abs().max())))
