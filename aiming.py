"""Experiment 04. Compare sampling in the entrance disk and at a notched stop."""
import json
from pathlib import Path
from math import pi

import numpy as np
import torch

from triplet import S, prescription, segment, trace

ROOT = Path(__file__).resolve().parent
# The opening is a union of two rectangles with disjoint interiors (mm).
RECTS = ((-3.8, 3.8, -1.9, 2.2), (-3.8, 1., 2.2, 4.4))
EPS = .10
AREA = pi * S.pupil_radius**2
DT = torch.float64


def design():
    data = json.loads((ROOT/"reports/data/triplet.json").read_text(encoding="utf8"))
    return torch.tensor(data["implicit"]["parameters"], dtype=DT)


def launch(p):
    """p: entrance xy at z=0, shaped [field, colour, sample, 2]."""
    phi = torch.deg2rad(p.new_tensor(S.fields))[:, None, None]
    d = torch.stack((torch.zeros_like(phi), phi.sin(), phi.cos()), -1)
    t = 20/d[..., 2:]
    start = torch.cat((p, torch.zeros_like(p[..., :1])), -1) - d*t
    return start, d.expand_as(start)


def prefix(x, p, implicit=True):
    # The stop moves with the midpoint of the second air gap.
    q, d = segment(x, launch(p), implicit, end=4)
    dz = -prescription(x)[1][1]/2 - q[..., 2:]
    if not ((dz > 0) & (d[..., 2:] > 0)).all():
        raise ValueError("Stop behind fourth surface hit")
    hit = q[..., :2] + dz * d[..., :2]/d[..., 2:]
    return hit, (q, d)


def margin(hit):
    """Positive in the L. min/max of signed half-plane clearances, in mm."""
    u, v = hit.unbind(-1)
    left, right, bottom, shelf = RECTS[0]
    _, notch, _, top = RECTS[1]
    return torch.minimum(torch.minimum(u-left, right-u),
                         torch.minimum(torch.minimum(v-bottom, top-v),
                                       torch.maximum(notch-u, shelf-v)))


def targets(n):
    """Product Gauss-Legendre nodes and area weights on each rectangle."""
    pts, weights = [], []
    a, w = map(torch.from_numpy, np.polynomial.legendre.leggauss(n))
    for lo, hi, bottom, top in RECTS:
        u = lo + (a+1)*(hi-lo)/2
        v = bottom + (a+1)*(top-bottom)/2
        pts.append(torch.cartesian_prod(u, v))
        weights.append(torch.outer(w,w).flatten()*(hi-lo)*(top-bottom)/4)
    return torch.cat(pts).expand(3,3,-1,-1), torch.cat(weights)


def disk(n, rotation=.017):
    """Equal-area midpoint cells, n rings and 4n spokes."""
    r = S.pupil_radius*((torch.arange(n, dtype=DT)+.5)/n).sqrt()
    a = torch.arange(4*n, dtype=DT)*pi/(2*n) + rotation
    p = r[:, None, None]*torch.stack((a.cos(), a.sin()), -1)
    return p.reshape(-1, 2).expand(3,3,-1,-1)


def mapping(x, p, keep):
    """Independent rays give block-diagonal derivatives. Extract both rows per hit."""
    with torch.enable_grad():
        if not p.requires_grad:
            p = p.detach().requires_grad_()
        # Second derivatives of this map enter the area weights, so use ordinary
        # differentiable surface roots here, never a first-order-only attachment.
        hit, rays = prefix(x, p, implicit=False)
        rows = [torch.autograd.grad(h.sum(), p, create_graph=keep, retain_graph=True)[0]
                for h in hit.unbind(-1)]
        jac = torch.stack(rows, -2)
    if not keep:
        return hit.detach(), tuple(r.detach() for r in rays), jac.detach()
    return hit, rays, jac


def solve(j, rhs):
    return torch.linalg.solve(j, rhs.unsqueeze(-1)).squeeze(-1)


def aim(x, target, implicit):
    """Solve F(p,x)=target. Unroll Newton or attach the implicit derivative once."""
    keep = torch.is_grad_enabled() and x.requires_grad
    p = target.clone()
    for step in range(8):
        hit, _, j = mapping(x, p, keep and not implicit)
        residual = hit-target
        if residual.detach().abs().max() < 1e-11:
            break
        p = p - solve(j, residual)
    else:
        raise ValueError("Aiming failed")
    if implicit and keep:
        partial = prefix(x, p)[0]
        p = p - solve(j.detach(), partial - partial.detach())
    if not (p.detach().norm(dim=-1) < S.pupil_radius).all():
        raise ValueError(f"Stop not contained in mapped entrance pupil: {p.detach().norm(dim=-1).max()}")
    return p, step


def aimed(x, n, implicit):
    target, area = targets(n)
    p, steps = aim(x, target, implicit)
    hit, rays, j = mapping(x, p, torch.is_grad_enabled() and x.requires_grad)
    det = torch.linalg.det(j)
    if not (det > 0).all() or not (margin(hit) >= 0).all():
        raise ValueError("Invalid change of variables")
    return evaluate(x, rays, area / (AREA*det), hit, dict(
        aiming_steps=steps, max_aim_error_mm=float((hit-target).detach().abs().max()),
        max_radius_mm=float(p.detach().norm(dim=-1).max()), min_det=float(det.detach().min())))


def evaluate(x, rays, weights, hit, info):
    xy = trace(x, rays, True, start=4)
    mass = weights.sum((1,2))
    if not (mass > 0).all():
        raise ValueError("Fully blocked field")
    center = (weights[..., None]*xy).sum((1,2))/mass[:, None]
    radius2 = (xy-center[:, None, None]).square().sum(-1)
    mse = ((weights*radius2).sum((1,2))/mass).mean()
    tau = weights.sum(-1).mean()
    info.update(samples=weights.numel(), passed=int((margin(hit) >= 0).sum()),
                field_transmission=(mass.detach()/3).tolist())
    return torch.stack((tau, 100*mse)), info


def hard(x, n, rotation=.017):
    p = disk(n, rotation)
    hit, rays = prefix(x, p)
    return evaluate(x, rays, (margin(hit) >= 0).to(DT)/p.shape[2], hit, {})


def adaptive_nodes(x, n, levels=2, eps=EPS):
    """Refine equal-area (r²/R², azimuth) cells near any field/colour's stop edge."""
    cells = torch.cartesian_prod(torch.arange(n, dtype=DT), torch.arange(4*n, dtype=DT))
    pts, weights, counts = [], [], []
    children = torch.cartesian_prod(torch.arange(2, dtype=DT), torch.arange(2, dtype=DT))
    for level in range(levels+1):
        u, v = (cells+.5).unbind(-1)
        r = S.pupil_radius * (u/n).sqrt()
        phi = pi*v/(2*n) + .017
        xy = torch.stack((r*phi.cos(), r*phi.sin()), -1)
        refine = torch.zeros_like(r, dtype=torch.bool)
        if level < levels:
            hit, _ = prefix(x, xy.expand(3,3,-1,-1))
            counts.append(9*len(cells))
            dr = r-S.pupil_radius*((u-.5)/n).sqrt()
            band = dr + r*pi/(4*n) + 4*eps
            refine = (margin(hit).abs() <= band).any((0,1))
            cells = (2*cells[refine, None]+children).reshape(-1,2)
        pts.append(xy[~refine])
        weights.append(torch.full((len(pts[-1]),), 1/(4*n*n), dtype=DT))
        n *= 2
    return torch.cat(pts).expand(3,3,-1,-1), torch.cat(weights), sum(counts)


def soft(x, n, levels=2, eps=EPS):
    with torch.no_grad():
        p, area, probes = adaptive_nodes(x, n, levels, eps)
    hit, rays = prefix(x, p)
    weights = torch.sigmoid(margin(hit)/eps) * area
    return evaluate(x, rays, weights, hit, dict(probes=probes, eps_mm=eps))

