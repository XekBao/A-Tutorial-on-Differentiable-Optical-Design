"""Six rotational aspheres. Same Newton forward, two first-order gradient paths."""

import torch
from optics import Setup, dot, field_mse

S = Setup(fields=(0., 4., 8.), pupil_radius=9., clear_radius=14.)
F2 = (1.6320831846865804, 1.6200498447719072, 1.6150562148143053)
RADII = (40., -60., -45., 40., 45., -50.)
NVAR = 39
TOL = 1e-12


def initial():
    return torch.zeros(NVAR, dtype=torch.float64)


def prescription(x):
    # Optimize dimensionless changes. The last four columns are sag in mm at r=10 mm.
    u = x.tanh()
    coeff = u[:36].view(6, 6)
    base = x.new_tensor([[1/r, -.3, .014, -.006, .002, -.0005] for r in RADII])
    base[:, 2:] *= base[:, :1].sign()
    faces = base + coeff * x.new_tensor([.0015, .75, .04, .02, .01, .005])
    gaps = u[36:] * x.new_tensor([1., 1., 6.]) + x.new_tensor([3., 4., BFL])
    return faces, gaps


def paraxial(curvatures, gaps):
    h, u, before = 1., 0., 1.
    for c, after, distance in zip(curvatures, (S.indices[1], 1., F2[1], 1., S.indices[1], 1.),
                                  (6., gaps[0], 3., gaps[1], 6., 0.), strict=True):
        u = u - (after-before)*c*h
        h = h + distance*u/after
        before = after
    return -1/u, -h/u


EFL, BFL = paraxial([1/r for r in RADII], [3., 4.])


def sag(r2, face):
    c, k, a, b, e, f = face.unbind()
    root = (1 - (1+k)*c.square()*r2).sqrt()
    v = r2 / 100.
    z = c*r2/(1+root) + v.square()*(a+v*(b+v*(e+v*f)))
    # Twice the derivative w.r.t. squared transverse radius.
    slope = c/root + .02*v*(2*a+v*(3*b+v*(4*e+5*v*f)))
    return z, slope


def residual(h, face):
    xy = h[..., :2]
    z, slope = sag(dot(xy, xy), face)
    return h[..., 2:] - z, torch.cat((-xy*slope, torch.ones_like(z)), -1)


def newton(q, d, face, stats=None):
    t = -q[..., 2:] / d[..., 2:]
    for i in range(12):
        error, normal = residual(q + t*d, face)
        slope = dot(normal, d)
        if not (slope > 1e-8).all():
            raise ValueError("Invalid sag domain or grazing intersection")
        t = t - error/slope
        if error.detach().abs().max() <= TOL:
            if stats is not None:
                stats.append(i+1)
            return t
    raise ValueError("Newton failed to converge")


def intersect(q, d, face, implicit, stats=None):
    if implicit:
        with torch.no_grad():
            t = newton(q, d, face, stats)
        # Hold the converged t fixed in the partial derivative of F.
        # Forward correction is exactly zero. Its derivative is -F_x/F_t.
        err, n = residual(q + t*d, face)
        t = t - (err - err.detach()) / dot(n, d).detach()
    else:
        t = newton(q, d, face, stats)
    h = q + t*d
    err, n = residual(h, face)
    if not ((t >= 0) & (err.abs() <= TOL) &
            (dot(h[..., :2], h[..., :2]) <= S.clear_radius**2)).all():
        raise ValueError("Clipped, backward or inaccurate intersection")
    return h, torch.nn.functional.normalize(n, dim=-1)


def segment(x, rays, implicit, stats=None, start=0, end=6):
    faces, gaps = prescription(x)
    bk, flint = (x.new_tensor(ns)[None, :, None, None] for ns in (S.indices, F2))
    q, d = rays
    axis = x.new_tensor([0., 0., 1.])
    # q is relative to the vertex at start, and returned relative to the next vertex.
    path = list(zip(faces, (1/bk, bk, 1/flint, flint, 1/bk, bk),
                                   (6., gaps[0], 3., gaps[1], 6., gaps[2]), strict=True))
    for face, eta, distance in path[start:end]:
        h, n = intersect(q, d, face, implicit, stats)
        tangent = eta * (d - n*dot(n, d))
        k = 1 - dot(tangent, tangent)
        if not (k > 0).all():
            raise ValueError("Total internal reflection")
        d = torch.nn.functional.normalize(tangent + n*k.sqrt(), dim=-1)
        q = h - distance*axis
    return q, d


def trace(x, rays, implicit, stats=None, start=0):
    q, d = segment(x, rays, implicit, stats, start=start)
    if not ((q[..., 2:] < 0) & (d[..., 2:] > 0)).all():
        raise ValueError("Unreachable detector")
    return q[..., :2] - q[..., 2:] * d[..., :2]/d[..., 2:]


def loss(x, rays, implicit, stats=None):
    faces, gaps = prescription(x)
    focal, _ = paraxial(faces[:, 0], gaps)
    return 100*field_mse(trace(x, rays, implicit, stats)).mean() + (focal-EFL).square()


def optimize(rays, implicit, iterations=30):
    x = initial().requires_grad_()
    solver = torch.optim.LBFGS([x], max_iter=iterations, max_eval=2*iterations,
                               line_search_fn="strong_wolfe", tolerance_change=1e-13)
    history = []

    def closure():
        solver.zero_grad()
        value = loss(x, rays, implicit)
        value.backward()
        if not torch.isfinite(x.grad).all():
            raise ValueError("Non-finite gradient")
        history.append(value.item())
        return value

    solver.step(closure)
    return x.detach(), history
