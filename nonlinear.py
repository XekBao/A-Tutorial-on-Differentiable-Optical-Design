"""Exact spherical layers: implicit intersection VJP and per-ray 3x3 projection."""

import torch
from optics import dot, trace


class SphereHit(torch.autograd.Function):
    """Return H=q+t*d in vertex coordinates. No iteration tape is needed."""

    @staticmethod
    def forward(ctx, q, d, c):
        axis = q.new_tensor([0., 0., 1.])
        b = d[..., 2:] - c * dot(q, d)
        k = c * dot(q, q) - 2 * q[..., 2:]
        disc = b.square() - c * dot(d, d) * k
        if not (disc > 0).all():
            raise ValueError("Missed or tangent spherical surface")
        t = k / (b + disc.sqrt())
        h = q + t * d
        normal = axis - c * h
        if not ((t >= 0) & (normal[..., 2:] > 0) & (dot(normal, d) > 0)).all():
            raise ValueError("Backward ray or wrong hemisphere")
        ctx.save_for_backward(h, d, t, normal)
        ctx.shapes = q.shape, d.shape, c.shape
        return h

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, upstream):
        # F = c H.H - 2 H_z = 0, dF = |H|² dc - 2 N.dH.
        h, d, t, normal = ctx.saved_tensors
        alpha = dot(upstream, d) / dot(normal, d)
        dq = upstream - alpha * normal
        grads = dq, t * dq, .5 * alpha * dot(h, h)
        return tuple(g.sum_to_size(shape) for g, shape in zip(grads, ctx.shapes))


def components(normal, direction, eta):
    eye = torch.eye(3, dtype=normal.dtype, device=normal.device)
    project = eye - normal.unsqueeze(-1) * normal.unsqueeze(-2)
    tangent = eta * (project @ direction.unsqueeze(-1)).squeeze(-1)
    k = 1 - dot(tangent, tangent)
    if not (k > 0).all():
        raise ValueError("Critical angle or total internal reflection")
    return project, tangent, k.sqrt() * normal


def matrix_interface(p, d, z, curvature, ratio, radius, *, compact=False):
    axis = p.new_tensor([0., 0., 1.])
    h = SphereHit.apply(p - z * axis, d, torch.as_tensor(curvature, device=p.device, dtype=p.dtype))
    if not (h[..., :2].square().sum(-1) <= radius**2).all():
        raise ValueError("Ray clipped at the lens aperture")
    normal = axis - curvature * h
    if compact:
        # Apply (I - NNᵀ)D without storing a matrix for every ray.
        tangent = ratio * (d - normal * dot(normal, d))
        k = 1 - dot(tangent, tangent)
        if not (k > 0).all():
            raise ValueError("Critical angle or total internal reflection")
        axial = k.sqrt() * normal
    else:
        _, tangent, axial = components(normal, d, ratio)
    return h + z * axis, torch.nn.functional.normalize(tangent + axial, dim=-1)


def matrix_trace(setup, rays, c1, gap, *, nodes=None):
    return trace(setup, rays, c1, gap, nodes=nodes, surface=matrix_interface)


def compact_trace(setup, rays, c1, gap):
    from functools import partial
    return trace(setup, rays, c1, gap, surface=partial(matrix_interface, compact=True))
