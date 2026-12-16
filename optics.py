"""Differentiable, centered spherical singlet. Lengths in mm, vacuum wavelengths in µm."""

from dataclasses import dataclass
from math import pi

import torch
from torch import Tensor


@dataclass(frozen=True)
class Setup:
    wavelengths: tuple = (0.4861, 0.5876, 0.6563)
    # N-BK7 relative to standard air, sampled with MapleRay's Material API.
    indices: tuple = (1.5223786557708987, 1.5167984379050088, 1.5143214899520483)
    fields: tuple = (0., 3., 6.)
    thickness: float = 5.
    clear_radius: float = 10.
    pupil_radius: float = 8.
    initial_radius: float = 45.

    @property
    def efl(self):
        n = self.indices[1]
        c = 1 / self.initial_radius
        return 1 / ((n - 1) * (2 * c - (n - 1) * self.thickness * c**2 / n))

    def back_curvature(self, c1):
        """Solve the d-line thick lens equation for c2 at constant EFL."""
        n = self.indices[1]
        return (c1 - 1 / (self.efl * (n - 1))) / (1 - self.thickness * (n - 1) * c1 / n)


def bundle(setup, rings, spokes, rotation=0.):
    """Equal-area annuli. Axes: field, wavelength (broadcast), pupil ray, xyz."""
    r = setup.pupil_radius * ((torch.arange(rings, dtype=torch.float64) + .5) / rings).sqrt()
    a = torch.arange(spokes, dtype=torch.float64) * (2 * pi / spokes) + rotation
    x = (r[:, None] * a.cos()).flatten()
    y = (r[:, None] * a.sin()).flatten()
    angle = x.new_tensor(setup.fields)[:, None, None] * (pi / 180)
    # All incoming rays pass through the specified pupil coordinates at z = 0.
    start = torch.stack(torch.broadcast_tensors(x, y - 20 * angle.tan(), x.new_tensor(-20.)), -1)
    direction = torch.stack((torch.zeros_like(angle), angle.sin(), angle.cos()), -1)
    return start, direction.expand_as(start)


def dot(a, b):
    return (a * b).sum(-1, keepdim=True)


def interface(p, d, z, curvature, ratio, radius):
    """Intersect the vertex branch of c |p-z_axis|² = 2 (p_z-z) and refract."""
    axis = p.new_tensor([0., 0., 1.])
    q = p - z * axis
    b = d[..., 2:] - curvature * dot(q, d)
    k = curvature * dot(q, q) - 2 * q[..., 2:]
    disc = b.square() - curvature * k
    if not (disc > 0).all():
        raise ValueError("Missed or tangent spherical surface")
    # Rationalized near root, including the limit at zero curvature.
    travel = k / (b + disc.sqrt())
    hit = p + travel * d
    normal = axis - curvature * (hit - z * axis)
    if not ((travel >= 0) & (normal[..., 2:] > 0)).all():
        raise ValueError("Backward ray or wrong hemisphere")
    if not (hit[..., :2].square().sum(-1) <= radius**2).all():
        raise ValueError("Ray clipped at the lens aperture")
    cos_i = dot(normal, d)
    cos_t_sq = 1 - ratio.square() * (1 - cos_i.square())
    if not ((cos_i > 0) & (cos_t_sq > 0)).all():
        raise ValueError("Invalid incidence or total internal reflection")
    transmitted = ratio * d + (cos_t_sq.sqrt() - ratio * cos_i) * normal
    return hit, torch.nn.functional.normalize(transmitted, dim=-1)


def trace(setup, rays, c1, gap, *, nodes=None, surface=interface):
    """Return detector xy for each field, wavelength and ray, with no ray dropping."""
    c2 = setup.back_curvature(c1)
    def sag(c):
        return c * setup.clear_radius**2 / (1 + (1 - (setup.clear_radius * c)**2).sqrt())

    if not (setup.thickness + sag(c2) - sag(c1) > 0).all():
        raise ValueError("Invalid lens edge")
    n = c1.new_tensor(setup.indices)[None, :, None, None]
    p1, d1 = surface(*rays, 0., c1, 1 / n, setup.clear_radius)
    p, d = surface(p1, d1, setup.thickness, c2, n, setup.clear_radius)
    if nodes is not None:
        nodes.update(c2=c2, p1=p1, d1=d1, p2=p, d2=d)
    distance = (setup.thickness + gap - p[..., 2:]) / d[..., 2:]
    if not ((distance > 0) & (d[..., 2:] > 0)).all():
        raise ValueError("Detector not reachable")
    return (p + distance * d)[..., :2]


def spot_offsets(xy):
    # A common centroid across colors preserves lateral chromatic aberration.
    return xy - xy.mean(dim=(1, 2), keepdim=True)


def field_mse(xy):
    return spot_offsets(xy).square().sum(-1).mean(dim=(1, 2))
