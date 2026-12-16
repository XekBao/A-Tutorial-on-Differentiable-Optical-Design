"""Compare the six even aspheres against MapleRay's independent scalar solver."""

import torch
from reference import OpticalSystem, Surface, Material, Ray, trace_ray
from mapleray.core.geometry.asphere import AsphereGeometry, Asphere
from triplet import S, prescription, trace


def verify(x, rays):
    faces, (g1, g2, gap) = prescription(x)
    surfaces = []
    media = (Material.N_BK7, Material.AIR, Material.N_F2, Material.AIR, Material.N_BK7, Material.AIR)
    for face, distance, medium in zip(faces.tolist(), [6., g1, 3., g2, 6., gap], media, strict=True):
        c, k, *poly = face
        terms = (0., *(a/10**order for a, order in zip(poly, (4, 6, 8, 10), strict=True)))
        geometry = AsphereGeometry(1/c, Asphere(k, "even", terms))
        surfaces.append(Surface(radius_mm=1/c, thickness_mm=float(distance),
                                semi_diameter_mm=S.clear_radius, geometry_provider=geometry,
                                material_after=medium))
    system = OpticalSystem([*surfaces, Surface()], has_image_plane=True)
    xy = trace(x, rays, True)
    points = []
    for origins, directions in zip(*(r[:, 0].tolist() for r in rays), strict=True):
        for wave in S.wavelengths:
            for p, d in zip(origins, directions, strict=True):
                result = trace_ray(system, Ray(tuple(p), tuple(d), wave))
                if not result.ray.is_valid:
                    raise ValueError((result.failed_surface_index, result.ray.status))
                points.append(result.ray.position_mm[:2])
    ref = xy.new_tensor(points).reshape_as(xy)
    torch.testing.assert_close(xy, ref, rtol=0, atol=1e-8)
    return dict(rays=len(points), max_xy_error_mm=float((xy-ref).abs().max()))
