"""Read-only comparison to the sibling MapleRay checkout, using its scalar tracer."""

import sys
from pathlib import Path

import torch

from optics import bundle, trace

source = Path(__file__).resolve().parents[1] / "MapleRay" / "src"
if not (source / "mapleray").is_dir():
    raise FileNotFoundError(f"Expected MapleRay checkout at {source}")
sys.path.insert(0, str(source))
sys.dont_write_bytecode = True

from mapleray.core.models.material import Material
from mapleray.core.models.ray import Ray
from mapleray.core.models.surface import Surface
from mapleray.core.models.system import OpticalSystem
from mapleray.core.tracing.sequential import trace_ray


def system_for(setup, c1, gap):
    c1 = float(c1)
    c2 = setup.back_curvature(c1)
    return OpticalSystem([
        Surface(radius_mm=1/c1, thickness_mm=setup.thickness,
                material_after=Material.N_BK7, semi_diameter_mm=setup.clear_radius),
        Surface(radius_mm=1/c2, thickness_mm=float(gap), semi_diameter_mm=setup.clear_radius),
        Surface(),
    ], has_image_plane=True)


def mapleray_trace(setup, rays, c1, gap):
    system = system_for(setup, c1, gap)
    data = []
    for origins, directions in zip(*(x[:, 0].tolist() for x in rays), strict=True):
        for wave in setup.wavelengths:
            for p, d in zip(origins, directions, strict=True):
                out = trace_ray(system, Ray(tuple(p), tuple(d), wave))
                if not out.ray.is_valid:
                    raise ValueError(f"MapleRay failed at {out.failed_surface_index}: {out.ray.status}")
                data.append(out.ray.position_mm[:2])
    return rays[0].new_tensor(data).reshape(len(setup.fields), len(setup.wavelengths), -1, 2)


def check_mapleray(setup, control, result):
    for wave, n in zip(setup.wavelengths, setup.indices, strict=True):
        actual = Material.N_BK7.refractive_index(wave) / Material.AIR.refractive_index(wave)
        if abs(actual - n) > 1e-12:
            raise ValueError(f"Index mismatch at {wave} µm")
    rays = bundle(setup, 6, 16, rotation=.12)
    errors = []
    focals = []
    for design in (control, result):
        xy = trace(setup, rays, *design)
        ref = mapleray_trace(setup, rays, *design)
        torch.testing.assert_close(xy, ref, rtol=0, atol=1e-9)
        errors.append(float((xy-ref).abs().max()))
        height = 1e-3
        paraxial = Ray((height, 0., -20.), (0., 0., 1.), setup.wavelengths[1])
        out = trace_ray(system_for(setup, *design), paraxial).ray
        if not out.is_valid:
            raise ValueError(out.status)
        focal = -height * out.direction[2] / out.direction[0]
        if abs(focal - setup.efl) > 1e-6:
            raise ValueError("Paraxial focal length changed")
        focals.append(focal)
    return dict(rays_per_design=xy.numel() // 2, max_abs_xy_error_mm=max(errors),
                traced_efl_mm=focals)
