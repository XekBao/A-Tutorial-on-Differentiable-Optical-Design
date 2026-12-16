"""Generate a self-contained replay using actual PyTorch forward and backward values."""

import json
from pathlib import Path

import torch

from experiment import optimize, best_gap, metrics
from paraxial import matrix_frame, propagate
from nonlinear import matrix_trace
from optics import Setup, bundle, field_mse, spot_offsets, trace

ROOT = Path(__file__).resolve().parent
RINGS, SPOKES = 12, 24


def frame(s, rays, design):
    # Expand the two shared parameters so each entry carries one ray's contribution.
    c, g = (v.clone().requires_grad_() for v in design)
    shape = (len(s.fields), len(s.indices), RINGS * SPOKES, 1)
    nodes = dict(c1=c.expand(shape), gap=g.expand(shape))
    xy = matrix_trace(s, rays, nodes["c1"], nodes["gap"], nodes=nodes)
    nodes["xy"] = xy
    mse = field_mse(xy)
    loss = mse.mean()
    ratio, = torch.autograd.grad(s.back_curvature(c), c)
    grads = torch.autograd.grad(loss, [*nodes.values(), c, g])
    dc, dg = grads[-2:]
    local = dict(zip(nodes, grads[:-2], strict=True))
    torch.testing.assert_close(local["c1"].sum(), dc)
    torch.testing.assert_close(local["gap"].sum(), dg)
    # Meridian samples, ordered from lower to upper rim. All rays contribute to loss.
    pick = [i*SPOKES + 3*SPOKES//4 for i in reversed(range(RINGS))]
    pick += [i*SPOKES + SPOKES//4 for i in range(RINGS)]

    def select(mapping):
        return {k: v[:, :, pick].detach().tolist() for k, v in mapping.items()}

    return dict(c1=c.item(), c2=s.back_curvature(c).item(), gap=g.item(), ratio=ratio.item(),
                dc=dc.item(), dg=dg.item(), dc2=local["c2"].sum().item(),
                rms=(loss.sqrt()*1000).item(), fields=(mse.sqrt()*1000).tolist(),
                values=select(nodes), grads=select(local),
                pupil=rays[0][0, 0, pick, 1].tolist(),
                centroid=xy.mean((1, 2)).detach().tolist(),
                spots=(spot_offsets(xy).detach()*1000).round(decimals=3).tolist(),
                abcd=matrix_frame(s, rays, design, pick), pick=pick)


def build():
    torch.set_num_threads(1)
    s = Setup()
    rays = bundle(s, RINGS, SPOKES)
    snapshots = []
    _, result, _ = optimize(s, rays, snapshots, model=matrix_trace)
    if not all(torch.equal(a, b) for a, b in zip(snapshots[-1], result)):
        snapshots.append(result)
    frames = [frame(s, rays, design) for design in snapshots]
    _, matrix_result, _ = optimize(s, rays, model=propagate)
    matrix = frame(s, rays, matrix_result)
    c = matrix_result[0]
    refocus = metrics(s, rays, (c, best_gap(s, rays, c)))["rms_um"]
    data = dict(frames=frames, matrix=matrix, refocus=refocus, efl=s.efl, indices=s.indices, angles=s.fields,
                waves=s.wavelengths, thickness=s.thickness, radius=s.clear_radius,
                count=len(s.fields)*len(s.indices)*RINGS*SPOKES)
    html = (ROOT / "viewer.html").read_text(encoding="utf-8")
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False)
    (ROOT / "MapleRay-Lab.html").write_text(html.replace("/*DATA*/", payload), encoding="utf-8")
    print(f"Exported {len(frames)} evaluations to MapleRay-Lab.html")


if __name__ == "__main__":
    build()


