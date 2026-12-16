"""ABCD network in reduced-angle coordinates, one matrix per wavelength."""

import torch

from optics import field_mse


def layers(setup, c1, gap):
    n = c1.new_tensor(setup.indices)
    one, zero = torch.ones_like(n), torch.zeros_like(n)

    def matrix(b, c):
        return torch.stack([one, b, c, one], dim=-1).reshape(-1, 2, 2)

    return (
        matrix(zero, -(n - 1) * c1),
        matrix(setup.thickness / n, zero),
        matrix(zero, (n - 1) * setup.back_curvature(c1)),
        matrix(gap * one, zero),
    )


def propagate(setup, rays, c1, gap, *, record=None):
    origin, d = rays
    xy = origin[..., :2] - origin[..., 2:] * d[..., :2] / d[..., 2:]
    angle = torch.atan2(d[..., :2], d[..., 2:])
    # Tensor axes: field, wavelength, pupil sample, state (h,u), transverse (x,y).
    state = torch.stack([xy, angle], dim=-2)
    matrices = layers(setup, c1, gap)
    states = [state]
    for m in matrices:
        state = m[:, None, :, :] @ state
        states.append(state)
    if record is not None:
        record.update(matrices=matrices, states=states)
    return state[..., 0, :]


def matrix_frame(s, rays, design, pick):
    c, g = (p.clone().requires_grad_() for p in design)
    record = {}
    xy = propagate(s, rays, c, g, record=record)
    loss = field_mse(xy).mean()
    states = record["states"][1:]
    dc, dg, *adjoints = torch.autograd.grad(loss, [c, g, *states])
    return dict(rms=loss.sqrt().item()*1000, dc=dc.item(), dg=dg.item(),
                matrices=[m.detach().tolist() for m in record["matrices"]],
                states=[x[:, :, pick, :, 1].detach().tolist() for x in states],
                adjoints=[x[:, :, pick, :, 1].tolist() for x in adjoints])
