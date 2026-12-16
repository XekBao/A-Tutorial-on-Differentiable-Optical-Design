"""Reproducible CPU benchmark for unrolled and implicit Newton derivatives."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from weakref import WeakValueDictionary

import torch
from optics import bundle, field_mse
from triplet import S, EFL, NVAR, initial, loss, optimize, trace, prescription, paraxial, sag

MODES = {"unrolled": False, "implicit": True}


def saved_bytes(x, rays, implicit):
    # Count distinct storages still held by autograd immediately before backward.
    live = WeakValueDictionary()

    def pack(t):
        view = t.detach()
        live[id(view)] = view
        return view

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        objective = loss(x, rays, implicit)
        storages = [v.untyped_storage() for v in live.values()]
        size = sum({s.data_ptr(): s.nbytes() for s in storages}.values())
        torch.autograd.grad(objective, x)
    return size


def benchmark(rays, repeats):
    x = initial().requires_grad_()
    stats = []
    baseline = loss(x, rays, False, stats)
    ref, = torch.autograd.grad(baseline, x)
    report = dict(rays=rays[0].shape[0]*rays[0].shape[2]*len(S.indices),
                  newton_updates=stats, repeats=repeats)
    samples = {k: [] for k in MODES}
    for i in range(repeats+3):
        order = list(MODES)[::1 if i%2 == 0 else -1]
        for key in order:
            start = perf_counter()
            value = loss(x, rays, MODES[key])
            split = perf_counter()
            grad, = torch.autograd.grad(value, x)
            end = perf_counter()
            torch.testing.assert_close(grad, ref, atol=1e-10, rtol=1e-9)
            if i >= 3:
                samples[key].append([(split-start)*1000, (end-split)*1000, (end-start)*1000])
    for key, implicit in MODES.items():
        times = [median(column) for column in zip(*samples[key])]
        report[key] = dict(forward_ms=times[0], backward_ms=times[1], total_ms=times[2],
                           saved_bytes=saved_bytes(x, rays, implicit))
    return report


def gradient_check(x, rays):
    x = x.clone().requires_grad_()
    stats = []
    ref, = torch.autograd.grad(loss(x, rays, False, stats), x)
    other, = torch.autograd.grad(loss(x, rays, True), x)
    torch.testing.assert_close(other, ref, rtol=1e-8, atol=1e-10)
    with torch.no_grad():
        steps = torch.eye(NVAR, dtype=x.dtype)*1e-5
        fd = torch.stack([(loss(x+h, rays, False)-loss(x-h, rays, False))/2e-5 for h in steps])
        torch.testing.assert_close(other, fd, rtol=2e-5, atol=1e-7)
    return dict(newton_updates=stats, max_abs_error=(other-ref).abs().max().item(),
                relative_l2=float((ref-other).norm()/ref.norm()),
                fd_max_abs_error=float((fd-other).abs().max()), gradients=other.tolist())


def metrics(x, rays):
    faces, gaps = prescription(x)
    focal, _ = paraxial(faces[:, 0], gaps)
    stats = []
    xy = trace(x, rays, False, stats)
    torch.testing.assert_close(xy, trace(x, rays, True), atol=1e-12, rtol=0)
    mse = field_mse(xy)
    r2 = torch.linspace(0., S.clear_radius, 1001, dtype=x.dtype).square()
    z = torch.stack([sag(r2, face)[0] for face in faces])
    minimum = (z[1:]-z[:-1]+x.new_tensor([6., gaps[0], 3., gaps[1], 6.])[:, None]).amin(1)
    if not (minimum > 0).all():
        raise ValueError("Surfaces intersect")
    return dict(rms_um=float(mse.mean().sqrt()*1000), field_rms_um=(mse.sqrt()*1000).tolist(),
                efl_mm=float(focal), gaps_mm=gaps.tolist(), newton_updates=stats,
                min_separation_mm=minimum.tolist(), normalized_faces=faces.tolist(),
                parameters=x.tolist())


def run(check):
    torch.set_num_threads(1)
    train = bundle(S, 12, 24)
    dense = bundle(S, 48, 72, .037)
    probe = bundle(S, 5, 12, .11)
    report = dict(torch=str(torch.__version__), efl_target_mm=EFL, variables=NVAR,
                  initial=metrics(initial(), dense))
    optimize(train, False, 2)
    optimize(train, True, 2)
    samples = {key: [] for key in MODES}
    designs = {}
    for i in range(3):
        for key in list(MODES)[::1 if i%2 == 0 else -1]:
            start = perf_counter()
            x, hist = optimize(train, MODES[key])
            samples[key].append(perf_counter()-start)
            designs[key] = x
            report[key] = dict(evaluations=len(hist), losses=hist, **metrics(x, dense))
    for key in MODES:
        report[key].update(seconds=samples[key], median_seconds=median(samples[key]))
    report["max_parameter_delta"] = float((designs["unrolled"]-designs["implicit"]).abs().max())
    report["gradient_checks"] = [gradient_check(x, probe) for x in (initial(), designs["implicit"])]
    report["timings"] = [benchmark(train, 15), benchmark(dense, 9)]
    if check:
        from triplet_reference import verify
        report["mapleray"] = [verify(x, probe) for x in (initial(), designs["implicit"])]
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mapleray", action="store_true")
    data = run(parser.parse_args().mapleray)
    Path("triplet_results.json").write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    for key in ("initial", *MODES):
        print(key, {k:v for k,v in data[key].items() if k not in ("losses","parameters","normalized_faces")})
    print(data["timings"])
    print(data.get("mapleray"))
