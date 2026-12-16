"""CPU measurements for Experiment 04. Run from the experiment directory."""
import json
from math import sqrt
from statistics import median
from time import perf_counter
from weakref import WeakValueDictionary

import torch

from aiming import DT, EPS, RECTS, ROOT, aimed, design, hard, soft
from triplet import NVAR, prescription


def gradients(fn, x):
    value, info = fn(x)
    tau, spot = value.unbind()
    dt, = torch.autograd.grad(tau, x, retain_graph=True)
    ds, = torch.autograd.grad(spot, x)
    return value.detach(), torch.stack((dt, ds)), info


def central(fn, x, h):
    with torch.no_grad():
        diffs = [(fn(x+dx)[0]-fn(x-dx)[0])/(2*h) for dx in torch.eye(NVAR, dtype=DT)*h]
    return torch.stack(diffs, 1)


def relative(g, reference):
    return ((g-reference).norm(dim=1)/reference.norm(dim=1)).tolist()


def summarize(fn, x, v0, g0):
    v, g, info = gradients(fn, x)
    errors = relative(g, g0)
    info.update(pass_fraction=info["passed"]/info["samples"], transmission=v[0].item(),
                error_pp=float(100*(v[0]-v0[0])), rms_um=100*sqrt(v[1]),
                rms_error_um=100*(sqrt(v[1])-sqrt(v0[1])),
                relative_l2_tau=errors[0], relative_l2_mse=errors[1],
                gradients=g.tolist())
    return info


def one_pass(fn, x):
    t0 = perf_counter()
    v, _ = fn(x)
    objective = v[1] + (1-v[0])
    t1 = perf_counter()
    torch.autograd.grad(objective, x)
    t2 = perf_counter()
    return [(t1-t0)*1e3, (t2-t1)*1e3, (t2-t0)*1e3]


def storage(fn, x):
    live = WeakValueDictionary()
    def pack(t):
        view = t.detach()
        live[id(view)] = view
        return view
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        v, _ = fn(x)
        objective = v[1]+(1-v[0])
        blobs = [v.untyped_storage() for v in live.values()]
        size = sum({b.data_ptr(): b.nbytes() for b in blobs}.values())
        torch.autograd.grad(objective, x)
    return size


def benchmark(x, sizes, v0, g0, repeats):
    ring, order, base = sizes
    methods = dict(hard=lambda t: hard(t, ring), unrolled=lambda t: aimed(t, order, False),
                   implicit=lambda t: aimed(t, order, True), adaptive=lambda t: soft(t, base))
    data = {k: summarize(fn, x, v0, g0) for k, fn in methods.items()}
    for key, fn in methods.items():
        data[key]["saved_bytes"] = storage(fn, x)
    samples = {k: [] for k in methods}
    for i in range(repeats+2):
        keys = list(methods)
        offset = i % len(keys)
        for k in keys[offset:]+keys[:offset]:
            times = one_pass(methods[k], x)
            if i >= 2:
                samples[k].append(times)
    for k, rows in samples.items():
        a,b,c = map(median, zip(*rows))
        data[k].update(forward_ms=a, backward_ms=b, median_ms=c, times_ms=rows)
    return dict(resolution=sizes, methods=data)


def low_orders(x, v0, g0, implicit=True):
    rows = []
    for order in (2,3,4,5,6):
        def fn(t):
            return aimed(t, order, implicit)
        row = summarize(fn, x, v0, g0)
        row.update(order=order, saved_bytes=storage(fn, x))
        for _ in range(2):
            one_pass(fn, x)
        times = [one_pass(fn,x) for _ in range(7)]
        row.update(times_ms=times, median_ms=median(t[2] for t in times))
        rows.append(row)
    return rows


def run():
    torch.set_num_threads(1)
    x = design().requires_grad_()
    ref = lambda t: aimed(t, 10, True)
    v0, _ = ref(x.detach())
    g0 = central(ref, x, 1e-4)
    g2 = central(ref, x, 5e-5)
    torch.testing.assert_close(g0, g2, atol=1e-8, rtol=1e-5)
    dense, info = hard(x.detach(), 120)
    print("Reference", v0, relative(g2,g0), "dense", dense, flush=True)
    data = dict(torch=str(torch.__version__), threads=1, parameters=x.tolist(), rectangles=RECTS,
                stop_z_mm=float(9+prescription(x.detach())[1][0]+prescription(x.detach())[1][1]/2),
                eps_mm=EPS, reference=dict(order=10, transmission=float(v0[0]),
                rms_um=100*sqrt(v0[1]), fd_h=1e-4, fd_gradients=g0.tolist(),
                fd_step_relative_l2=relative(g2,g0), direct_check=dict(**info,
                transmission=float(dense[0]), rms_um=100*sqrt(dense[1]))), cases=[])
    for sizes, repeats in [((12,17,4),7), ((21,30,8),5)]:
        case = benchmark(x, sizes, v0, g0, repeats)
        data["cases"].append(case)
        for key,row in case["methods"].items():
            print(key, {k:v for k,v in row.items() if k not in ("gradients","times_ms")}, flush=True)
    data["soft_sweep"] = [summarize(lambda t: soft(t, 8, eps=e), x, v0, g0)
                          for e in (.05,.15,.25)]
    data["hard_rotations"] = [summarize(lambda t: hard(t,21,a),x,v0,g0)
                              for a in (0.,.031,.052)]
    data["implicit_low_orders"] = low_orders(x, v0, g0)
    data["unrolled_low_orders"] = low_orders(x, v0, g0, False)
    return data


if __name__ == "__main__":
    data = run()
    (ROOT/"aiming_results.json").write_text(json.dumps(data, indent=2, allow_nan=False),
                                            encoding="utf8")
