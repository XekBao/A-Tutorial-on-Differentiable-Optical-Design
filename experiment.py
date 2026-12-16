"""Fixed-EFL lens bending with a focus-only control, gradient and holdout checks."""

import argparse
import json
from pathlib import Path

import torch

from optics import Setup, bundle, field_mse, spot_offsets, trace


def best_gap(setup, rays, c1):
    """Exact least-squares refocus. Detector coordinates are affine in axial gap."""
    ref = c1.new_tensor(41.)
    x = spot_offsets(trace(setup, rays, c1, ref))
    slope = spot_offsets(trace(setup, rays, c1, ref + 1)) - x
    return ref - (x * slope).sum() / slope.square().sum()


def optimize(setup, rays, snapshots=None, model=trace):
    c0 = torch.tensor(1 / setup.initial_radius, dtype=torch.float64)
    gap0 = best_gap(setup, rays, c0)
    params = torch.zeros(2, dtype=torch.float64, requires_grad=True)
    solver = torch.optim.LBFGS([params], max_iter=60, line_search_fn="strong_wolfe",
                               tolerance_grad=1e-10, tolerance_change=1e-14)
    history = []

    def prescription():
        bend, focus = params.tanh()
        return c0 + .02 * bend, gap0 + 4 * focus

    def closure():
        solver.zero_grad()
        c1, gap = prescription()
        mse = field_mse(model(setup, rays, c1, gap)).mean()
        loss = 100 * mse
        loss.backward()
        if not torch.isfinite(params.grad).all():
            raise ValueError("Nonfinite gradient")
        if snapshots is not None:
            snapshots.append((c1.detach(), gap.detach()))
        history.append(float(mse.detach().sqrt() * 1000))
        return loss

    solver.step(closure)
    with torch.no_grad():
        return (c0, gap0), prescription(), history


def metrics(setup, rays, design):
    c1, gap = design
    mse = field_mse(trace(setup, rays, c1, gap))
    return dict(r1_mm=float(1/c1), r2_mm=float(1/setup.back_curvature(c1)),
                air_gap_mm=float(gap), field_rms_um=(1000*mse.sqrt()).tolist(),
                rms_um=float(1000*mse.mean().sqrt()))


def gradient_check(setup, rays, baseline, reference=None):
    # Offset the probe so the focus derivative is not zero at the control optimum.
    probe = torch.stack(baseline) + torch.tensor([.003, .35], dtype=torch.float64)
    probe.requires_grad_()
    loss = field_mse(trace(setup, rays, *probe)).mean()
    grad, = torch.autograd.grad(loss, probe)

    def objective(design):
        xy = (reference(setup, rays, *design) if reference else trace(setup, rays, *design))
        return field_mse(xy).mean()

    with torch.no_grad():
        delta = torch.diag(probe.new_tensor([1e-7, 1e-5]))
        fd = torch.stack([(objective(probe+h)-objective(probe-h))/(2*h[i])
                          for i, h in enumerate(delta)])
    torch.testing.assert_close(grad, fd, rtol=1e-6, atol=1e-10)
    return dict(autograd=grad.tolist(), central_difference=fd.tolist(),
                max_relative_error=float(((grad-fd)/fd).abs().max()))


def run(compare=False):
    setup = Setup()
    train = bundle(setup, 12, 24)
    holdout = bundle(setup, 48, 72, rotation=.037)
    control, result, history = optimize(setup, train)
    report = dict(torch=str(torch.__version__), efl_mm=setup.efl, fields_deg=setup.fields,
                  wavelengths_um=setup.wavelengths, train_rms_um_by_evaluation=history,
                  refocused=metrics(setup, holdout, control),
                  optimized=metrics(setup, holdout, result))
    report["improvement_percent"] = 100 * (1 - report["optimized"]["rms_um"] /
                                           report["refocused"]["rms_um"])
    report["gradient_check"] = gradient_check(setup, train, control)
    from nonlinear import matrix_trace
    from compare import compare as benchmark
    _, nonlinear, evaluations = optimize(setup, train, model=matrix_trace)
    torch.testing.assert_close(torch.stack(nonlinear), torch.stack(result), rtol=1e-7, atol=1e-9)
    report["nonlinear_matrix"] = metrics(setup, holdout, nonlinear)
    report["nonlinear_matrix"]["train_rms_um_by_evaluation"] = evaluations
    probe = torch.stack(control) + control[0].new_tensor([.003, .35])
    report["benchmark"] = benchmark(setup, train, probe)
    report["dense_benchmark"] = benchmark(setup, holdout, probe, repeats=15)
    from paraxial import propagate
    _, matrix_result, _ = optimize(setup, train, model=propagate)
    report["matrix_design"] = metrics(setup, holdout, matrix_result)
    cm = matrix_result[0]
    report["matrix_refocused"] = metrics(setup, holdout, (cm, best_gap(setup, train, cm)))
    for name, design in (("refocused", control), ("optimized", result),
                         ("matrix_design", matrix_result)):
        pred = field_mse(propagate(setup, holdout, *design)).mean().sqrt()
        report[name]["paraxial_rms_um"] = float(1000 * pred)
    if compare:
        from reference import check_mapleray, mapleray_trace
        report["mapleray"] = check_mapleray(setup, control, result)
        report["mapleray"]["gradient_check"] = gradient_check(
            setup, bundle(setup, 6, 16, rotation=.12), control, mapleray_trace)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mapleray", action="store_true", help="check against local MapleRay")
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = run(args.mapleray)
    output = json.dumps(report, indent=2, allow_nan=False)
    print(output)
    Path("results.json").write_text(output + "\n", encoding="utf-8")
