"""One objective + gradient per timing, including the unperturbed FD evaluation."""

from statistics import median
from time import perf_counter
import torch

from nonlinear import matrix_trace, compact_trace
from optics import trace, field_mse


def compare(setup, rays, probe, repeats=31):
    x = probe.detach().requires_grad_()
    steps = torch.diag(x.new_tensor([1e-7, 1e-5]))

    def loss(model, v):
        return field_mse(model(setup, rays, *v)).mean()

    def evaluate(model):
        if model is None:
            with torch.no_grad():
                val = loss(trace, x)
                grad = torch.stack([(loss(trace, x+h) - loss(trace, x-h))/(2*h[i])
                                    for i, h in enumerate(steps)])
        else:
            val = loss(model, x)
            grad, = torch.autograd.grad(val, x)
        return val.detach(), grad

    models = dict(finite_difference=None, autograd=trace, implicit_matrix=matrix_trace,
                  implicit_compact=compact_trace)
    ref, grad = evaluate(trace)
    results = {}
    with torch.no_grad():
        xy = trace(setup, rays, *x)
        other = matrix_trace(setup, rays, *x)
        torch.testing.assert_close(xy, other, rtol=0, atol=1e-10)
    for name, model in models.items():
        saved = {}

        def pack(tensor):
            storage = tensor.untyped_storage()
            saved[storage.data_ptr()] = storage.nbytes()
            return tensor.detach()

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            value, derivative = evaluate(model)
        torch.testing.assert_close(value, ref, rtol=0, atol=1e-12)
        torch.testing.assert_close(derivative, grad, rtol=1e-6, atol=1e-10)
        results[name] = dict(gradient=derivative.tolist(), saved_bytes=sum(saved.values()),
                             max_relative_error=float(((derivative-grad)/grad).abs().max()))
    samples = {key: [] for key in models}
    for i in range(repeats + 5):
        keys = list(models)
        shift = i % len(keys)
        for name in keys[shift:] + keys[:shift]:
            start = perf_counter()
            evaluate(models[name])
            elapsed = perf_counter() - start
            if i >= 5:
                samples[name].append(1000 * elapsed)
    for name in models:
        results[name]["median_ms"] = median(samples[name])
    return dict(methods=results, repeats=repeats, threads=torch.get_num_threads(),
                probe=probe.tolist(), rays=xy.numel()//2,
                max_xy_error_mm=float((xy-other).abs().max()))

