"""Experiment 05. CPU, float64, single-threaded, paired timing rounds."""
import json
from statistics import median
import torch
from aiming import ROOT, RECTS, aimed, design, soft
from boundary import boundary
from run_aiming import central, relative, summarize, one_pass, storage


def run():
    torch.set_num_threads(1)
    x = design().requires_grad_()
    ref = lambda t: aimed(t, 10, True)
    v, _ = ref(x.detach())
    g = central(ref, x, 1e-4)
    check = central(ref, x, 5e-5)
    torch.testing.assert_close(g, check, atol=1e-8, rtol=1e-5)
    data = dict(torch=str(torch.__version__), threads=1, rectangles=RECTS, parameters=x.tolist(),
                reference=dict(order=10, value=v.tolist(), h=1e-4, gradients=g.tolist(),
                               half_step_gradients=check.tolist(), step_error=relative(check,g)))
    methods = {f"edge{n}":lambda t,n=n: boundary(t,n) for n in (3,4,6,10)}
    methods.update(no_edge=lambda t:boundary(t,6,include_edge=False),
                   soft4=lambda t:soft(t,4), soft8=lambda t:soft(t,8),
                   narrow=lambda t:soft(t,8,eps=.05), wide=lambda t:soft(t,8,eps=.15))
    rows = data["methods"] = {}
    for key, fn in methods.items():
        row = rows[key] = summarize(fn,x,v,g)
        if key.startswith("edge") or key == "no_edge":
            # Classification of nodes right on a line is numerically arbitrary.
            del row["passed"], row["pass_fraction"]
        row.update(saved_bytes=storage(fn,x),times_ms=[])
    keys = list(rows)
    for i in range(11):
        for k in keys:
            times = one_pass(methods[k], x)
            if i >= 2:
                rows[k]["times_ms"].append(times)
        keys = keys[1:]+keys[:1]
    for k,row in rows.items():
        a,b,c = map(median, zip(*row["times_ms"]))
        row.update(forward_ms=a, backward_ms=b, median_ms=c)
        print(k, *(round(row[s],7) for s in ("samples","forward_ms","backward_ms","median_ms",
              "saved_bytes","rms_um","transmission")),row["relative_l2_tau"],row["relative_l2_mse"])
    return data


if __name__ == "__main__":
    (ROOT/"boundary_results.json").write_text(json.dumps(run(),indent=2,allow_nan=False),encoding="utf8")
