[中文](../zh-CN/15-gpu.md) · **English**

# 15 · Comparing surface models on a GPU

[Chapter 14](14-compare.md) matched the design variables. [Experiment 10](../../reports/10-gpu.md) also keeps tracing, loss and gradients on the same device. The examples run on CUDA when available and otherwise verify the equations on CPU. Benchmark timings require CUDA.

## 1 · Which matrices move to the GPU?

Use the optimized tenth-order XY mirror. Place 66 coefficients in the 11×11 matrix A by exponent. Each row of T represents a control and its columns represent powers zero through ten. Transfer T once and rebuild C on the device whenever the coefficients change.

$$
A_{ij}=\begin{cases}c_{(i+j)(i+j+1)/2+j}&i+j\le10\\0&i+j>10\end{cases},
\qquad C_{64\times64}=T_{64\times11}A_{11\times11}T^T_{11\times64}.
$$

Indices start at zero. The mixed xy term is coefficient 4. Inspect the four central entries of C in mm.

~~~pycon
>>> import torch
>>> from gpu_trace import DeviceSystem, DeviceProjection
>>> device = 'cuda' if torch.cuda.is_available() else 'cpu'
>>> m = DeviceSystem('mirror',device)
>>> project = DeviceProjection(64,False,device)
>>> x = m.c.clone().requires_grad_()
>>> A = m.table(x)
>>> C = project(x)
>>> A.shape, project.t.shape, C.shape, bool(A[1,1] == x[4])
(torch.Size([11, 11]), torch.Size([64, 11]), torch.Size([64, 64]), True)
>>> [round(v,8) for v in C[31:33,31:33].detach().flatten().tolist()]
[-0.00030899, -0.00032444, -0.00032873, -0.00032201]

~~~

## 2 · Verify optical accuracy before timing

Both surfaces use the same 9,216 launches. Intersect and reflect each ray, then propagate it to the detector. Compare corresponding hits row by row and convert mm to µm.

$$
\delta_i=1000\|Q_i^{\rm spline}-Q_i^{\rm native}\|_2,\qquad
\delta_{\rm RMS}=\sqrt{\sum_{i=1}^{N}\delta_i^2/N}.
$$

~~~pycon
>>> with torch.no_grad():
...     ref = m.detector(x,check=True)
...     fit = m.detector(C,check=True)
...     delta = 1000*(fit-ref).norm(dim=-1)
>>> ref.shape, round(delta.square().mean().sqrt().item(),6), round(delta.max().item(),6)
(torch.Size([9216, 2]), 0.003176, 0.026087)

~~~

Here `check=True` verifies each path outside timing. Timed passes use the validated fixed prescription and four Newton updates. Check again after changing the design or launches, especially for out-of-domain hits, grazing incidence and total internal reflection.

## 3 · Control and coefficient gradients

The same loss gives gradients for both the control table and the original coefficients. Only the latter can be compared directly to the native model. Cross-check with the projection formula from Chapter 14.

$$
G_A=T^TG_CT,\qquad
e=\|g_{\rm projected}-g_{\rm native}\|_2/\|g_{\rm native}\|_2.
$$

~~~pycon
>>> GC,g = torch.autograd.grad(m.loss(m.detector(C)),(C,x))
>>> g0, = torch.autograd.grad(m.loss(m.detector(x)),x)
>>> torch.testing.assert_close((project.t.T@GC@project.t)[m.indices],g)
>>> GC.numel(), g.numel(), round(100*((g-g0).norm()/g0.norm()).item(),5)
(4096, 66, 0.03551)

~~~

## 4 · Reading the timings

Warm up, then record three events on the same CUDA stream before the differentiable forward pass, before backward and after backward. Wait for the final event before reading elapsed times. Measure inference separately without gradients or loss. The timestamps below are illustrative, in ms.

~~~pycon
>>> start, loss_ready, done = 2.0, 5.5, 7.0
>>> loss_ready-start, done-loss_ready, done-start
(3.5, 1.5, 5.0)

~~~

**Exercise** If inference takes 2.8 ms separately, can we add it to 1.5 ms to time a complete gradient?

**Answer** No. A full gradient needs the recorded operations and the loss, taking 5.0 ms here. CUDA Graph replay requires separate warmup and capture. Distinguish a single evaluation from repeated fixed-shape execution.

[Previous](14-compare.md) · [Device model](../../gpu_trace.py) · [Timing script](../../run_gpu_trace.py) · [Contents](README.md) · [Next](16-kernel.md)
