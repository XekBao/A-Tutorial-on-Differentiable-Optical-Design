# MapleRay experiments 01–19 · Findings and design decisions

2026-12-16 · [中文](summary.md) / **English** · [Reports and data](../README.md) · [Tutorial](../tutorial/en/README.md)

**Keep the traditional solver and prioritize a differentiable backend for large, continuous problems with verifiable gradients.** The strongest evidence comes from iterative intersections and scalar objectives with many controls. The experiments have yet to compare two solvers end to end inside MapleRay. The integration proposals below are separate from the prototype measurements.

## 1. Where does differentiation pay off?

| Question | Evidence | Design implication |
|---|---|---|
| Is paraxial optimization sufficient? | [01](01-singlet.md) Predicted singlet RMS was 35.78 µm. Exact tracing gave 184.44 µm, refocusing gave 73.22 µm and exact optimization gave 70.50 µm. | Validate with exact rays and allow the baseline to refocus. |
| Should every intersection use implicit gradients? | [02](02-matrix.md) Direct autodiff won for closed-form spherical roots. [03](03-newton.md) With six Newton intersections and 39 variables, 30 steps fell from 1.285 to 0.912 s at the same 43.7192 µm validation RMS. | For stable converged roots, differentiate the intersection equation to avoid storing iteration history. |
| Does reflection need explicit matrices? | [06](06-mirror.md) Four gradients agreed within finite-difference resolution on a tenth-order XY mirror. Implicit intersections and dot products took 29.98 ms for 16,384 rays. | Share surface parameters and evaluate normals per hit. Dot products implement exact reflection. |
| What changes at high dimension? | [07](07-scaling.md) On one CPU thread with 4,096 variables, serial central differences took 25.88 s and a hand-coded adjoint took 4.10 ms. | This measures one scalar objective gradient. The ratio cannot predict a full multi-residual DLS Jacobian or time to convergence. |

## 2. Does an accurate gradient guarantee a good design?

**Check how the objective changes with the design.** In [04](04-aiming.md) a hard mask on fixed samples gave a zero throughput gradient. Aiming 288 quadrature rays at the asymmetric opening gave 0.000638% relative throughput gradient error. In [05](05-boundary.md) sixth-order boundary integration took 116.64 ms and an eight-ring, 0.10 mm soft edge took 147.25 ms. The faster four-ring soft edge exceeded 1% error on both gradients. Multiple occluders may change the boundary mapping.

**Then check sampling and field coverage.** In [07](07-scaling.md) training improved while denser validation worsened with 1,024 training rays and 4,096 heights. [13](13-mixed.md) differentiated up to 57 variables including shape, thickness, gaps, indices, decenter and tilt. With 56 variables the nonnegative training fields improved from 43.697 to 30.477 µm RMS, yet the omitted −8° field reached 107.14 µm. Training on five symmetric fields brought both ±8° fields to about 50.55 µm each. Track training loss, independent rays, worst field and throughput separately.

## 3. When should splines replace analytic surfaces?

In [08](08-fit.md) all three tested surfaces met 0.1 nm sag RMS, 1 µrad normal RMS and 0.1 µm ray displacement RMS at 32×32. Both mirrors required 64×64 for the maximum displacement criterion. [19](19-order.md) varied order and amplitude and found strong dependence on the acceptance metric.

![Single radial departure at 20 mm aperture and 64×64 controls](19-order.svg)

At 20 mm aperture, 64×64 controls, 100 µm edge departure and 1 nm tolerance, the highest passing single order was 12 by RMS and 10 by peak absolute error. Equal-weight mixtures reached 20 and 12 respectively. Keeping the analytic conic gave the same cutoffs as direct fitting. At order 12 the direct sag RMS was only 0.362 nm, yet peak displacement after one refraction reached 2.492 µm. Rim peaks at 256×256 remain unresolved. All cutoffs refer to sampled points and tested orders.

With matched design variables in [09](09-compare.md), projected 64×64 splines cost 28.2%–49.8% more for forward and backward on CPU across three cases. In [12](12-variable.md) the six-surface, 36-variable design took 65.49 ms for 100 steps on analytic surfaces and 163.87 ms with the fastest spline approximation, refreshing a local linearization every ten steps. Keep analytic prescriptions native and introduce splines for independent local control. Hybrid error maps remain untested.

## 4. What limits GPU performance?

GPU tests used an RTX 4090 Laptop. Compare matched conditions within each report. Method letters vary across experiments.

| Change | Observation |
|---|---|
| [10](10-gpu.md) Fixed-shape replay | On the optimized XY mirror with 9,216 rays, projected splines took 1.609 ms and analytic tracing 3.285 ms. At 147,456 rays the advantage fell to about 4%. Analytic tracing led on both triplet workloads. |
| [11](11-kernel.md) Custom CUDA | Under CUDA Graph the native triplet forward and backward fell from 4.5812 to 0.4029 ms. Relative gradient differences from matched PyTorch stayed below 2.4×10⁻¹². |
| [14](14-basis.md) [15](15-density.md) Precomputation | At 64 controls per axis local polynomials beat expanded weights by 1.72–1.91×. Including refits reduced this to 1.17–1.69×. At 512 with full updates, direct basis matrices led on both ray counts. |
| [16](16-adaptive.md) [17](17-sparse.md) Local updates | Adaptive knots sometimes reduced peak displacement. For 64 clustered controls on a uniform grid with 20,736 rays, local refresh and sparse accumulation cut total time from 2.367 to 0.496 ms. Scattered edits reduced the gain. |

![Speed and memory trade-offs in Experiment 18](18-direct.svg)

In [18](18-direct.md) on a uniform 512 grid with the smaller beam and 64 clustered controls, dropping the polynomial cache reduced estimated training peak from 217.31 to 27.55 MiB and increased time from 0.497 to 0.666 ms. With all controls open, time fell from 1.477 to 0.728 ms, mainly from avoiding forward refresh. Local caching beat both direct methods in all 30 configurations at 331,776 rays. Record ray count, edit coverage and memory budget when choosing a method.

## 5. Proposed integration checks for MapleRay

1. **Share the problem definition.** Preserve variable order, units, bounds, links, fields, wavelengths, stops, sampling and each operand’s raw value, target, weight, scale and residual. Keep a finite-difference reference and flag operands without derivative support.
2. **Validate predictions before derivatives.** Freeze a prescription and compare hits, valid rays and individual residuals. Check smooth directional derivatives at several step sizes and validate clipping against boundary integration or dense references. Matching scalar gradients alone cannot establish row-wise Jacobian agreement.
3. **Benchmark complete solves.** Hold initialization, algorithm, constraints and stopping rules fixed while changing the derivative source. Report time to the same feasible target, failure rate, peak memory and independent field results. Dual-backend DLS, full operand coverage, complex mechanical interference and measured error maps still need this validation.
