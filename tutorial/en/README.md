[中文](../zh-CN/README.md) | **English**

# From one ray to a differentiable lens

**MapleRay tutorial on differentiable optics** · 2026-12-16 · Experiments 01–18, 3D ray matrices and a 4f relay

If we make the front of a lens more strongly curved, where will a marginal ray go? Will the spot shrink? To connect these questions, we have to find an intersection, refract the ray, follow it through the remaining surfaces and decide how to measure the spot.

We'll start by calculating one curvature update by hand, then follow PyTorch as it scales the calculation to six surfaces and 39 variables. You'll need Snell's law, vector dot products and single-variable differentiation.

## Learning path

| Chapter | What you'll learn | Related work |
|---|---|---|
| [01 · Tracing a ray with matrices](01-rays.md) | Derive propagation and refraction matrices from geometry and read batched tensors | [01 · Singlet](../../reports/01-singlet.md) |
| [02 · From image height to curvature](02-backward.md) | Derive the gradient −32 by hand, backpropagate through matrices and build a bundle loss | [01 · Singlet](../../reports/01-singlet.md) |
| [03 · Beyond the paraxial approximation](03-surfaces.md) | Build tangent projections, compute reflection and refraction, and follow gradients through a sphere | [02 · Projection matrices](../../reports/02-matrix.md) |
| [04 · Differentiating at the intersection](04-newton.md) | Differentiate Newton intersections implicitly, check 39 derivatives and run an optimization | [03 · Aspheric triplet](../../reports/03-newton.md) |
| [05 · Free space and apertures](05-apertures.md) | Recognize exact linear propagation and understand clipping and throughput gradients | Teaching example |
| [06 · Two tenth-order aspheres and five 6×6 matrices](06-skew-ray.md) | Construct each entry for a 3D skew ray and verify the output | [First lens from 03](../../reports/03-newton.md) |
| [07 · Arbitrary asymmetric apertures](07-aperture-mask.md) | Transform that ray to stop coordinates and test decenter, rotation and obstruction | Continues Chapter 6 |
| [08 · Four masks at the center of a 4f relay](08-4f.md) | Trace six rays through two ideal lenses and compare a disk, central obstruction, annulus and L-shaped opening | Teaching example |
| [09 · Aiming at an asymmetric stop](09-aiming.md) | Solve for the launch point, integrate pupil area and differentiate the aiming solution | [04 · Ray aiming](../../reports/04-aiming.md) |
| [10 · Hard stops](10-boundary.md) | Separate interior and edge derivatives · [Interactive skew ray](../stop-edge.html#en) | [05 · Boundary integration](../../reports/05-boundary.md) |
| [11 · XY mirror](11-mirror.md) | Trace a skew ray and compare four gradients | [06 · Freeform mirror](../../reports/06-mirror.md) |
| [12 · B-spline gradients](12-scaling.md) | Accumulate gradients from local control patches | [07 · Gradient scaling](../../reports/07-scaling.md) |
| [13 · Surface fitting](13-fit.md) | Fit sampled sag and check normals | [08 · Spline fidelity](../../reports/08-fit.md) |
| [14 · Comparing gradients](14-compare.md) | Map control gradients back to design variables | [09 · Matched tracing](../../reports/09-compare.md) |
| [15 · GPU tracing](15-gpu.md) | Verify optics and time CUDA execution | [10 · GPU comparison](../../reports/10-gpu.md) |
| [16 · CUDA kernels](16-kernel.md) | Trace one ray backward | [11 · CUDA kernels](../../reports/11-kernel.md) |
| [17 · Design variables](17-variable.md) | Update spline controls from a prescription | [12 · Optimization](../../reports/12-variable.md) |
| [18 · Mixed variables](18-mixed.md) | Follow a ray through a fitted surface | [13 · Mixed optimization](../../reports/13-mixed.md) |
| [19 · Cubic basis](19-basis.md) | Cache local polynomial coefficients | [14 · Spline evaluation](../../reports/14-basis.md) |
| [20 · Grid density](20-density.md) | Balance error, memory and runtime | [15 · Grid sweep](../../reports/15-density.md) |
| [21 · Adaptive knots](21-adaptive.md) | Refresh affected cells | [16 · Adaptive grids](../../reports/16-adaptive.md) |
| [22 · Sparse gradients](22-sparse.md) | Select trainable heights | [17 · Sparse controls](../../reports/17-sparse.md) |
| [23 · Direct evaluation](23-direct.md) | Trace without a polynomial cache | [18 · Direct sparse tracing](../../reports/18-direct.md) |
| [24 · Order and tolerances](24-order.md) | Interpret high-order fits | [19 · Order sweep](../../reports/19-order.md) |

**New to the topic?** Start with [Chapter 1](01-rays.md). **Already familiar with tracing?** Go straight to gradients in [Chapter 2](02-backward.md). The [interactive singlet lab](../../MapleRay-Lab.html) replays Experiments 01 and 02. Chapter 4 runs the triplet code directly. The linked lab and experiment reports are in Chinese.

## Matrix reference by task

For a given entry, identify the input column and then the output row. Matrices of the same size may act on different quantities.

| Task | Matrix or table | Meaning of rows and columns |
|---|---|---|
| [Glass propagation and two refractions](01-rays.md) | 2×2 for a 5 mm thick N-BK7 singlet | Output height and reduced angle by input height and reduced angle |
| [Backpropagation to the front surface](02-backward.md) | 2×2 transpose and weight gradient | The transpose maps output gradients to inputs. Each weight gradient corresponds to one original entry. |
| [Local projection, reflection and refraction](03-surfaces.md) | 3×3 for a skew ray at an asphere | 3D direction components |
| [Newton intersections and sensitivities](04-newton.md) | 3×3 intersection Jacobian | Hit coordinates by launch coordinates |
| [Six surfaces and 39 variables](04-newton.md) | 6×6 parameter table plus three gaps | Surface number by shape parameter |
| [Free space and soft apertures](05-apertures.md) | Two complex field samples and three soft-edge weights | The first acts on fields, the second on ray powers |
| [Two tenth-order surfaces](06-skew-ray.md) | Five 6×6 state matrices | 3D position and direction components |
| [Decentered, rotated L-shaped stop](07-aperture-mask.md) | 4×4 coordinate transform and 3×3 power mask | Coordinate components for the first, ray indices for the second |
| [4f relay and center mask](08-4f.md) | Four translations, two ideal lenses and one power mask | State components for each ray, then one power entry per ray |
| [Ray aiming](09-aiming.md) | 2×2 Jacobian and 2×39 sensitivities | Rows index hit coordinates, columns index launch coordinates or design variables |
| [Edge flux](10-boundary.md) | Rotation and normal projection | Project 39 hit sensitivities onto the outward normal |
| [Reflection](11-mirror.md) | 11×11 coefficients and 3×3 reflection | XY powers and reflected basis directions |
| [Local support](12-scaling.md) | 4×4 cubic basis and local gradient | Rows and columns select horizontal and vertical controls |
| [Fitting](13-fit.md) | 512×32 basis and 32×32 controls | Samples by control, then horizontal by vertical control |
| [Projection](14-compare.md) | 64×11 projected powers | Rows index controls and columns index exponents |
| [GPU coefficients](15-gpu.md) | 11×11 coefficients to 64×64 controls | Compare 66 derivatives through the projected powers |
| [Detector](16-kernel.md) | 2×3 projection derivative | Map a pixel gradient to the 3D hit |
| [Local derivative](17-variable.md) | 4,096×6 control Jacobian | Return gradients to selected variables |
| [Local patch](18-mixed.md) | From 6×6 prescription to 4×4 patch | Compare curvature and decenter |
| [Basis change](19-basis.md) | 4×4 controls to 4×4 coefficients | Pull gradients back to controls |
| [Grid size](20-density.md) | 16 to 512 controls per axis | Locate a patch and estimate memory |
| [Cell basis](21-adaptive.md) | Cell-specific 4×4 matrix | Locate all cells touched by an edit |
| [Index map](22-sparse.md) | From a 4×4 patch to a short gradient | Skip inactive contributions |
| [Direct weights](23-direct.md) | Reuse local weights for gradients | Compare cache and control bytes |
| [Edge departure](24-order.md) | Fix edge amplitude | Compare RMS and peak error |

Chapters 1 and 2 use the singlet from Experiment 01 and an incident height of 5 mm. Chapters 3, 4, 6 and 7 revisit the same skew ray at the first lens from Experiment 03. The complex-field example, reflected branch, apertures and 4f relay are teaching cases outside the original benchmarks.

## Run the examples

Use Python 3.12 and PyTorch 2.8.0 in double precision on CPU. Open PowerShell in the MapleRay-Experiments root. This workspace already has a virtual environment. On another machine, create it with `python -m venv .venv` and run `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`. See the [project notes](../../README.md).

For interactive practice, start `.\.venv\Scripts\python.exe`. Enter the code after `>>>` in chapter order. The prompt `...` indicates a continuation. Lines without prompts give the expected output. Start each chapter in a fresh Python session.

To check every chapter in both languages, run the following command from the project root.

~~~powershell
.\.venv\Scripts\python.exe -B tutorial\check.py
~~~

For a detailed log of one chapter, run `.\.venv\Scripts\python.exe -B -m doctest -v tutorial\en\08-4f.md`. The examples run without the main MapleRay project and leave experiment results unchanged.

## Notation

| Symbol | Meaning | Convention |
|---|---|---|
| $P,D$ | Ray position and unit direction | Positions in mm, optical axis along +z |
| $y,u$ | Meridional height and reduced angle | $u=n\theta$ with angle in radians |
| $n,\eta$ | Index and incident-to-transmitted index ratio | Air is the reference medium |
| $c,k$ | Vertex curvature and conic constant | $c=1/R$, positive for a center of curvature to the right |
| $q,H,t$ | Origin and hit relative to the vertex, distance along the ray | $H=q+tD$ in mm |
| $N,G$ | Outgoing-side unit normal and gradient received at a node | Column vectors in equations, coordinates on the last axis in code |
| $J,L$ | Mean squared spot radius and scalar optimizer loss | J in mm², RMS displayed as $1000\sqrt J$ µm |

## Revision history

- **2026-12-16** Added Chapter 24 on single and mixed aspheres.

- **2026-12-16** Added Chapter 23 on direct sparse gradients without a polynomial cache.

- **2026-12-16** Added Chapter 22 on sparse gradients and hit filtering.

- **2026-12-16** Added Chapter 21 on adaptive knots and incremental updates.

- **2026-12-16** Added Chapter 20 on control grid density and fitting error.

- **2026-12-16** Added Chapter 19 on cubic basis functions and cached polynomials.

- **2026-12-16** Added Chapter 18 on shared control grids and ray coordinates.

- **2026-12-16** Added Chapter 17 on selecting variables and updating a local fit.

- **2026-12-16** Added Chapter 16 on a CUDA backward pass for an XY mirror.

- **2026-12-16** Added Chapter 15 on CUDA accuracy checks and timing.

- **2026-12-16** Added Chapter 14 on comparing analytic and spline gradients.

- **2026-12-16** Added Chapter 13 on B-spline fitting and normal errors.

- **2026-12-16** Added Chapter 12 on five gradient methods and local B-spline support.

- **2026-12-16** Added Chapter 11 on differentiating a freeform mirror.

- **2026-12-16** Added a skew ray crossing the notch in Chapter 10, with 21 traced hits and a bilingual interactive diagram.
- **2026-12-16** Added Chapter 10 on hard-stop boundary gradients.

- **2026-12-16** · Added Chapter 9 on aiming and throughput in a triplet. Organized both editions into separate language folders.

- **2026-12-16** · Added parallel Chinese and English editions, chapter links and Chapter 8 on a 4f relay with four central aperture geometries.
- **2026-12-16** · Added worked matrix examples, a reference by task, prescription gradients, Newton steps, a two-sample field, coordinate rotations and masks for ray powers.
- **2026-12-16** · Added Chapters 6 and 7. Follow one skew ray through five numerical matrices and a decentered L-shaped stop with an obstruction.
- **2026-12-16** · First five chapters on paraxial matrices, exact refraction, gradient derivations, Newton solves in a triplet, free space and clipping. Each includes runnable examples, exercises, answers and source links.

Existing chapter numbers stay stable. Updates to a familiar topic go into its chapter. New topics get their own chapters. Consult each experiment report and its data snapshot for measured values and run conditions.
