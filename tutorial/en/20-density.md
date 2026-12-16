[中文](../zh-CN/20-density.md) · **English**

# 20 · Do denser grids require more controls per ray?

[Experiment 15](../../reports/15-density.md) uses the six cubic splines of [Chapter 19](19-basis.md). Each evaluation still reads 4×4 numbers. Density changes where they are found and the storage and refresh cost of the full grid.

## 1 · Follow the same ray

K controls per axis give $K-3$ cells. Rows of the first control matrix $C$ run along x and columns along y. Entries are projected control heights in mm. Convert hit $h$ to a cell index and local coordinate.

$$
u=\frac{K-3}{22}(h_x+11,h_y+11),\quad (i,j)=\lfloor u\rfloor,\quad t=u-\lfloor u\rfloor.
$$

Ray 1700 moves from a patch starting at row 25, column 10 on the 64 grid to row 52, column 20 on the 128 grid. Intersect the ray again on each newly fitted surface.

```pycon
>>> import torch
>>> from gpu_trace import DeviceSystem
>>> from variable_fit import Builder
>>> from fit_ray import hit
>>> m = DeviceSystem('asphere','cpu')
>>> def locate(k):
...     c = Builder('cpu',k).build(torch.stack(m.faces[:1]),'D')[0]
...     h = hit(m,c,m.c.new_tensor(0.))
...     u = (h[:2]+11)*(k-3)/22
...     i,j = u.floor().long().tolist()
...     return (i,j),c[i:i+4,j:j+4].shape,round(h[2].item(),9)
>>> locate(64)
((25, 10), torch.Size([4, 4]), 0.733664416)
>>> locate(128)
((52, 20), torch.Size([4, 4]), 0.733664422)

```

## 2 · Estimate coefficient storage

Store $A=MQM^T$ from Chapter 19 per cell. Rows and columns are the local x and y powers. For six surfaces the double-precision controls and precomputed coefficients require the following byte counts.

$$
S_C=6K^2\cdot8,\qquad S_A=6(K-3)^2\cdot16\cdot8.
$$

```pycon
>>> def mib(k):
...     return tuple(round(v/2**20,3) for v in (6*k*k*8,6*(k-3)**2*16*8))
>>> mib(64),mib(512)
((0.188, 2.725), (12.0, 189.757))

```

At 512 a single coefficient table is about 190 MiB. With dense rays D peaked at an extra 491.38 MiB for training, including intermediate states and gradients. Input controls are separate.

## 3 · Compare gradients in the same space

Control counts differ across grids. Pull gradients back to the same 36 physical parameters before comparing against analytic surfaces. Read the archive and select dense-ray runs with maximum detector error below 0.1 μm.

```pycon
>>> import json
>>> from pathlib import Path
>>> import variable_fit
>>> path = Path(variable_fit.__file__).parent/'reports/data/density.json'
>>> cases = json.loads(path.read_text(encoding='utf8'))['cases']
>>> dense = [r for r in cases if r['rays']==331776]
>>> [r['size'] for r in dense if r['max_spot_um'] < .1]
[64, 128, 256, 512]
>>> [round(r['modes']['physical']['C']['analytic_relative'],9) for r in dense[2:4]]
[5.743e-06, 3.88e-07]

```

**Exercise** Which tested grid is smallest if maximum error must be below 0.01 μm? How many values does each query need after upgrading from 64?

**Answer** 128×128, with maximum dense-ray error about 0.00659 μm. Each query still reads 16 values. Newton iterations repeat queries and can move between cells.

[Previous](19-basis.md) · [Sweep](../../run_density.py) · [Contents](README.md) · [Next](21-adaptive.md)
