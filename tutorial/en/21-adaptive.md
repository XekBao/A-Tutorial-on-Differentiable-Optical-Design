[中文](../zh-CN/21-adaptive.md) · **English**

# 21 · How do we move knots and refresh only affected cells?

[Experiment 16](../../reports/16-adaptive.md) separates two decisions. Place knots before fitting, then decide which coefficients to refresh after an edit. Use the first surface with 64 controls per axis from [Chapter 20](20-density.md).

## 1 · Allocate more cells near the edges

Set $n=61$ and extend each end by three knots at the adjacent cell spacing. Select a parameter that reduces initial slope error. Surface one selects $\alpha=0.12$ and the other five select 0.18.

$$
w_i=2i/n-1,\qquad e_i=11w_i[1+\alpha(1-w_i^2)].
$$

```pycon
>>> import torch
>>> from adaptive import Axis, region
>>> u,n = Axis(64,0),Axis(64,.12)
>>> def show(v): return [round(x,7) for x in v.flatten().tolist()]
>>> show(u.width[[0,30]]), show(n.width[[0,30]])
([0.3606557, 0.3606557], [0.2783088, 0.4039228])

```

With the same 61 cells the edges narrow and the center widens. Hold the transverse coordinates of the Chapter 18 hit fixed to isolate knot relocation.

```pycon
>>> x = torch.tensor([-1.77299631,-7.3747899],dtype=torch.float64)
>>> u.weights(x)[0].tolist(),n.weights(x)[0].tolist()
([[25, 26, 27, 28], [10, 11, 12, 13]], [[26, 27, 28, 29], [11, 12, 13, 14]])

```

## 2 · Each cell has its own basis matrix

Let $U$ include the extended knots. Substitute $x=e_i+(e_{i+1}-e_i)t$ into the recurrence. At degree zero the current interval has weight 1 and the others have weight 0.

$$
N_{j,p}=\frac{x-U_j}{U_{j+p}-U_j}N_{j,p-1}
+\frac{U_{j+p+1}-x}{U_{j+p+1}-U_{j+1}}N_{j+1,p-1}.
$$

Arrange the cubic terms in four rows for $1,t,t^2,t^3$ and four columns for controls 26 to 29. Input row $T=[1,t,t^2,t^3]$ gives four horizontal weights $TM_{26}$.

$$
M_{26}\approx\begin{bmatrix}
0.167490&0.666586&0.165924&0\\
-0.502471&0.003138&0.499333&0\\
0.502471&-1.003370&0.500899&0\\
-0.167490&0.500959&-0.499568&0.166099
\end{bmatrix}.
$$

```pycon
>>> t = (x[0]-n.edges[26])/n.width[26]
>>> w = torch.stack([t**i for i in range(4)]) @ n.M[26]
>>> [round(v,6) for v in w.tolist()]
[0.121796, 0.65723, 0.220803, 0.00017]
>>> torch.testing.assert_close(w.sum(),w.new_tensor(1.))

```

The matrix product from Chapter 19 still applies. Select one matrix per axis and divide physical derivatives by the corresponding cell widths.

$$
A_{26,11}=M_{26} Q_{26,11} M_{11}^T,\qquad
\bar Q_{26,11}=M_{26}^T\bar A_{26,11}M_{11}.
$$

## 3 · How many cells change after editing 64 heights?

Control index 28 belongs to four blocks starting at 25 through 28. Editing indices 28 through 35 on both axes affects starts 25 through 35, or $11^2=121$ cells. IDs below are ordered by surface, horizontal index and vertical index.

```pycon
>>> ids = region(64,0,28,28,8)
>>> len(ids),ids[0].item(),ids[-1].item()
(121, 1550, 2170)
>>> 6*61**2
22326

```

**Exercise** How many cells need refreshing after editing control (0,0) on the first surface? Can all other control gradients be set to zero?

**Answer** Only one cell. Full backpropagation must still accumulate contributions from other cells. Unedited controls can affect loss. If changing curvature affects the entire table, recompute the affected region.

[Previous](20-density.md) · [Adaptive grids](../../adaptive.py) · [Contents](README.md) · [Next](22-sparse.md)
