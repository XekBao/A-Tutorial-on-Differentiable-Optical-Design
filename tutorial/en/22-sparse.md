[中文](../zh-CN/22-sparse.md) · **English**

# 22 · Where do three selected gradients go?

[Chapter 21](21-adaptive.md) refreshed local coefficients. [Experiment 17](../../reports/17-sparse.md) also returns only the selected gradients to the optimizer. The benchmark uses 512×512 controls per surface. We start with an 8×8 teaching grid.

## 1 · Number the selected controls

The global index is $i=(fK+r)K+c$ with zero-based surface, row and column. On the first surface (3,3), (3,4) and (4,3) map to 27, 28 and 35. Assign them consecutive positions in a length-three gradient vector. Mark the rest with −1.

```pycon
>>> import torch
>>> from sparse_trace import masks
>>> ids = torch.tensor([27,28,35])
>>> slots,active = masks(8,ids)
>>> patch = slots.view(6,8,8)[0,1:5,1:5]
>>> patch.tolist()
[[-1, -1, -1, -1], [-1, -1, -1, -1], [-1, -1, 0, 1], [-1, -1, 2, -1]]

```

Rows and columns of this 4×4 map correspond to rows and columns 1 through 4 of the grid. Entries are gradient destinations. Cell flag $H_{ij}$ indicates whether its block has a nonnegative entry. Of the 5×5 cells on surface one, only the last cell is unaffected.

$$
H_{ij}=\max_{0\le a,b<4}\mathbf{1}[s_{i+a,j+b}\ge0],\qquad
H=\begin{bmatrix}
1&1&1&1&1\\1&1&1&1&1\\1&1&1&1&1\\1&1&1&1&1\\1&1&1&1&0
\end{bmatrix}.
$$

```pycon
>>> active.sum().item(), active[0,4,4].item()
(24, 0)

```

## 2 · Accumulate directly into three entries

At the midpoint of cell (1,1) the uniform cubic weights on each axis are $b=[1,23,23,1]^T/48$. With sag at fixed coordinates as objective the local derivative matrix is $bb^T$. Read only the entries assigned to 0, 1 and 2 above.

$$
g=\frac{1}{2304}[529,23,23]^T.
$$

```pycon
>>> b = torch.tensor([1.,23.,23.,1.],dtype=torch.float64)/48
>>> keep = patch>=0
>>> g = b.new_zeros(3)
>>> _ = g.index_add_(0,patch[keep].long(),torch.outer(b,b)[keep])
>>> (g*2304).round().int().tolist()
[529, 23, 23]

```

Tracing also includes hit motion and normal variation, as derived in [Chapter 16](16-kernel.md). A cell with no open heights can skip parameter writes. Position and direction gradients must still reach preceding elements.

## 3 · Why can equal counts take different times?

Read the dense uniform-grid run of Experiment 17. With 65,536 heights selected over six faces, count affected cells and the percentage of hits they cover.

```pycon
>>> import json, sparse_trace
>>> from pathlib import Path
>>> path = Path(sparse_trace.__file__).parent/'reports/data/sparse.json'
>>> cases = json.loads(path.read_text(encoding='utf8'))['grids']['uniform'][1]['cases']
>>> def coverage(kind):
...     row = next(r for r in cases[kind] if r['count']==65536)
...     return row['cells'], round(100*row['hit_fraction'],2)
>>> coverage('cluster'), coverage('random')
((69874, 8.15), (767557, 49.75))

```

**Exercise** When two hits share a control, can the second write replace the first?

**Answer** No. Both contributions add. For two identical midpoint queries with unit upstream gradients the first component is $1058/2304$. CUDA uses atomic addition for concurrent writes.

[Previous](21-adaptive.md) · [Mapping](../../sparse_trace.py) · [Kernel](../../trace_kernel.cu) · [Contents](README.md) · [Next](23-direct.md)
