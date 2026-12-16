[中文](../zh-CN/14-compare.md) · **English**

# 14 · Differentiating two surface models in the same coordinates

[Chapter 13](13-fit.md) fitted a spline table to 66 XY coefficients. Differentiating a 64×64 table directly gives 4,096 components. To compare with the original 66, let control heights vary with the prescription. Use the optimized mirror from [Experiment 09](../../reports/09-compare.md).

## 1 · Precompute the projected powers

Both axes use the same samples. Rows of V index sample positions and columns index powers zero through ten. Columns of B index spline controls. Least-squares projection P maps 512 samples to 64 heights. Each column of T represents one monomial in control space.

$$
V_{ij}=(x_i/10)^j,\quad P=B^\dagger,\quad
T_{64\times11}=P_{64\times512}V_{512\times11},\quad
C=TAT^T.
$$

A is the 11×11 coefficient table from [Chapter 11](11-mirror.md). Inspect the first four entries of row 32 and the four central entries of C using zero-based indices.

$$
T_{31,0:4}\approx[1,-0.01721311,-0.00009876,0.00001530],
\quad C_{31:33,31:33}\approx
\begin{bmatrix}-0.00030899&-0.00032444\\-0.00032873&-0.00032201\end{bmatrix}.
$$

~~~pycon
>>> import torch
>>> from trace_compare import System, Projection
>>> from mirror import IX, IY
>>> m = System('mirror')
>>> c = m.c.clone().requires_grad_()
>>> project = Projection(64,False)
>>> T,C = project.t,project(c)
>>> def eight(x):
...     return [round(v,8) for v in x.detach().flatten().tolist()]
>>> T.shape, eight(T[31,:4]), eight(C[31:33,31:33])
(torch.Size([64, 11]), [1.0, -0.01721311, -9.876e-05, 1.53e-05], [-0.00030899, -0.00032444, -0.00032873, -0.00032201])

~~~

## 2 · Map gradients back to 66 coefficients

With fixed samples, T stays constant. Substitute the control differential into the loss inner product and cycle the trace to obtain the reverse map. Keep only terms through total degree ten.

$$
dC=T\,dA\,T^T,\quad dL=\operatorname{tr}(G_C^T dC),\qquad
G_A=T^TG_C T,\quad
g_{ij}=(G_A)_{ij},\ i+j\le10.
$$

The constant column consists of ones, so summing all height derivatives gives the constant coefficient derivative. The output lists the constant, horizontal linear and vertical linear terms.

~~~pycon
>>> L = m.loss(m.detector(C))
>>> GC,g = torch.autograd.grad(L,(C,c))
>>> torch.testing.assert_close((T.T @ GC @ T)[IX,IY],g)
>>> torch.testing.assert_close(GC.sum(),g[0])
>>> GC.shape, g.shape, eight(g[:3])
(torch.Size([64, 64]), torch.Size([66]), [4.855e-05, 0.00043734, 0.00114594])

~~~

## 3 · Separate image and gradient errors

Use the same launches and fixed target. The outputs are two target RMS values in µm and the relative gradient discrepancy in percent.

~~~pycon
>>> native = m.loss(m.detector(c))
>>> ref, = torch.autograd.grad(native,c)
>>> def discrepancy(v):
...     return round(float((v-ref).norm()/ref.norm())*100,5)
>>> round(native.item()**.5*1000,6), round(L.item()**.5*1000,6), discrepancy(g)
(4.405103, 4.405043, 0.03551)

~~~

**Exercise** Does 128×128 meet a 0.01% relative gradient tolerance at this prescription?

~~~pycon
>>> dense = Projection(128,False)(c)
>>> discrepancy(torch.autograd.grad(m.loss(m.detector(dense)),c)[0])
0.00395

~~~

**Answer** Yes at this design. Check again after updates. The linear table formula applies to XY coefficients. The asphere has a nonlinear conic term, so the code recomputes its sag and differentiates through the projection.

[Previous](13-fit.md) · [Implementation](../../trace_compare.py) · [Measurements](../../run_trace_compare.py) · [Contents](README.md) · [Next](15-gpu.md)
