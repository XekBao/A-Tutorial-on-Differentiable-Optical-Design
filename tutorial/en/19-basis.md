[中文](../zh-CN/19-basis.md) · **English**

# 19 · Folding the cubic basis into the control grid

Reuse ray 1700 at +8° and 587.6 nm on the first surface in [Chapter 18](18-mixed.md). [Experiment 14](../../reports/14-basis.md) tests four equivalent paths. Derive the weights first, then move position-independent work ahead of tracing.

## 1 · From recurrence to a matrix

Measure uniform knots in grid spacings and take the current cell as $0\le t<1$. At degree zero only $N_{0,0}=1$ is nonzero. The Cox–de Boor recurrence gives

$$
N_{i,p}=\frac{t-i}{p}N_{i,p-1}+\frac{i+p+1-t}{p}N_{i+1,p-1}.
$$

Degree one yields $[1-t,t]$ and degree two gives $[(1-t)^2,1+2t-2t^2,t^2]/2$. For the second cubic column the numerator is $(t+2)(1-t)^2+(2-t)(1+2t-2t^2)=4-6t^2+3t^3$. Expand the remaining columns similarly. Matrix rows index powers 0 through 3 and columns give the four weight polynomials in control order.

$$
T(t)=[1,t,t^2,t^3],\quad
M=\frac16\begin{bmatrix}
1&4&1&0\\-3&0&3&0\\3&-6&3&0\\-1&3&-3&1
\end{bmatrix},\quad B(t)=T(t)M.
$$

Use the actual hit for both cell coordinates. Each axis has 64 controls and 61 cells of width 22/61 mm. Compare recurrence with matrix evaluation.

```pycon
>>> import torch
>>> from variable_fit import Builder
>>> from gpu_trace import DeviceSystem
>>> from fit_ray import hit
>>> m = DeviceSystem('asphere','cpu')
>>> c = Builder('cpu').build(torch.stack(m.faces),'D')
>>> h = hit(m,c[0],m.c.new_tensor(0.))
>>> q = c[0,25:29,10:14]
>>> M = q.new_tensor([[1,4,1,0],[-3,0,3,0],[3,-6,3,0],[-1,3,-3,1]])/6
>>> t = ((h[:2]+11)*61/22).frac()
>>> def T(x): return torch.stack((x**0,x,x**2,x**3))
>>> def recur(x):
...     w = {0:1.}
...     for p in (1,2,3):
...         w = {i:((x-i)*w.get(i,0)+(i+p+1-x)*w.get(i+1,0))/p for i in range(-p,1)}
...     return torch.stack(list(w.values()))
>>> u,v = T(t[0]),T(t[1])
>>> torch.testing.assert_close(recur(t[0]),u@M)
>>> def show(x): return [round(a,8) for a in x.flatten().tolist()]
>>> show(t),show(u@M)
([0.58396479, 0.05171891], [0.0120016, 0.42522213, 0.52958616, 0.03319011])

```

## 2 · Regroup the products

The patch $Q$ from Chapter 18 spans rows 25–28 and columns 10–13. Define $A=MQM^T$. Entry $A_{ij}$ multiplies the local term $t_x^i t_y^j$. Its value is $\sum_{kl}M_{ik}Q_{kl}M_{jl}$.

$$
A\approx\begin{bmatrix}
0.74706345&-0.06696809&0.00151394&7.77\,10^{-6}\\
-0.01796705&-6.42\,10^{-5}&3.51\,10^{-6}&-9.34\,10^{-8}\\
0.00162484&6.36\,10^{-6}&-3.33\,10^{-7}&8.6\,10^{-9}\\
1.45\,10^{-6}&-8.64\,10^{-8}&2.2\,10^{-9}&\approx 0
\end{bmatrix}.
$$

The top left entry is sag at the cell origin. All rays visiting this cell reuse the coefficients while its controls stay fixed.

$$
z=(T_xM)Q(T_yM)^T=T_xAT_y^T.
$$

```pycon
>>> A = M@q@M.T
>>> show(A[0])
[0.74706345, -0.06696809, 0.00151394, 7.77e-06]
>>> show(u@A@v),show((u@M)@q@(v@M))
([0.73366442], [0.73366442])

```

## 3 · Recover control gradients

Hold the query position fixed and use sag as the objective. The coefficient gradient is an outer product. Transpose the two transforms to return to controls. Sum contributions from cells sharing a control.

$$
\bar A=T_x^TT_y,\qquad \bar Q=M^T\bar A M.
$$

```pycon
>>> G = M.T@torch.outer(u,v)@M
>>> show(G[1,1])
[0.28237343]
>>> torch.testing.assert_close(G,torch.outer(u@M,v@M))

```

**Exercise** Why was the gradient for the same control 0.275205 in Chapter 18?

**Answer** Here the lateral coordinates stay fixed. In Chapter 18 the hit moved along a ray, introducing the factor $d_z/(d_z-z_xd_x-z_yd_y)$. The derivatives describe different physical questions.

[Previous](18-mixed.md) · [Evaluation](../../trace_kernel.cu) · [Coefficient transform](../../patches.cu) · [Contents](README.md) · [Next](20-density.md)
