[中文](../zh-CN/17-variable.md) · **English**

# 17 · How does one curvature update 4,096 controls?

[Experiment 12](../../reports/12-variable.md) uses the triplet. Selecting the curvature of surface one gives Adam one dimensionless variable $x$ with physical curvature $c=c_0+0.0015x$. Newton probes on surface six reach 10.521 mm, so this chapter increases the sampling half-width from 10.5 to 11 mm.

```pycon
>>> import torch
>>> from gpu_trace import DeviceSystem
>>> from variable_fit import Builder, Variables
>>> m = DeviceSystem('asphere','cpu')
>>> v = Variables(m.faces,1)
>>> x = m.c.new_zeros(1,requires_grad=True)
>>> f = v.rows(x)
>>> [round(t,7) for t in f.detach()[0].tolist()]
[0.0257705, -0.6738482, -0.0206181, -0.016854, 0.0008387, -0.0003352]

```

## 1 · Build one Jacobian row

Each prescription row holds $(c,k,A_4,A_6,A_8,A_{10})$ for one surface. Use the two-axis projection $PZP^T$ from Chapter 14. Evaluate $B_{ij}=B_j(x_i)$ at 512 uniformly spaced midpoints. The 64 rows of $P=B^\dagger$ index controls and its 512 columns index samples. With $r^2=X^2+Y^2$, the conic term is

$$
s=\sqrt{1-(1+k)c^2r^2},\qquad z=\frac{cr^2}{1+s},\quad
z_c=\frac{r^2}{s(1+s)},\qquad z_k=\frac{cz^2}{2s}.
$$

Project each of six derivative tables and flatten in row order to obtain the local $4096\times6$ Jacobian $J$. Each row maps to one control height and each column to one physical parameter. Zero-based control $(40,40)$ has row index $40\times64+40=2600$.

$$
J_{2600,:}=\left[(PDP^T)_{40,40}\right]_{D\in(z_c,z_k,u^2,u^3,u^4,u^5)},\quad u=r^2/100
$$

$$
\approx [9.3826454,\ 0.00074482,\ 0.03467670,\ 0.00636691,\ 0.00115791,\ 0.00020856].
$$

```pycon
>>> b = Builder('cpu')
>>> b.refresh(f)
>>> row = torch.cat((b.local[1:,0,40,40],b.high[:,2600]))
>>> [round(t,8) for t in row.tolist()]
[9.38264541, 0.00074482, 0.0346767, 0.00636691, 0.00115791, 0.00020856]
>>> C = b.build(f,'E')
>>> round(C[0,40,40].item(),10)
0.2404886971

```

## 2 · Update and differentiate

Near anchor $f_0$, E uses $\mathrm{vec}(C)\approx\mathrm{vec}(C_0)+J(f-f_0)$. The code stores two nonlinear derivatives separately from four shared power tables. Increase curvature by $10^{-5}$ and compare D's full nonlinear projection with E's local approximation.

```pycon
>>> moved = v.rows(x+1e-5/.0015)
>>> [round(b.build(moved,mode)[0,40,40].item(),10) for mode in 'DE']
[0.2405825236, 0.2405825235]

```

Let $g$ be the upstream control gradient. Then $\bar f=J^Tg$. With curvature alone selected, $\bar x=0.0015\bar f_0$, where subscript 0 denotes the first component. Assign unit gradient to control 2600 and zero elsewhere to isolate that row.

```pycon
>>> gx, = torch.autograd.grad(C[0,40,40],x)
>>> round(gx.item(),9)
0.014073968
>>> torch.testing.assert_close(gx[0],.0015*row[0])

```

**Exercise** At step 62 of the one-variable E run, the native gradient norm was about $8.48\times10^{-7}$ with 5.36% relative discrepancy. What was the absolute discrepancy? Must the direction be wrong?

**Answer** About $4.55\times10^{-8}$. Both have the same sign and cosine 1. Near a stationary point, check the absolute discrepancy and recompute the loss with native surfaces.

[Previous](16-kernel.md) · [Fitting](../../variable_fit.py) · [Optimization](../../run_variable_fit.py) · [Contents](README.md) · [Next](18-mixed.md)
