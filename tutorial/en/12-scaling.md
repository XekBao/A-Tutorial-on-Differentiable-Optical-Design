[中文](../zh-CN/12-scaling.md) · **English**

# 12 · How do 4,096 control points receive ray gradients?

Keep the oblique incidence and decentered target from [Chapter 11](11-mirror.md). [Experiment 07](../../reports/07-scaling.md) retains the constant, linear and quadratic terms of that initial surface. All trainable height corrections start at zero on this common base.

$$
z_0=40+0.0012x-0.0009y-0.0046x^2+0.00015xy-0.0054y^2,\quad
F=z-z_0-\sum_j c_j B_j(x,y).
$$

## 1 · What do the five methods compute?

Start with six XY variables in the order $1,u,v,u^2,uv,v^2$, where $u=x/10,v=y/10$. Each sensitivity belongs to one coefficient. Forward differences reuse the initial loss. Central differences sample both sides. Returning both loss and gradient takes 7 and 13 traces respectively.

$$
g_j^+=\frac{L(c+h e_j)-L(c)}{h},\qquad
g_j^\pm=\frac{L(c+h e_j)-L(c-h e_j)}{2h}.
$$

~~~pycon
>>> from scaling import Mirror, METHODS
>>> import torch
>>> m = Mirror('xy2')
>>> rows = [m.compute(m.zero,k) for k in METHODS]
>>> len(rows), rows[0][1].shape, round(1000*rows[0][0].sqrt().item(),3)
(5, torch.Size([6]), 558.065)
>>> [float((g-rows[-1][1]).norm()/rows[-1][1].norm()) < 1e-8 for _,g in rows]
[False, True, True, True, True]

~~~

The last three methods unroll four Newton steps, differentiate the converged root implicitly, or use a handwritten adjoint. The example compares to the adjoint for convenience. The report uses an independent complex-step implementation.

## 2 · Select 16 controls from a 3D hit

Switch to a 64×64 uniform cubic B-spline. Each axis spans 61 cells over 21 mm. For the horizontal coordinate, the integer part selects four consecutive rows and the fractional part determines row weights. The vertical coordinate selects columns the same way.

$$
\xi=(x+10.5)\frac{61}{21},\quad i=\lfloor \xi\rfloor,\quad j=\lfloor(y+10.5)61/21\rfloor,\quad t=\xi-i,\quad
a(t)=\frac16\begin{bmatrix}
1&-3&3&-1\\4&0&-6&3\\1&3&3&-3\\0&0&0&1
\end{bmatrix}
\begin{bmatrix}1\\t\\t^2\\t^3\end{bmatrix}.
$$

Each row represents one neighboring control and each column a power. The first ray sees a local correction $a^TC_{\rm local}b$. Read each matrix entry from the flat parameter vector at these zero-based indices.

$$
K_{rs}=64(i+r)+(j+s),\quad r,s\in\{0,1,2,3\},\qquad
K=\begin{bmatrix}
2014&2015&2016&2017\\2078&2079&2080&2081\\2142&2143&2144&2145\\2206&2207&2208&2209
\end{bmatrix}.
$$

~~~pycon
>>> m = Mirror('bs64')
>>> loss, (hit,raw,n,out,length,e,hessian,basis) = m.trace(m.zero,second=True)
>>> idx,a,b,da,db = basis
>>> def six(x):
...     return [round(u,6) for u in x.tolist()]
>>> six(hit[0]), idx[0,1].tolist()
([0.22096, 0.002876, 40.000038], [2078, 2079, 2080, 2081])
>>> six(a[0]), six(b[0])
([0.105332, 0.647976, 0.246216, 0.000476], [0.019806, 0.473928, 0.484371, 0.021895])
>>> idx.unique().numel(), m.size
(2956, 4096)

~~~

## 3 · How does one ray contribute to the full gradient?

Take row two, column two. Raising that control moves the hit forward along the ray. The implicit formula from the previous chapter gives the distance derivative.

$$
\frac{\partial t_{\rm ray}}{\partial c_{2079}}
=\frac{0.647976\times0.473928}{0.976150}\approx0.314597.
$$

~~~pycon
>>> slope = raw[0] @ m.d[0]
>>> round(float(a[0,1]*b[0,1]/slope),6)
0.314597

~~~

Let $\bar t$ be the distance adjoint including normal variation due to hit motion, and $\bar r$ the adjoint of the unnormalized normal. Each ray produces a 4×4 matrix. The first term captures distance changes and the remaining terms capture direct slope changes. Both derivative vectors include the conversion to inverse millimeters.

$$
G=\frac{\bar t}{\nabla F^Td}ab^T-\bar r_x a_x b^T-\bar r_y a b_y^T.
$$

Accumulate local gradients by index across rays. The loss derivative for control 2079 combines several rays and has different units from the distance derivative above.

~~~pycon
>>> _,g = m.adjoint(m.zero)
>>> round(g[2079].item(),8), g.count_nonzero().item()
(0.00424594, 2956)
>>> torch.testing.assert_close(g,m.compute(m.zero,'implicit')[1])

~~~

**Exercise** Can the 1,140 unsampled controls be removed permanently?

**Answer** The current sample cannot establish that. Some supports may always lie outside the disk, but denser sampling or a new field or design can change coverage. Validate the optimized mirror with a denser independent bundle.

[Previous](11-mirror.md) · [Model](../../scaling.py) · [Benchmark](../../run_scaling.py) · [Contents](README.md) · [Next](13-fit.md)
