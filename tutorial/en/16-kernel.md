[中文](../zh-CN/16-kernel.md) · **English**

# 16 · How does a CUDA kernel propagate one ray's gradient?

[Experiment 11](../../reports/11-kernel.md) assigns one ray to each thread. Training stores the hit, incoming direction and distance, seven doubles per surface. The six surfaces of the triplet need 6,967,296 bytes for 20,736 rays. Inference skips this storage.

## 1 · Start at the detector

Take the first ray of the optimized XY mirror. Four Newton updates yield hit $h$ and unit normal $n$. The reflected direction $o=d-2(d^Tn)n$ sets the third projection column. The detector sits at $z=-10$ mm.

$$
h\approx(1.019041,0.031090,39.994554)^T,\quad
o\approx(0.175924,0.097326,-0.979581)^T,\quad
s=\frac{-10-h_z}{o_z},\quad q=h_{xy}+s o_{xy}.
$$

At fixed direction the two rows represent detector coordinates and the three columns represent hit coordinates. Moving the hit axially changes the remaining travel. The direction derivative includes the distance $s$.

$$
J=\frac{\partial q}{\partial h}=
\begin{bmatrix}1&0&-o_x/o_z\\0&1&-o_y/o_z\end{bmatrix}
\approx\begin{bmatrix}1&0&0.179591\\0&1&0.099355\end{bmatrix},
\quad \frac{\partial q}{\partial o}=sJ.
$$

The mean squared loss gives $u=2(q-(10,5)^T)/9216$. Lift this two-component gradient into three dimensions with $\bar h=J^Tu,\ \bar o=s\bar h$.

```pycon
>>> import torch
>>> from gpu_trace import DeviceSystem
>>> m = DeviceSystem('mirror', 'cpu')
>>> h, n = m.hit(m.table(m.c), *m.rays, False, True)
>>> d = m.rays[1][0]
>>> o = d - 2*(d @ n[0])*n[0]
>>> J = torch.eye(2, 3, dtype=o.dtype)
>>> J[:, 2] = -o[:2]/o[2]
>>> q = m.detector(m.c)
>>> [round(float(x), 6) for x in q[0]]
[9.997626, 4.998283]
>>> u = 2*(q[0]-m.target)/len(q)
>>> [round(float(x), 10) for x in J.T @ u]
[-5.152e-07, -3.725e-07, -1.295e-07]

```

## 2 · From reflection to sag

Let $r=(-z_x,-z_y,1)^T$ and $n=r/\|r\|$. Differentiate reflection and normalization in sequence to obtain the slope gradient $a$.

$$
\bar n=-2[(n^T\bar o)d+(d^Tn)\bar o],\qquad
a=-[(\bar n-n(n^T\bar n))/\|r\|]_{xy}.
$$

A moving hit also changes the normal. Correct the transverse gradient with second derivatives, then implicitly differentiate $h_z-z(h_x,h_y,c)=0$. Write $B=\partial z/\partial c_j$ for each coefficient's basis function.

$$
b=\bar h+(z_{xx}a_x+z_{xy}a_y,z_{xy}a_x+z_{yy}a_y,0)^T,\quad
w=\frac{b^Td}{r^Td},\quad
\bar c_j=wB+a_x B_x+a_y B_y.
$$

Check the constant term for the first ray. Its basis is 1 with zero slope, so its contribution is exactly $w$. Verify that component with two separate forward evaluations.

```pycon
>>> c = m.c.clone().requires_grad_()
>>> def one(v):
...     return (m.detector(v)[0]-m.target).square().sum()/len(q)
>>> g, = torch.autograd.grad(one(c), c)
>>> delta = torch.zeros_like(c)
>>> delta[0] = 1e-6
>>> fd = (one(m.c+delta)-one(m.c-delta))/2e-6
>>> torch.isclose(g[0], fd, rtol=1e-5, atol=1e-13).item()
True

```

**Exercise** With upstream gradient $(1,0)^T$, what is the axial hit gradient? Does CUDA Graph replay change it?

**Answer** Read row one, column three, about 0.179591. Replay reuses the operations. The order of atomic additions across rays can still affect the last digits of the total gradient.

[Previous](15-gpu.md) · [Kernel](../../trace_kernel.cu) · [Interface](../../kernel_trace.py) · [Contents](README.md) · [Next](17-variable.md)
