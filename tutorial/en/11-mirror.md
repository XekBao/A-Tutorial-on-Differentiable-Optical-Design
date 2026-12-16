[中文](../zh-CN/11-mirror.md) · **English**

# 11 · From a tenth-order XY surface to a reflection matrix

Follow training ray 257 at the initial design in [Experiment 06](../../reports/06-mirror.md). All lengths are in mm. Locate the hit and use the local slopes to construct a reflection matrix.

## 1 · Where do the 66 coefficients go?

Divide both transverse coordinates by 10 mm to obtain dimensionless variables. Rows index horizontal powers and columns index vertical powers, starting at zero. Fill entries above total degree ten with zero. Multiplying by the two power vectors gives sag relative to 40 mm.

$$
u=x/10,\quad v=y/10,\quad a(u)=[1,u,\ldots,u^{10}]^T,\quad
F=z-40-a(u)^T C a(v),\quad C\in\mathbb R^{11\times11}.
$$

Order by total degree. The first six values fill the upper-left triangle. Set remaining active entries to $0.002\sin k$ using one-based indices. The mixed term contributes $0.015uv$ to sag.

$$
C=\begin{bmatrix}0&-0.009&-0.54&\cdots\\0.012&0.015&\cdots&\cdots\\-0.46&\cdots&\cdots&\cdots\\\vdots&\vdots&\vdots&\ddots\end{bmatrix}.
$$

~~~pycon
>>> import torch
>>> from mirror import initial, launch, intersect, surface, reflect, trace, loss, IX, IY
>>> c = initial().requires_grad_()
>>> C = c.new_zeros(11,11).index_put((IX,IY),c)
>>> c.numel(), C[1,1].item(), C[9,2].item()
(66, 0.015, 0.0)

~~~

## 2 · How does the hit transmit derivatives?

Start at the reference plane and take four updates. The directional slope appears in the denominator. A near-zero slope makes both intersection and differentiation sensitive. Differentiate the converged root at fixed launch and direction.

$$
H=P+td,\qquad t\leftarrow t-\frac{F(H)}{\nabla F(H)^Td},\qquad
\frac{\partial t}{\partial c_{ij}}=\frac{u^iv^j}{\nabla F(H)^Td}.
$$

~~~pycon
>>> def six(a):
...     return [round(v,6) for v in a.detach().flatten().tolist()]
>>> rays = tuple(a[256:257] for a in launch(16))
>>> p,d = rays
>>> six(p), six(d)
([-2.697147, -3.931059, 0.0], [0.19518, 0.09759, 0.9759])
>>> h,n = intersect(c,rays,True)
>>> f,raw = surface(c,h)
>>> six(h), six(raw @ d.T), six(n)
([5.278481, 0.056755, 39.87814], [0.985223], [0.047357, 0.000706, 0.998878])
>>> dt, = torch.autograd.grad(((h-p)*d).sum(),c,retain_graph=True)
>>> torch.testing.assert_close(dt[0],1/(raw*d).sum())

~~~

The constant term has numerator 1, giving a distance derivative near 1.015. Recompute the normal at the differentiable hit to retain slope changes due to motion along the mirror.

## 3 · Reading the reflection matrix by column

Use the unit normal $N=\nabla F/\|\nabla F\|$. Flip the normal component and retain the tangent component. Each column is the reflection of a coordinate basis vector. Each row computes one output component. The upper block of the six-state matrix preserves the hit.

$$
R_{ij}=\delta_{ij}-2N_iN_j,\qquad
R\approx\begin{bmatrix}
0.995515&-0.000067&-0.094607\\
-0.000067&0.999999&-0.001410\\
-0.094607&-0.001410&-0.995514
\end{bmatrix},\qquad
\begin{bmatrix}H\\d'\end{bmatrix}=
\begin{bmatrix}I_3&0\\0&R\end{bmatrix}
\begin{bmatrix}H\\d\end{bmatrix}.
$$

~~~pycon
>>> R = torch.eye(3,dtype=c.dtype) - 2*n.T@n
>>> out = (R @ d.T).T
>>> torch.testing.assert_close(out, reflect(d,n,False))
>>> six(out), six(trace(c,rays,True,True))
([0.101971, 0.096201, -0.990125], [10.415317, 4.902938])

~~~

The reflected axial component is negative, giving positive travel to the detector. The benchmark minimizes mean square distance to a fixed target, including any displacement of the spot as a whole.

$$
Q=H_{xy}+\frac{-10-H_z}{d'_z}d'_{xy},\quad L=\frac1m\sum_{k=1}^m\|Q_k-(10,5)^T\|^2.
$$

~~~pycon
>>> bundle = launch(16)
>>> grads = [torch.autograd.grad(loss(c,bundle,k),c)[0] for k in "ABCD"]
>>> six(grads[1][:3])
[0.147537, 4.765805, -0.721816]
>>> all(torch.allclose(g,grads[0],atol=1e-11,rtol=1e-10) for g in grads)
True

~~~

A and C unroll Newton. B and D differentiate implicitly. A and B use dot products, C and D form matrices. This checks one common design. See the [report](../../reports/06-mirror.md) for timings and central differences.

**Exercise** Does reversing the normal change the reflected direction?

**Answer** No. Both signs cancel, $(-N)(-N)^T=NN^T$.

~~~pycon
>>> torch.testing.assert_close(reflect(d,-n,True),out)

~~~

[Previous](10-boundary.md) · [Model](../../mirror.py) · [Benchmark](../../run_mirror.py) · [Contents](README.md) · [Next](12-scaling.md)
