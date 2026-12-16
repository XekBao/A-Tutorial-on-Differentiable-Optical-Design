[中文](../zh-CN/09-aiming.md) | **English**

[Contents](README.md) / 09

# Aiming through an asymmetric stop in an aspheric triplet

The ideal 4f relay in [Chapter 8](08-4f.md) gives the stop coordinates directly. Here we use the optimized six-surface lens from [Experiment 03](../../reports/03-newton.md). The first four surfaces redirect the ray. Given a point on the stop, we need to recover its launch position in the entrance pupil.

## 1. Place the opening between surfaces 4 and 5

The stop follows the midpoint of the second air gap, initially at z = 13.503754 mm. Two rectangles with disjoint interiors form a concave polygon. Coordinates are in mm.

$$
\Omega=[-3.8,3.8]\times[-1.9,2.2]\ \cup\
[-3.8,1.0]\times[2.2,4.4].
$$

Choose the 4° field at 587.6 nm. The object is at infinity, so field angle fixes the direction. Let $p=(x_0,y_0)^T$ be the position at the first vertex plane and $F(p,\theta)=(u,v)^T$ the stop coordinates after four surfaces. Aim at $b=(2,-1)^T$.

## 2. Correct the launch point with a 2×2 matrix

Start with $p_0=b$. The actual hit is $(1.799949,-0.148473)$. Subtract the target to get the residual. The first Jacobian row contains the derivatives of u with respect to both launch coordinates. The second row does the same for v.

$$
J_p=\begin{bmatrix}
\partial u/\partial x_0&\partial u/\partial y_0\\
\partial v/\partial x_0&\partial v/\partial y_0
\end{bmatrix}
\approx\begin{bmatrix}
0.900909&-0.000624\\
-0.001148&0.899778
\end{bmatrix}.
$$

Moving the launch point 1 µm along x raises u by about 0.900909 µm and lowers v by about 0.001148 µm. Solve for the first correction.

$$
J_p\Delta p = \begin{bmatrix} -0.200051\\0.851527\end{bmatrix},
\qquad p_1=p_0-\Delta p\approx(2.221399,-1.946093)^T.
$$

~~~pycon
>>> import torch
>>> from aiming import aim, design, mapping, margin, solve
>>> torch.set_num_threads(1)
>>> x = design()
>>> b = x.new_tensor([2., -1.]).expand(3, 3, 1, 2)
>>> h0, _, J0 = mapping(x, b, False)
>>> p1 = b - solve(J0, h0-b)
>>> print([round(y, 6) for y in p1[1, 1, 0].tolist()])
[2.221399, -1.946093]
>>> p, steps = aim(x, b, True)
>>> hit, _, J = mapping(x, p, False)
>>> torch.testing.assert_close(hit, b, atol=1e-10, rtol=0)
>>> print(steps, [round(y, 6) for y in p[1, 1, 0].tolist()])
3 [2.221024, -1.945251]
>>> print((margin(x.new_tensor([[2.,-1.], [2.,3.]])) >= 0).tolist())
[True, False]

~~~

## 3. Why does hit rate differ from throughput?

Aiming puts every target inside the opening, yet part of the incident power is blocked. Convert stop area back to entrance-pupil area using the converged Jacobian.

$$
J_* \approx \begin{bmatrix}0.901653&-0.001196\\-0.001786&0.901350\end{bmatrix},
\quad dA_p = dA_b/|\det J_*|.
$$

~~~pycon
>>> det = torch.linalg.det(J[1, 1, 0])
>>> print(round(det.item(), 6), round(1/det.item(), 6))
0.812703 1.230462

~~~

Locally, 1 mm² of stop area corresponds to approximately 1.230462 mm² at launch. Apply this conversion at each node and divide by the full pupil area $\pi\,9^2$. Folds, multiple launch points per target or targets beyond the pupil require explicit treatment of branches and integration limits.

## 4. Differentiate the aiming solution

Hold the local target b fixed and differentiate $F(p,\theta)=b$. The six surfaces and three gaps have 39 optimization variables. Each column on the right corresponds to one of them.

$$
\underbrace{J_p}_{2\times2}
\underbrace{\frac{dp}{d\theta}}_{2\times39}
=-\underbrace{\frac{\partial F}{\partial\theta}}_{2\times39}.
$$

The [implementation](../../aiming.py) solves a linear system directly. Unrolling records the aiming iterations. Implicit differentiation reconnects the aiming gradient at the root. The area weights also vary with the design, so the final mapping Jacobian must remain differentiable. We retain the full surface-intersection graph for that evaluation because the first-order shortcut in Chapter 4 cannot supply general second derivatives.

~~~pycon
>>> from aiming import aimed
>>> from run_aiming import gradients
>>> x = x.requires_grad_()
>>> val, grad, info = gradients(lambda t: aimed(t, 4, True), x)
>>> print(info["samples"], info["passed"], round(100*val[0].item(), 4))
288 288 20.2057
>>> print(tuple(grad.shape))
(2, 39)

~~~

The final 2×39 table contains the gradients of throughput and 100 times the mean squared radius. It shares the shape of the launch-position derivative above, but its rows represent different quantities.

**Exercise** Can we reuse the aiming solution if only the curvature of surface 5 changes?

**Answer** Yes for this model. The first four surfaces and air gaps determine the path to the stop. Retrace the last two surfaces to check clipping and image coordinates.

[Previous](08-4f.md) · [Experiment 04](../../reports/04-aiming.md) · [Contents](README.md) · [Next](10-boundary.md)
