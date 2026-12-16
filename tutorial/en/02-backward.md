[Contents](README.md) / 02　·　[中文](../zh-CN/02-backward.md) | **English**

# From image height to curvature

**Which way should the curvature change, and by how much?** The detector is fixed at 120 mm, and the ray lands 0.4 mm above the axis.

## 1. Multiply out the matrices from Chapter 1

The incident height is 2 mm and the index difference is 0.5. Refraction gives $u=-0.5\times 2c=-c$. The upper-right entry of the propagation matrix is 80 mm. With lengths expressed in mm, we obtain

$$
y'=2-80c,\qquad L=\tfrac12(y')^2.
$$

We want this ray to reach the origin. At $c=0.02$ the loss is $L=0.08$ mm². Starting at the loss, follow the gradient back through each node.

| Node | Forward value | Derivative of loss with respect to the node |
|---|---:|---:|
| Loss $L$ | 0.08 | 1 |
| Image height $y'$ | 0.4 | $1\times y'=0.4$ |
| Curvature $c$ | 0.02 | $0.4\times(-80)=-32$ |

The negative sign tells us that increasing the curvature slightly will reduce the loss here. With a learning rate of 0.0001, one update $c_{new}=c-\alpha\,dL/dc$ gives $c_{new}=0.0232$. Image height drops to 0.144 mm. Solving $2-80c=0$ directly gives the optimal curvature of 0.025 mm⁻¹, or a radius of 40 mm.

## 2. Let PyTorch backpropagate through the matrices

~~~pycon
>>> import torch
>>> c = torch.tensor(0.02, dtype=torch.float64, requires_grad=True)
>>> one, zero = c.new_tensor(1.), c.new_tensor(0.)
>>> R = torch.stack([one, zero, -.5*c, one]).reshape(2, 2)
>>> T = c.new_tensor([[1., 80.], [0., 1.]])
>>> y = (T @ R @ c.new_tensor([2., 0.]))[0]
>>> y.retain_grad()
>>> L = .5 * y.square()
>>> L.backward()
>>> print(round(y.grad.item(), 4), round(c.grad.item(), 4))
0.4 -32.0
>>> with torch.no_grad():
...     updated = c - .0001*c.grad
>>> print(round(updated.item(), 4), round((2-80*updated).item(), 4))
0.0232 0.144

~~~

`torch.stack` keeps the curvature-dependent entries connected to the graph. Extracting a Python number with `c.item()` before building the matrix yields the same values but breaks the gradient path to the curvature. `retain_grad()` keeps the gradient at an intermediate node for inspection. Clear accumulated gradients before each new optimization evaluation.

## 3. Why transpose the matrix?

Let $Y=MX$ and write the loss gradient at the output as a column vector $G_Y$. If only input j changes, output i changes at a rate of $M_{ij}$. Summing the contributions from all outputs gives

$$
\frac{\partial L}{\partial X_j}=\sum_i M_{ij}(G_Y)_i,
\qquad G_X=M^T G_Y.
$$

Changing a single entry $M_{ij}$ directly affects only output i, at a rate of $X_j$. Hence

$$
G_M=G_Y X^T,\qquad
\frac{dL}{dc}=\sum_{ij}(G_M)_{ij}\frac{\partial M_{ij}}{\partial c}.
$$

In our example, the detector gradient is $(0.4,0)^T$. Multiplying by $T^T$ gives a gradient of $(0.4,32)^T$ for the refracted state. The lower-left entry of the refraction matrix has gradient $32\times2=64$. Multiply by its derivative with respect to curvature, $-0.5$, to recover **−32**.

The sensitivity of the loss travels back toward the input. Light still propagates to the right. If the matrix depends on the input position, differentiate the matrix itself as well. For a general layer $Y=f(X)$, backpropagation computes $G_X=J_f^TG_Y$, where $J_f$ is the local Jacobian. The program can evaluate this product directly.

### Worked example · Read the gradient of each matrix entry

Return to the N-BK7 ray at the end of Chapter 1 and set $L=y_4^2/2$. Start with the final air gap g. The output gradient is $(0.210013,0)^T$ because the loss depends only on height. Multiply on the left by the transpose of the propagation matrix.

$$
G_3=\begin{bmatrix}1&0\\40.833322&1\end{bmatrix}
\begin{bmatrix}0.210013\\0\end{bmatrix}
\approx\begin{bmatrix}0.210013\\8.575508\end{bmatrix}.
$$

The second component shows how 40.83 mm of propagation amplifies sensitivity to the exit direction. To find the effect of changing each matrix entry, take the outer product of the output gradient with the input state of this segment.

$$
G_{T_2}=\begin{bmatrix}0.210013\\0\end{bmatrix}
\begin{bmatrix}4.810713&-0.112670\end{bmatrix}
\approx\begin{bmatrix}1.010310&-0.023662\\0&0\end{bmatrix}.
$$

Rows index output components and columns index inputs. The air gap appears only in row 1, column 2, so $dL/dg=-0.023662$. The upper-left entry has a gradient too, but the 1 in that position is a physical constant that the optimizer must preserve.

One layer upstream, the gradient with respect to the rear refraction matrix is

$$
G_{R_2}=G_3 X_2^T\approx
\begin{bmatrix}1.010310&-0.012059\\41.254309&-0.492423\end{bmatrix}.
$$

Curvature appears only in the lower-left entry, so take 41.254309. Repeating the procedure at the front gives 44.715753. The prescription links both surfaces, so we need both contributions.

## 4. How do gradients combine across rays?

Aiming each ray at the origin would pull off-axis images toward the axis. Instead, the experiment uses a single three-color centroid $\mu_f$ per field. Let M be the number of equally weighted rays and $Q_i$ their image coordinates.

$$
J=\frac1M\sum_i\|Q_i-\mu_{f(i)}\|^2,\qquad
\frac{\partial J}{\partial Q_i}=\frac2M(Q_i-\mu_{f(i)}).
$$

The centroid also depends on the parameters. Terms containing the same centroid derivative cancel because $\sum_{i\in f}(Q_i-\mu_f)=0$. A common centroid preserves lateral chromatic aberration. Centering each wavelength independently would remove shifts between colors.

A shared curvature receives contributions from every ray. Experiment 01 adds a second dependency. To keep focal length fixed, the rear curvature $c_2$ varies with the front curvature $c_1$.

$$
\frac{dJ}{dc_1}=
\frac{\partial J}{\partial c_1}+
\frac{\partial J}{\partial c_2}\frac{dc_2}{dc_1}.
$$

Open the [interactive lab](../../MapleRay-Lab.html) at the first frame. In the gradient table at the bottom, check the sum of the two paths. Select a different pupil ray and see which column changes.

### Worked example · Verify both curvature paths in PyTorch

At the symmetric starting point, the fixed-focal-length constraint gives $dc_2/dc_1=1$. The two interfaces have opposite index differences. Their combined contribution is $(41.254309-44.715753)(1.51679844-1)\approx-1.788869$ for this ray's loss.

~~~pycon
>>> from optics import Setup
>>> from paraxial import layers
>>> s = Setup()
>>> c1 = c.new_tensor(1/45, requires_grad=True)
>>> gap = c.new_tensor(40.8333218046367, requires_grad=True)
>>> mats = layers(s, c1, gap)
>>> v = c.new_tensor([5., 0.])
>>> for layer in mats:
...     v = layer[1] @ v
>>> dc, dg, front, rear = torch.autograd.grad(.5*v[0]**2, [c1, gap, mats[0], mats[2]])
>>> print([round(z.item(), 6) for z in (front[1,1,0], rear[1,1,0], dc, dg)])
[44.715753, 41.254309, -1.788869, -0.023662]

~~~

Now use the full bundle from Experiment 01. At the best-focus reference position, individual rays still favor moving the detector, but their gradients with respect to g cancel.

~~~pycon
>>> from optics import bundle, field_mse, trace
>>> rays = bundle(s, 12, 24)
>>> J = field_mse(trace(s, rays, c1, gap)).mean()
>>> dc_all, dg_all = torch.autograd.grad(J, (c1, gap))
>>> print(round(dc_all.item(), 6), abs(dg_all.item()) < 1e-12)
-0.774284 True

~~~

This calculation uses exact tracing and the full-bundle objective J. Multiplying the single paraxial ray's result by the number of rays would give a different quantity.

**Exercise** If we raise the learning rate to 0.001 and still follow the negative gradient, must the loss decrease?

**Answer** The curvature jumps to 0.052 and the image height becomes −2.16 mm. The gradient gives a local direction. We still have to choose a step length. The experiment uses L-BFGS with a line search that may try several candidates per iteration.

[Previous](01-rays.md) · [Solver source](../../experiment.py) · [Next · Beyond the paraxial approximation →](03-surfaces.md)
