[Contents](README.md) / 04　·　[中文](../zh-CN/04-newton.md) | **English**

# Differentiating at the intersection · From Newton's method to 39 variables

**A ray takes four iterations to reach a surface.** To find how far its intersection moves when an aspheric coefficient changes, must the backward pass retrace all four iterations?

Separate the task of locating the hit from that of finding its derivative. The first depends on the solver. The second follows from the geometric constraint at the hit.

## 1. Reduce a 3D intersection to a scalar equation

Place the origin at the current surface vertex and write the ray as $H(t)=q+tD$. Experiment 03 describes each surface by its sag. Define $r^2=x^2+y^2$ and $v=(r/10\,\mathrm{mm})^2$.

$$
s(r^2)=\frac{cr^2}{1+\sqrt{1-(1+k)c^2r^2}}+
a_4v^2+a_6v^3+a_8v^4+a_{10}v^5.
$$

Each of the four a coefficients gives its term's sag contribution in mm at a radius of 10 mm. In millimeters the conventional fourth-order coefficient is $A_4=a_4/10^4$. Entering the normalized amplitudes directly into a conventional prescription would greatly exaggerate the higher-order terms.

Define the residual $F=H_z-s(H_x^2+H_y^2)$. At the hit, $F=0$. Start with the distance to the vertex plane, $t_0=-q_z/D_z$, and use the current tangent to estimate the next root.

$$
t_{j+1}=t_j-\frac{F(t_j)}{F_t(t_j)},\quad
F_t=\nabla_H F\cdot D,\quad
\nabla_H F=(-2H_xs',-2H_ys',1).
$$

Here $s'$ denotes differentiation with respect to $r^2$. `triplet.residual` returns F and its **unnormalized** spatial gradient. Use that gradient for the Newton step, then normalize it for refraction. Normalizing too early would change the denominator's scale.

### Worked example · One Newton update per row

Take the first surface of Experiment 03 and the skew ray from [Chapter 6](06-skew-ray.md). Launch at $q=(4,7,-10)^T$, with $D$ obtained by normalizing $(0.06,-0.035,1)^T$. The last column of each row supplies the next row's input.

| Update | t / mm | Residual F / mm | Directional derivative $F_t$ | New t / mm |
|---|---:|---:|---:|---:|
| 1 | 10.024095969 | −0.827824475 | 0.996491085 | 10.854835438 |
| 2 | 10.854835438 | −0.000042451 | 0.996388883 | 10.854878043 |
| 3 | 10.854878043 | −1.13 × 10⁻¹³ | 0.996388878 | 10.854878043 |

The initial negative residual means the ray has reached the vertex plane but has yet to meet the curved surface. The final t fills entries (1,4), (2,5) and (3,6) of $T_1$ in Chapter 6. This table follows one ray. A batch waits until even the largest residual meets the tolerance.

## 2. Skip the iteration history in the backward pass

At the intersection, $F(t^*(\theta),\theta)=0$. Taking the total derivative with respect to an input parameter gives

$$
F_t\frac{dt^*}{d\theta}+F_\theta=0
\quad\Longrightarrow\quad
\boxed{\frac{dt^*}{d\theta}=-\frac{F_\theta}{F_t}}.
$$

The partial derivative $F_\theta$ holds t fixed. The parameter could be a curvature, an upstream air gap or a component of the incident direction. Any parameter that affects the residual can receive a gradient along this path.

**Check the units.** Take the simple surface $s=A_4r^4$. For axial incidence $D_z=1$ and the transverse coordinates stay fixed, so $F_t=1$ and $F_{A_4}=-r^4$. For a ray at a height of 5 mm, increasing $A_4$ by $10^{-6}$ mm⁻³ shifts the intersection along the axis by $625\times10^{-6}$ mm, or 0.625 µm.

The implicit formula becomes unreliable if the solver has failed to converge or $F_t$ approaches zero. With multiple roots, check that the ray still hits the same branch. The experiment raises an error on invalid rays to prevent an artificial improvement from dropping difficult samples.

### Worked example · Fill in the 3×3 intersection Jacobian

At this same hit, $a=\nabla_H F=(-0.119097,-0.169589,1)^T$. Vary the starting point while holding direction and surface shape fixed. Combining $H=q+tD$ with $dt/dq=-a^T/(a^TD)$ gives

$$
J_q=\frac{\partial H}{\partial q}
=I-\frac{Da^T}{a^TD}
\approx\begin{bmatrix}
1.007155&0.010188&-0.060073\\
-0.004173&0.994057&0.035042\\
0.119242&0.169795&-0.001212
\end{bmatrix}.
$$

Row i corresponds to output coordinate i of the hit. Column j corresponds to input coordinate j of the origin. Start with the identity, then subtract $D_i a_j/0.996388878$ from each entry. Shifting the origin by 1 µm along x increases the z coordinate of the hit by about 0.119 µm. Moving the origin along the original ray gives $J_q D=0$ because the geometric line stays the same.

~~~pycon
>>> import torch
>>> from triplet import initial, prescription, intersect, residual
>>> face = prescription(initial())[0][0]
>>> q = face.new_tensor([4., 7., -10.])
>>> D = face.new_tensor([.06, -.035, 1.])
>>> D = D / D.norm()
>>> H, _ = intersect(q, D, face, True)
>>> _, normal = residual(H, face)
>>> Jq = torch.eye(3, dtype=q.dtype) - torch.outer(D, normal)/(normal @ D)
>>> actual = torch.autograd.functional.jacobian(lambda p: intersect(p, D, face, True)[0], q)
>>> torch.testing.assert_close(actual, Jq)
>>> print(round(Jq[2, 0].item(), 6), (Jq @ D).norm().item() < 1e-12)
0.119242 True

~~~

This matrix maps **input perturbations** to changes in the hit. The 6×6 matrices in Chapter 6 carry **ray states** to the next layer. Keep the two roles distinct.

## 3. How detach works in three steps

The `intersect` function in [triplet.py](../../triplet.py) reconnects first derivatives to the graph as follows. This excerpt uses variables supplied by the surrounding function.

~~~python
with torch.no_grad():
    t = newton(q, d, face, stats)
err, n = residual(q + t*d, face)
t = t - (err - err.detach()) / dot(n, d).detach()
~~~

1. Solve for the distance with gradient recording off. The iteration tensors can then be released before backpropagation.
2. Recompute the residual at the root. Hold t fixed and keep q, D and the surface coefficients differentiable.
3. The value of `err - err.detach()` is zero and its derivative equals that of err. Use the current value of $F_t$ as the denominator. The forward distance stays unchanged and the backward pass gives $-F_\theta/F_t$.

Finally, rebuild H and the unit normal using the corrected t. Returning the hit computed with recording off would lose the gradient due to its motion. This construction handles first derivatives. It does not generally give correct second derivatives.

### Check a root you can calculate by hand

Let $F=t^2-a$ and take the positive root at $a=9$. The expected derivative is $1/(2t)=1/6$.

~~~pycon
>>> import torch
>>> a = torch.tensor(9., dtype=torch.float64, requires_grad=True)
>>> with torch.no_grad():
...     t = a.sqrt()
>>> err = t.square() - a
>>> root = t - (err - err.detach()) / (2*t).detach()
>>> grad, = torch.autograd.grad(root, a)
>>> print(root.item(), round(grad.item(), 6))
3.0 0.166667

~~~

## 4. Check every variable in a triplet

Six surfaces each contribute a curvature, a conic constant and four even-order terms, giving 36 parameters. Two air gaps and a rear-vertex-to-detector distance bring the total to 39. The zero vector from `initial()` selects the starting prescription. The `prescription` function uses $p=p_0+s\tanh x$ for each physical parameter.

The gradient in dimensionless optimizer coordinates is therefore $dL/dx=(dL/dp)s(1-\tanh^2x)$. Near a bound the optimizer gradient can be small even when the physical sensitivity is large.

~~~pycon
>>> from optics import bundle
>>> from triplet import S, initial, loss, optimize
>>> torch.set_num_threads(1)
>>> rays = bundle(S, 5, 12, rotation=.11)
>>> x = initial().requires_grad_()
>>> stats = []
>>> a, = torch.autograd.grad(loss(x, rays, False, stats), x)
>>> b, = torch.autograd.grad(loss(x, rays, True), x)
>>> print(b.numel(), len(stats), min(stats) > 1)
39 6 True
>>> torch.testing.assert_close(a, b, rtol=1e-8, atol=1e-10)

~~~

Here `False` unrolls all Newton updates, while `True` uses implicit differentiation at the root. Both paths share a refraction formula. The list `stats` records the number of batch updates per surface.

Two implementations can agree through a shared error. Use an independent central difference to check the sign and magnitude for `x[2]`, the fourth-order variable of the first surface.

~~~pycon
>>> h = torch.zeros_like(x)
>>> h[2] = 1e-5
>>> with torch.no_grad():
...     fd = (loss(x+h, rays, False) - loss(x-h, rays, False)) / 2e-5
>>> torch.testing.assert_close(fd, b[2], atol=1e-7, rtol=2e-5)

~~~

We perturb the prescription parameter and keep the same sampled rays. The two perturbed evaluations serve only as a check and play no part in optimization.

### Worked example · Where do the 39 gradients go?

Reshape `x[:36]` into a 6 × 6 table. Each row represents a surface, with columns $c,k,a_4,a_6,a_8,a_{10}$. In the initial physical prescription the first row is $(0.025,-0.3,0.014,-0.006,0.002,-0.0005)$ and the second is $(-1/60,-0.3,-0.014,0.006,-0.002,0.0005)$. Fill the four remaining rows using the corresponding surface data.

This table stores parameters. It never multiplies a ray directly. Row 1, column 3 corresponds to `x[2]`. At the initial point a change of 0.001 optimizer units increases $a_4$ by about 0.00004 mm. For the skew ray above, $dt/da_4=v^2/F_t\approx0.430021$, so the intersection moves about 0.0172 µm along the ray. The full loss gradient also includes changes in the normal and downstream surfaces.

## 5. Run a small optimization

The experiment minimizes $L=100J+(f-f_0)^2$, where $J$ is the mean squared radius about a shared three-color centroid. The second term penalizes departure from the initial focal length. The chosen weights allow small changes in focal length. Experiment 01 instead enforces it exactly by solving for the rear curvature.

~~~pycon
>>> fitted, history = optimize(rays, implicit=True, iterations=4)
>>> print(bool(loss(fitted, rays, True) < loss(initial(), rays, True)))
True
>>> print(bool(torch.isfinite(fitted).all()))
True

~~~

Each call to `closure` in `optimize` clears the old gradients, traces the rays, evaluates the loss and calls `backward()`. The line search may call it repeatedly, so `history` includes trial points. The last trial may differ from the accepted design. Evaluate the returned `fitted` parameters.

[Experiment 03](../../reports/03-newton.md) uses 2,592 training rays, 30 optimization steps and 31,104 validation rays. Both methods achieve 43.72 µm. On the dense bundle, backward time drops from 170.91 ms to 82.09 ms, while forward time rises from 113.43 ms to 118.78 ms. Both paths solve for the root. The implicit path saves the cost of storing and differentiating through the iterations.

**Exercise** Why did the spherical experiment see no comparable speedup?

**Answer** A sphere has a closed-form intersection. Its original computation had no iterative history to store. Building local derivatives still costs time. Compare forward, backward and end-to-end optimization times when choosing a method.

[Previous](03-surfaces.md) · [Timing and gradient checks](../../run_triplet.py) · [Contents](README.md)
[Next · Free space and apertures →](05-apertures.md)
