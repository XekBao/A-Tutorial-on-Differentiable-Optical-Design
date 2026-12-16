[Contents](README.md) / 05　·　[中文](../zh-CN/05-apertures.md) | **English**

# Free space and apertures · How far does a ray travel, and which rays pass?

Light exits a lens and travels through air toward a circular opening. First propagate to the aperture plane, then test whether the ray passes. Finally evaluate imaging and throughput at the detector.

This chapter is a separate teaching example. Experiments 01–03 raise an error on clipping and do not implement the soft aperture introduced here.

## 1. Where is the large free-space matrix in the code?

Given a geometric distance t along the ray, the state in a homogeneous medium obeys

$$
\begin{bmatrix}P'\\D'\end{bmatrix}
=\begin{bmatrix}I_3&tI_3\\0&I_3\end{bmatrix}
\begin{bmatrix}P\\D\end{bmatrix}
=\begin{bmatrix}P+tD\\D\end{bmatrix}.
$$

Updating the position alone gives the same result. For a parallel plane an axial distance d away and a unit ray direction, $t=d/D_z$. Only an axial ray has $t=d$. A ray inclined at 30° travels about 11.547 mm to reach a plane 10 mm ahead.

~~~pycon
>>> import torch
>>> P = torch.zeros(3, dtype=torch.float64)
>>> D = P.new_tensor([0., .5, 3**.5/2])
>>> d = P.new_tensor(10., requires_grad=True)
>>> t = d / D[2]
>>> I = torch.eye(3, dtype=P.dtype)
>>> M = torch.cat([torch.cat([I, t*I], 1), torch.cat([0*I, I], 1)], 0)
>>> state = M @ torch.cat([P, D])
>>> torch.testing.assert_close(state[:3], P+t*D)
>>> print(round(t.item(), 3), round(state[1].item(), 3))
11.547 5.774
>>> print(round(torch.autograd.grad(state[1], d)[0].item(), 6))
0.57735

~~~

The last number is $\partial y'/\partial d=D_y/D_z=\tan30^\circ$. Move the aperture 1 mm farther downstream and the ray height there increases by about 0.577 mm. This derivative uses no small-angle approximation.

### Which ray state admits one shared propagation matrix?

For two planes perpendicular to z, choose the slope $p=D_y/D_z$. In a homogeneous medium,

$$
\begin{bmatrix}y'\\p'\end{bmatrix}
=\begin{bmatrix}1&d\\0&1\end{bmatrix}
\begin{bmatrix}y\\p\end{bmatrix}.
$$

**This two-dimensional linear propagation is exact** for every ray that crosses both planes in the forward direction. It uses the true slope in place of the reduced angle from Chapter 1. On a curved surface the axial hit coordinate can differ across rays. Switching to slope still leaves curved-surface refraction dependent on the ray.

In [triplet.py](../../triplet.py), `q = h - distance*axis` moves the coordinate origin to the next vertex. Propagation takes place in `q + t*d` at the next intersection. The code variable `d` denotes the direction vector D in the equations. Adding a separate propagation over the same spacing would count it twice.

## 2. What if we propagate a complex field?

In scalar wave optics a monochromatic field on a plane can be stored as a long column of complex numbers. Propagation between planes in a homogeneous medium is a linear operator. For the angular spectrum method, take the forward phase convention $e^{ik_zd}$.

$$
U_d=\mathcal F^{-1}\!\left[H_d\,\mathcal F(U_0)\right],
\quad H_d=\exp(i k_z d),\quad
k_z=\sqrt{(2\pi n/\lambda_0)^2-k_x^2-k_y^2}.
$$

Here $\lambda_0$ is the vacuum wavelength and $k_x,k_y$ are transverse angular spatial frequencies. For evanescent components choose the root that decays forward. The discrete operator is $F^{-1}\operatorname{diag}(H_d)F$. A typical implementation uses an FFT, a pointwise multiplication and an inverse FFT. The derivative of the phase factor with respect to distance is $ik_zH_d$. Propagation mixes field values across positions, and sampling pitch and window size affect the result. The current experiments use geometric ray tracing. This field calculation illustrates a different model.

### Worked example · A complex propagation matrix for air

Use a wavelength of 0.5 µm, air index 1 and a propagation distance of 1 µm. For a hand calculation, take two transverse samples in a period of 1 µm. The Fourier frequencies are 0 and −1 cycles/µm. The longitudinal wave numbers are $4\pi$ and $2\pi\sqrt3$ rad/µm. Write $h=\exp(i2\pi\sqrt3)$.

$$
F=\begin{bmatrix}1&1\\1&-1\end{bmatrix},\quad
H=\begin{bmatrix}1&0\\0&h\end{bmatrix},\quad
A=F^{-1}HF=\frac12\begin{bmatrix}1+h&1-h\\1-h&1+h\end{bmatrix}.
$$

The first row of F sums the two samples and the second takes their difference. Each diagonal entry of H applies the phase accumulated by one spatial frequency. Off-diagonal zeros mean the two frequencies propagate independently in a homogeneous medium. The first column of A is the output for input field $(1,0)^T$.

~~~pycon
>>> import math
>>> F = torch.tensor([[1., 1.], [1., -1.]], dtype=torch.complex128)
>>> H = torch.diag(torch.exp(1j * torch.tensor([4*math.pi, 2*math.pi*math.sqrt(3)], dtype=torch.float64)))
>>> A = F.conj().T @ H @ F / 2
>>> print([round(v, 4) for v in A[:, 0].abs().square().tolist()])
[0.4437, 0.5563]
>>> torch.testing.assert_close(A.conj().T @ A, torch.eye(2, dtype=A.dtype))

~~~

The total intensity remains 1 across the two samples. The field that initially illuminated one point has spread. This two-sample periodic example checks the phases and matrix entries. It cannot predict the diffraction spot of a real lens.

## 3. Where did the hard-aperture gradient go?

Return to Section 1. A circular aperture of radius 5.5 mm blocks the ray at a radial distance of 5.774 mm. Moving the aperture 1 mm toward the source lets it pass. Ray height varies continuously with distance, while transmission changes abruptly.

Let $r_i$ be the sampled ray's radial distance at an opening of radius a. The hard transmission weight is $w_i=\mathbf 1[r_i\le a]$. For finitely many fixed samples, this weight is locally constant away from the edge and discontinuous at the edge. A PyTorch Boolean comparison creates no gradient path to a. Transmitted ray positions remain differentiable, but the change in the set of transmitted rays is missing.

A continuous bundle can have smooth throughput. A uniform circular beam of radius b passing through a concentric aperture with $0<a<b$ has throughput $a^2/b^2$ and derivative $2a/b^2$. A single binary ray test cannot directly yield that area derivative.

## 4. Why can optimizing spot size alone encourage clipping?

Take three rays of equal power. Two land near the image center and the third lands farther away. Blocking the third shrinks the RMS radius but costs a third of the power.

~~~pycon
>>> r = P.new_tensor([1., 3., 5.])
>>> y = P.new_tensor([-.1, .1, 1.])
>>> def measure(w):
...     center = (w*y).sum()/w.sum()
...     mse = (w*(y-center).square()).sum()/w.sum()
...     return mse, w.mean()
>>> for radius in (6., 4.):
...     mse, throughput = measure((r <= radius).double())
...     print(round(mse.sqrt().item(), 3), round(throughput.item(), 3))
0.478 1.0
0.1 0.667

~~~

This assumes equal launch weights and at least one transmitted ray. In a real system normalize by incident power and pupil sampling weights, then report throughput by field and wavelength. Full blockage leaves no measurable spot. Reporting zero error would reward it.

## 5. How can we handle clipping during optimization?

For an unobstructed bundle, use each ray's signed clearance $a-r_i$ as a constraint. If vignetting is permitted, approximate the hard edge with a smooth transmission weight during optimization.

$$
w_i=\sigma((a-r_i)/\epsilon),\qquad
\frac{\partial w_i}{\partial a}=\frac{w_i(1-w_i)}{\epsilon}.
$$

The smoothing width $\epsilon$ has the same units as the radius. Smaller values concentrate the change near the edge and require denser sampling there. The example uses a 90% minimum throughput and an illustrative penalty weight.

~~~pycon
>>> a = P.new_tensor(5., requires_grad=True)
>>> w = torch.sigmoid((a-r)/.2)
>>> mse, throughput = measure(w)
>>> penalty = 10 * torch.relu(.9-throughput).square()
>>> spot_grad, = torch.autograd.grad(mse, a, retain_graph=True)
>>> total_grad, = torch.autograd.grad(mse + penalty, a)
>>> print(spot_grad.item() > 0, total_grad.item() < 0)
True True

~~~

The first gradient is positive, so minimizing spot size alone shrinks the opening. Adding a throughput penalty makes the total gradient negative at this point and reverses the update. A penalty cannot guarantee a hard requirement. Restore the hard aperture and retest both RMS and throughput on a denser, independently positioned sample. Diagnose missed intersections, total internal reflection and solver failures separately from clipping.

### Fill the soft-edge matrix for the same rays

In the example above, $a=5$ mm and $\epsilon=0.2$ mm. The three sigmoid inputs are 20, 10 and 0. For unit incident power per ray we get

$$
M_\epsilon\approx\begin{bmatrix}
1.000000&0&0\\0&0.999955&0\\0&0&0.500000
\end{bmatrix},\quad
\frac{\partial M_\epsilon}{\partial a}\approx\begin{bmatrix}
0&0&0\\0&0.000227&0\\0&0&1.250000
\end{bmatrix}\ \mathrm{mm}^{-1}.
$$

Both matrices index rays by row and column. The third ray lies on the edge, with weight 0.5 and maximum sensitivity. The first ray lies far enough inside that its derivative rounds to zero at six decimals. A binary model follows its edge convention. [Chapter 7](07-aperture-mask.md) illustrates this construction for an asymmetric opening.

**Exercise** A uniform circular beam of radius b = 10 mm passes through a concentric aperture of radius a = 5 mm. How much does throughput change if the aperture radius grows by 0.1 mm?

**Answer** Throughput increases from 25% to 26.01%, a gain of 1.01 percentage points. The local derivative predicts 1 percentage point. Use this case to check discrete sampling and the soft-edge width.

[Previous](04-newton.md) · [Next · Two tenth-order aspheres and five 6×6 matrices →](06-skew-ray.md)
