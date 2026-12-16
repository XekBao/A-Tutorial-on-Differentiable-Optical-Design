[Contents](README.md) / 01　·　[中文](../zh-CN/01-rays.md) | **English**

# Tracing a ray with matrices

**Where does the ray land?** A ray parallel to the optical axis strikes a refracting surface of radius 50 mm at a height of 2 mm. It enters a medium of index 1.5. A detector sits in that medium, 120 mm from the vertex.

First we'll find the paraxial image height. In the next chapter we'll move the ray toward the axis.

## 1. Choose a ray state

In the meridional plane, height $y$ and inclination $\theta$ specify a line at a given reference plane. We'll use the reduced angle $u=n\theta$ as the second coordinate. This lets us include both refractive indices in one equation.

$$
X=\begin{bmatrix}y\\u\end{bmatrix}
$$

Light travels to the right along z. Height increases upward. A downward ray has negative $u$. To build a matrix, ask which inputs determine the output height, then which determine the output angle. The answers give the two rows.

## 2. Propagation changes only the height

Over an axial distance $d$, the exact change in height is $d\tan\theta$. For small angles, use $\theta$ in place of $\tan\theta$ and substitute $\theta=u/n$.

$$
\begin{aligned}
y' &= 1\cdot y+(d/n)\cdot u\\
u' &= 0\cdot y+1\cdot u
\end{aligned}
\qquad\Longrightarrow\qquad
T=\begin{bmatrix}1&d/n\\0&1\end{bmatrix}
$$

Check the units. The factor $d/n$ has units of length, so multiplying it by the reduced angle gives a height change. Here $d/n=120/1.5=80$ mm.

### Worked example · Propagation through glass

Take the initial N-BK7 singlet from [Experiment 01](../../reports/01-singlet.md). At the d line, $n=1.51679844$. The center thickness is 5 mm. Use $(5,-0.05742205)^T$ for the state just inside the glass. We'll derive it in the next section.

$$
T_g=\begin{bmatrix}1&5/1.51679844\\0&1\end{bmatrix}
=\begin{bmatrix}1&3.296417\\0&1\end{bmatrix},\quad
T_g\begin{bmatrix}5\\-0.05742205\end{bmatrix}
\approx\begin{bmatrix}4.810713\\-0.05742205\end{bmatrix}.
$$

The first column gives the effect of increasing the initial height by 1 mm. The second shows that each unit increase in reduced angle adds 3.296417 mm to the output height and leaves the angle unchanged during propagation. Our ray drops 0.189287 mm inside the glass.

## 3. Paraxial refraction changes only the reduced angle

The curvature is $c=1/R$. Above the axis on a surface of positive curvature, the normal pointing into the outgoing medium tilts downward by a signed angle $\alpha\simeq-cy$. Snell's law measures angles from this normal, so its paraxial form is

$$
n_1(\theta_1-\alpha)=n_2(\theta_2-\alpha).
$$

Rearranging gives $u_2=u_1-(n_2-n_1)cy$. The vertex-plane approximation keeps the ray height fixed across the interface.

$$
R_s=\begin{bmatrix}1&0\\-(n_2-n_1)c&1\end{bmatrix}
$$

In our opening example, $c=0.02$ mm⁻¹ and the lower-left entry is $-0.01$ mm⁻¹. If an initially parallel ray above the axis bends upward here, check the normal and the sign of the curvature.

### Worked example · Why do the two surfaces have identical matrices?

The same singlet has radii +45 and −45 mm. Light enters glass at the front and returns to air at the rear. Substitute the indices in propagation order and keep the signs of the radii.

$$
(R_1)_{21}=-\frac{1.51679844-1}{45},\qquad
(R_2)_{21}=-\frac{1-1.51679844}{-45}.
$$

Both entries equal −0.01148441 mm⁻¹. A parallel ray arrives at a height of 5 mm. The front surface gives it a negative reduced angle.

$$
R_1X_0=\begin{bmatrix}1&0\\-0.01148441&1\end{bmatrix}
\begin{bmatrix}5\\0\end{bmatrix}
=\begin{bmatrix}5\\-0.05742205\end{bmatrix}.
$$

The first row preserves height. In the second row, the first entry determines the bend and the second carries over the incoming inclination. The two surfaces have identical matrices, but the second receives a different height and direction.

## 4. Refract first, then propagate

$$
\underbrace{\begin{bmatrix}2\\0\end{bmatrix}}_{\text{incident}}
\;\xrightarrow{R_s}\;
\underbrace{\begin{bmatrix}2\\-0.02\end{bmatrix}}_{\text{refracted}}
\;\xrightarrow{T}\;
\underbrace{\begin{bmatrix}0.4\\-0.02\end{bmatrix}}_{\text{detector}}
$$

The ray lands **0.4 mm above the optical axis**. The whole calculation is $X_2=T R_s X_0$. With column vectors, the first element encountered sits on the right, next to the input.

~~~pycon
>>> import torch
>>> X = torch.tensor([2., 0.], dtype=torch.float64)
>>> R = X.new_tensor([[1., 0.], [-.01, 1.]])
>>> T = X.new_tensor([[1., 80.], [0., 1.]])
>>> print([round(v, 5) for v in (T @ R @ X).tolist()])
[0.4, -0.02]
>>> print([round(v, 5) for v in (R @ T @ X).tolist()])
[2.0, -0.02]

~~~

The second calculation deliberately reverses the order. The parallel ray first propagates at constant height. Refraction at the detector comes too late to change the image height. The order of multiplication defines the optical path.

## 5. From one ray to 2,592

The exact tracer stores positions and directions separately. `P[..., 2]` extracts all z coordinates. `P[..., 2:]` retains a length-one axis for broadcasting.

~~~pycon
>>> from optics import Setup, bundle
>>> from paraxial import propagate
>>> s = Setup()
>>> P, D = bundle(s, 12, 24)
>>> print(tuple(P.shape), tuple(D.shape))
(3, 1, 288, 3) (3, 1, 288, 3)
>>> c = P.new_tensor(1/45)
>>> Q = propagate(s, (P, D), c, P.new_tensor(41.))
>>> print(tuple(Q.shape))
(3, 3, 288, 2)

~~~

We've switched to the biconvex singlet from Experiment 01. The first axis indexes fields. The third contains 12 equal-area rings × 24 azimuths. At launch the three wavelengths share the same geometry, so the second axis has length 1. The wavelength-dependent refraction matrices broadcast this axis to length 3. Each ray returns image coordinates $(x,y)$.

In `propagate` in [paraxial.py](../../paraxial.py), the final two axes of the state are 2 × 2. The first indexes height and reduced angle. The second indexes the two transverse directions. A single left multiplication handles x and y together.

### Worked example · Check all four intermediate states

Use the best-focus reference gap of 40.833322 mm from Experiment 01. We've worked through the first two layers. Now apply the last two.

$$
X_3=\begin{bmatrix}1&0\\-0.01148441&1\end{bmatrix}
\begin{bmatrix}4.810713\\-0.05742205\end{bmatrix}
\approx\begin{bmatrix}4.810713\\-0.11267025\end{bmatrix},
\quad
X_4=\begin{bmatrix}1&40.833322\\0&1\end{bmatrix}X_3
\approx\begin{bmatrix}0.210013\\-0.11267025\end{bmatrix}.
$$

~~~pycon
>>> from paraxial import layers
>>> state = P.new_tensor([5., 0.])
>>> for m in layers(s, c, P.new_tensor(40.8333218046367)):
...     state = m[1] @ state
...     print([round(v, 6) for v in state.tolist()])
[5.0, -0.057422]
[4.810713, -0.057422]
[4.810713, -0.11267]
[0.210013, -0.11267]

~~~

`m[1]` selects the second wavelength. The paraxial image height of this ray is 0.210013 mm. To obtain the reported RMS radius, subtract the centroid and compute the root mean square over the full bundle.

**Exercise** Where should the detector go to intercept the ray at the axis if the refracting surface stays fixed?

**Answer** Solving $0=2+(d/1.5)(-0.02)$ gives $d=150$ mm. To keep the detector at 120 mm, change the curvature. We'll do that by hand in the next chapter.

[Ray generation](../../optics.py) · [Next · From image height to curvature →](02-backward.md)
