[Contents](README.md) / 03　·　[中文](../zh-CN/03-surfaces.md) | **English**

# Beyond the paraxial approximation · When do we need a surface intersection?

**Do we already know where the optical element acts?** A ray gives us a starting point and direction. We still have to find where it hits the lens. A complex field sampled at the element plane already gives amplitude and phase at every grid point. The two representations call for different calculations.

## 1. Three representations of the same light

| Forward model | Input state | Where the element acts | What remains to compute |
|---|---|---|---|
| Paraxial thin lens | Height and reduced angle at a reference plane | Nominal lens plane | Multiply by the matrix, neglecting surface sag |
| Thick lens in geometric optics | Spatial ray $P,D$ | Actual point of incidence | Find the hit, then evaluate the local normal |
| Thin planar phase element | Complex amplitude $U(x,y)$ in the same plane | Grid point $(x,y)$ | Multiply by the complex transmittance pointwise, then propagate |

Consider an axial ray at a height of 5 mm. A sphere has its vertex at z = 0 and a radius of 50 mm. The ray crosses the vertex plane at z = 0 and reaches the sphere at

$$
z=50-\sqrt{50^2-5^2}\approx0.250628\ \mathrm{mm}.
$$

Applying refraction at the vertex plane puts it about 251 µm too early. At oblique incidence, the height changes as well, shifting the local normal. Modeling the sphere requires locating the hit. A closed-form calculation or equivalent mapping may suffice, and some surfaces need a numerical solve.

### Intersection, linearity and differentiability are separate questions

- **Intersection** depends on the state and the geometry. Even a plane requires a propagation distance when a ray starts at an arbitrary point.
- **Linearity** depends on the variable. The thin-element relation $U_{out}=U_{in}\exp(i\phi)$ is linear in the complex amplitude $U_{in}$ for fixed phase. It is generally nonlinear in the design phase $\phi$. Both cases allow pointwise evaluation.
- **Differentiability** asks whether a derivative describes the local response to a small input change. A known intersection can sit at a clipping edge. A binary mask can also have nondifferentiable parameters even when no geometric intersection is needed.

A planar field model still needs propagation between planes. To resolve curved boundaries, thickness or multiple scattering, choose a model that represents those effects. A single phase map cannot generally represent an arbitrary thick lens.

## 2. Where does the ray meet the surface?

Starting at $P$ with unit direction $D$, a ray travels a geometric distance $t$ to $P+tD$. For a given t this is a block matrix operation.

$$
\begin{bmatrix}P'\\D'\end{bmatrix}
=\begin{bmatrix}I&tI\\0&I\end{bmatrix}\begin{bmatrix}P\\D\end{bmatrix}.
$$

Require the endpoint to lie on the specified surface. For the plane $z=z_s$, use $t=(z_s-P_z)/D_z$ with $D_z\ne0$ and a forward hit. For a general surface, solve $F(P+tD)=0$. If several roots exist, select the correct branch and check the aperture. A sphere gives a quadratic equation. [Chapter 4](04-newton.md) treats higher-order aspheres.

## 3. Build a matrix from the local normal

Let $N$ be the unit normal pointing into the outgoing medium. The projection of D onto the normal is $(N^TD)N$. The outer product $NN^T$ is a 3 × 3 matrix, so projection onto the tangent plane gives

$$
P_T=I-NN^T,\qquad P_TD=D-N(N^TD).
$$

**Reflection** preserves the tangential component and reverses the normal component, giving $D_r=(I-2NN^T)D$. Reversing the normal leaves this reflection matrix unchanged.

**Refraction** uses the fact that the tangential component of a unit direction has magnitude equal to the sine of the angle of incidence. Scale it by Snell's law and restore the normal component on the outgoing side.

$$
V=\frac{n_1}{n_2}P_TD,\qquad W=N\sqrt{1-V^TV},\qquad D'=V+W.
$$

When $V^TV>1$, total internal reflection occurs. At equality the refracted ray is tangent and the derivative of the square root is singular. The current experiment rejects both cases for the transmitted path.

### Worked example · Reflection and refraction at the same aspheric hit

Use the first hit from [Chapter 6](06-skew-ray.md). The incident direction is $(0.059856,-0.034916,0.997596)^T$ and the local normal is $(-0.116620,-0.166061,0.979195)^T$. Fill in $P_T$ with $1-N_i^2$ on the diagonal and $-N_iN_j$ elsewhere.

$$
P_T\approx\begin{bmatrix}
0.986400&-0.019366&0.114193\\
-0.019366&0.972424&0.162606\\
0.114193&0.162606&0.041176
\end{bmatrix}.
$$

Dot the first row with D to get the x component of the tangential projection. The upper-right entry is positive because $N_x$ and $N_z$ have opposite signs. With $\eta=1/1.51679844$, we obtain $V=(0.114476,0.083797,0.027845)^T$ and $W=(-0.115394,-0.164316,0.968908)^T$. Their sum gives the transmitted direction in glass.

To trace the reflected branch at this same hit, use $2P_T-I$. Fill the diagonal with $1-2N_i^2$ and the other entries with $-2N_iN_j$.

$$
R_{\rm refl}\approx
\begin{bmatrix}
0.972800&-0.038732&0.228387\\
-0.038732&0.944848&0.325212\\
0.228387&0.325212&-0.917647
\end{bmatrix},\qquad
R_{\rm refl}D\approx
\begin{bmatrix}0.287418\\0.289122\\-0.913126\end{bmatrix}.
$$

The negative z component sends the reflected ray back toward the incident side. This example computes only its direction. Experiment 03 follows the transmitted branch and assigns no power to a reflected ray.

### Try it · Air to glass at 30° incidence

~~~pycon
>>> import torch
>>> from nonlinear import components
>>> N = torch.tensor([0., 0., 1.], dtype=torch.float64)
>>> D = N.new_tensor([0., .5, 3**.5/2])
>>> PT, V, W = components(N, D, 1/1.5)
>>> print(PT.diag().tolist())
[1.0, 1.0, 0.0]
>>> print([round(v, 6) for v in (V + W).tolist()])
[0.0, 0.333333, 0.942809]
>>> torch.testing.assert_close(PT @ D, D - N * (N @ D))
>>> torch.testing.assert_close((V + W).norm(), N.new_tensor(1.))

~~~

The tangential magnitude falls from 0.5 to 1/3, giving a refracted angle of about 19.47°. Each ray on a curved surface has its own N. An explicit matrix helps us see the structure, while the dot product gives an equivalent implementation. [Experiment 02](../../reports/02-matrix.md) compares their cost.

## 4. How does the intersection send gradients to the previous surface?

Move the origin to the sphere's vertex and write $H=q+tD$. The surface equation and normal become

$$
F=c(H^TH)-2H_z=0,\qquad N=e_z-cH.
$$

Curvature affects refraction along two paths. It moves the hit and also enters the normal explicitly. Start with the hit alone. Differentiating F gives

$$
N^T\delta H=\tfrac12(H^TH)\delta c,\qquad
\delta H=\delta q+t\delta D+D\delta t.
$$

Substitute and solve for $\delta t$, then insert the result into $\delta L=G^T\delta H$, where $G$ is the gradient arriving at the hit. Collect the coefficients of the three inputs and set $\alpha=(G^TD)/(N^TD)$.

$$
G_q=G-\alpha N,\quad G_D=tG_q,\quad G_c=\tfrac12\alpha H^TH.
$$

These three terms appear in `SphereHit.backward` in [nonlinear.py](../../nonlinear.py). The code evaluates $N=e_z-cH$ outside the intersection function, so PyTorch also accumulates the normal's explicit contribution to the curvature gradient.

**Exercise** If we replace the R = 50 mm sphere with a plane, do we need Newton iterations? What if the ray already starts in the plane?

**Answer** For a plane, solve for t directly. If the ray starts in the plane and crosses it transversely, t = 0 and the interface can act immediately. A ray lying in the plane has no unique crossing.

[Previous](02-backward.md) · [Next · Differentiating at the intersection →](04-newton.md)
