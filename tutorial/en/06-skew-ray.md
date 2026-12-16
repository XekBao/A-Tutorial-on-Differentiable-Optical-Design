[Contents](README.md) / 06　·　[中文](../zh-CN/06-skew-ray.md) | **English**

# Two tenth-order aspheres and five 6×6 matrices

**A three-dimensional skew ray crosses a lens with two aspheric surfaces. What goes into the five matrices?** We'll derive each entry and multiply the matrices in PyTorch. The final check is a detector hit at **(2.691166, −1.827625, 50) mm**.

## 1. Define the prescription and the ray

Keep only the first N-BK7 lens of the initial prescription in [Experiment 03](../../reports/03-newton.md). At 587.6 nm the refractive index relative to air is 1.5167984379050088. Both surfaces have a semi-diameter of 14 mm. Place a detector at z = 50 mm to observe the exit ray, without assuming best focus there.

| Parameter | Front | Rear |
|---|---:|---:|
| Vertex z / mm | 0 | 6 |
| Radius R / mm | 40 | −60 |
| Conic constant K | −0.3 | −0.3 |
| A₄ / mm⁻³ | 1.4 × 10⁻⁶ | −1.4 × 10⁻⁶ |
| A₆ / mm⁻⁵ | −6 × 10⁻⁹ | 6 × 10⁻⁹ |
| A₈ / mm⁻⁷ | 2 × 10⁻¹¹ | −2 × 10⁻¹¹ |
| A₁₀ / mm⁻⁹ | −5 × 10⁻¹⁴ | 5 × 10⁻¹⁴ |

The table uses conventional power-series coefficients. [triplet.py](../../triplet.py) normalizes the radius by 10 mm and stores $a_j=10^j A_j$ with lengths expressed in mm. The example reads the prescription directly to avoid converting twice.

Stack the global position and unit direction in a column $X=(x,y,z,D_x,D_y,D_z)^T$. Choose $P_0=(4,7,-10)^T$ mm and normalize $(0.06,-0.035,1)^T$. Since $xD_y-yD_x\ne0$, the ray and optical axis are skew.

$$
X_0\approx(4,7,-10,\ 0.059856,-0.034916,0.997596)^T
$$

Read from right to left. The first matrix applied is $T_1$.

$$
X_5=T_3 R_2 T_2 R_1 T_1 X_0
$$

Propagation updates only position. Refraction updates only direction. The tables show six decimal places, while the calculation uses unrounded double-precision values.

### Read the six rows and columns

| Row or column | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Input columns | x | y | z | $D_x$ | $D_y$ | $D_z$ |
| Output rows | x′ | y′ | z′ | $D'_x$ | $D'_y$ | $D'_z$ |

Read across a row for an output and down a column to follow one input. For example, $T_{14}$ multiplies the incident x direction by the distance to update x. The entry $R_{46}$ converts part of the incident z direction into the outgoing x direction. In Section 3, $B_{13}$ occupies entry (4,6) of $R$.

$$
T=\begin{bmatrix}I_3&tI_3\\0&I_3\end{bmatrix},\qquad
R=\begin{bmatrix}I_3&0\\0&B\end{bmatrix}.
$$

Each block is 3 × 3. The upper left preserves position, the upper right maps direction into displacement and the lower right updates direction. The refraction matrix has a zero lower-left block, yet position still changes B through the local normal. Those zeros tell us nothing about the derivative of direction with respect to hit position.

## 2. First air gap · Find T₁

Set $s=x^2+y^2$ and $c=1/R$. The sag relative to the current vertex is

$$
Z(s)=\frac{cs}{1+\sqrt{1-(1+K)c^2s}}+
A_4s^2+A_6s^3+A_8s^4+A_{10}s^5.
$$

Substitute $P+tD$ into the surface with vertex coordinate $z_v$. As in [Chapter 4](04-newton.md), solve for the valid forward root.

$$
F(t)=P_z+tD_z-z_v-Z\big((P_x+tD_x)^2+(P_y+tD_y)^2\big)=0.
$$

We obtain $t_1=10.854878$ mm. Since $x'=x+tD_x$, put t in row 1, column 4. Repeat for y and z, leaving the remaining entries as in the identity.

$$
T_1=\begin{bmatrix}
1&0&0&10.854878&0&0\\
0&1&0&0&10.854878&0\\
0&0&1&0&0&10.854878\\
0&0&0&1&0&0\\
0&0&0&0&1&0\\
0&0&0&0&0&1
\end{bmatrix}
$$

The first three entries of $X_1=T_1X_0$ give the front hit at $(4.649727,6.620993,0.828785)$ mm. The last three still hold the incident direction.

## 3. Front refraction · Derive the nine entries of the direction block in R₁

**Start with the surface normal.** Set $g=2\,dZ/ds$ and differentiate the sag term by term.

$$
g=\frac{c}{\sqrt{1-(1+K)c^2s}}+
4A_4s+6A_6s^2+8A_8s^3+10A_{10}s^4.
$$

Since $\partial Z/\partial x=gx$ and $\partial Z/\partial y=gy$, the unit normal pointing into the outgoing medium is

$$
N=\frac{(-gx,-gy,1)^T}{\sqrt{1+g^2s}}.
$$

At the front hit, $s=65.457504$ mm², $g=0.025613856$ mm⁻¹ and $N_1=(-0.116620,-0.166061,0.979195)^T$.

**Use Snell's law to set the tangential and normal coefficients.** Take $\eta=n_{in}/n_{out}$, $C_i=N^TD>0$ and $C_t=\sqrt{1-\eta^2(1-C_i^2)}$. Scale the tangential component by $\eta$. The transmitted normal component has magnitude $C_t$.

$$
D'=\eta(D-C_iN)+C_tN
=\left[\eta I_3+\left(\frac{C_t}{C_i}-\eta\right)NN^T\right]D.
$$

The last step uses $NN^TD=C_iN$. Define $\beta=C_t/C_i-\eta$. For each entry in the lower-right 3×3 block B, multiply the two corresponding normal components by $\beta$, then add $\eta$ only on the diagonal.

$$
B=\begin{bmatrix}
\eta+\beta N_x^2&\beta N_xN_y&\beta N_xN_z\\
\beta N_yN_x&\eta+\beta N_y^2&\beta N_yN_z\\
\beta N_zN_x&\beta N_zN_y&\eta+\beta N_z^2
\end{bmatrix}
$$

At the front, $\eta=0.65928338$, $C_i=0.97565940$ and $C_t=0.98949382$, giving $\beta=0.35489617$. For example, $B_{11}=0.664110$ and $B_{13}=-0.040527$. The position stays fixed, so put an identity matrix in the upper left.

$$
R_1=\begin{bmatrix}
1&0&0&0&0&0\\
0&1&0&0&0&0\\
0&0&1&0&0&0\\
0&0&0&0.664110&0.006873&-0.040527\\
0&0&0&0.006873&0.669070&-0.057708\\
0&0&0&-0.040527&-0.057708&0.999566
\end{bmatrix}
$$

The direction in $X_2=R_1X_1$ becomes $(-0.000919,-0.080519,0.996753)^T$. The x coordinate was increasing and now changes very little.

## 4. Propagation in glass T₂ and rear refraction R₂

Use the new direction to find the second hit. The local starting point is $P_1-(0,0,6)^T$. Substituting the rear coefficients gives $t_2=4.676094$ mm. The 6 mm center thickness measures the axial distance between vertices. The propagation matrix needs the actual distance along this ray.

$$
T_2=\begin{bmatrix}
1&0&0&4.676094&0&0\\
0&1&0&0&4.676094&0\\
0&0&1&0&0&4.676094\\
0&0&0&1&0&0\\
0&0&0&0&1&0\\
0&0&0&0&0&1
\end{bmatrix}
$$

The global hit in $X_3=T_2X_2$ is $(4.645432,6.244477,5.489694)$ mm. Here $g=-0.017001645$ mm⁻¹ and $N_2=(0.078298,0.105249,0.991359)^T$. From glass into air we have $\eta=1.51679844$, $C_i=0.97959293$ and $C_t=0.95239590$. Substitute these into the same formula for B.

$$
R_2=\begin{bmatrix}
1&0&0&0&0&0\\
0&1&0&0&0&0\\
0&0&1&0&0&0\\
0&0&0&1.513460&-0.004488&-0.042269\\
0&0&0&-0.004488&1.510766&-0.056819\\
0&0&0&-0.042269&-0.056819&0.981607
\end{bmatrix}
$$

The direction in $X_4=R_2X_3$ is $(-0.043161,-0.178277,0.983033)^T$. Some entries of B exceed 1, but the output for this incident direction still has unit length.

## 5. Propagation to the detector T₃

The planar intersection gives $t_3=(50-P_{4,z})/D_{4,z}=45.278531$ mm directly.

$$
T_3=\begin{bmatrix}
1&0&0&45.278531&0&0\\
0&1&0&0&45.278531&0\\
0&0&1&0&0&45.278531\\
0&0&0&1&0&0\\
0&0&0&0&1&0\\
0&0&0&0&0&1
\end{bmatrix}
$$

$$
X_5=T_3X_4\approx(2.691166,-1.827625,50,\ -0.043161,-0.178277,0.983033)^T.
$$

## 6. Reproduce each layer in PyTorch

Call the implicit intersection routine from Experiment 03. Build each new matrix from the preceding state. Check the result against vector propagation and the tangent projection from [Chapter 3](03-surfaces.md) at every step. Accumulate positions in global coordinates.

~~~pycon
>>> import torch
>>> from triplet import S, initial, prescription, intersect
>>> x = initial().requires_grad_()
>>> faces, _ = prescription(x)
>>> I = torch.eye(3, dtype=x.dtype)
>>> O = torch.zeros_like(I)
>>> def T(t):
...     return torch.cat([torch.cat([I, t*I], 1), torch.cat([O, I], 1)], 0)
>>> def interface(X, face, z, eta):
...     P, D = X[:3], X[3:]
...     vertex = X.new_tensor([0., 0., z])
...     H, N = intersect(P-vertex, D, face, implicit=True)
...     t = (H+vertex-P) @ D
...     A = T(t)
...     incoming = A @ X
...     torch.testing.assert_close(incoming[:3], H+vertex)
...     ci = N @ D
...     k = 1 - eta**2 * (1-ci**2)
...     if ci <= 1e-8 or k <= 0:
...         raise ValueError("Grazing incidence, critical angle or total internal reflection")
...     B = eta*I + (k.sqrt()/ci-eta)*torch.outer(N, N)
...     R = torch.block_diag(I, B)
...     outgoing = R @ incoming
...     V = eta*(D-ci*N)
...     torch.testing.assert_close(outgoing[3:], V+(1-V@V).sqrt()*N)
...     return A, R, outgoing
>>> D = x.new_tensor([.06, -.035, 1.])
>>> X0 = torch.cat([x.new_tensor([4., 7., -10.]), D/D.norm()])
>>> n = S.indices[1]
>>> T1, R1, X2 = interface(X0, faces[0], 0., 1/n)
>>> T2, R2, X4 = interface(X2, faces[1], 6., n)
>>> T3 = T((50-X4[2])/X4[5])
>>> X5 = T3 @ R2 @ T2 @ R1 @ T1 @ X0
>>> torch.testing.assert_close(X5, T3 @ X4)
>>> print([round(a, 6) for a in X5.tolist()])
[2.691166, -1.827625, 50.0, -0.043161, -0.178277, 0.983033]
>>> print([round(A[0, 3].item(), 6) for A in (T1, T2, T3)])
[10.854878, 4.676094, 45.278531]

~~~

**These five matrices apply to this ray and prescription.** Recompute t, N and the angle of incidence for the next ray. The derivative of $B(D)D$ with respect to direction includes the variation of B itself. B alone is an incomplete Jacobian. Near grazing incidence $C_i$ approaches zero, making the division unstable. Prefer tangent projection in that regime.

**Exercise** If only the detector moves from z = 50 to 51 mm, which matrices need rebuilding? How do you find the new image height?

**Answer** Rebuild only $T_3$. The ratio $D_y/D_z$ gives a height change of about −0.18135 mm per millimeter of axial travel. If the front curvature changes, start again at $T_1$.

[Previous](05-apertures.md) · [Next · Insert an arbitrary aperture into the 3D path →](07-aperture-mask.md)
