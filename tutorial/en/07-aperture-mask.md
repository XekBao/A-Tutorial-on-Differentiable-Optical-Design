[Contents](README.md) / 07　·　[中文](../zh-CN/07-aperture-mask.md) | **English**

# Arbitrary asymmetric apertures · Why does rotating the stop let a ray through?

Keep the lens from [Chapter 6](06-skew-ray.md) fixed. Insert an ideal thin stop between the rear surface and the detector. The stop is centered at $(3,2,20)$ mm and has an L-shaped opening with a reentrant corner. Test the same ray three times.

| Stop configuration | Local coordinates (u, v) / mm | Result |
|---|---|---|
| No rotation | (1.0083, 1.6130) | Blocked by the upper-right cutout |
| Rotated 90° about +z | (1.6130, −1.0083) | Passes through the lower-right opening |
| Rotated with a small obstruction | (1.6130, −1.0083) | Blocked by the obstruction |

Only the aperture changes. The ray reaches it at the same position and direction each time, so we can reuse every upstream refraction matrix.

## 1. Where does clipping enter the matrix chain?

Split the final path from the rear surface to the detector into two segments. Test for transmission between them.

~~~text
X₄ → Propagate Tₐ → Hit H → Local coordinates → Pass?
                                                ├─ Yes → Tᵦ → Detector
                                                └─ No  → Record clipping and stop this ray
~~~

The opening contains air. An ideal thin stop leaves the direction unchanged, so for a transmitted ray $T_bT_a=T_3$. A blocked ray has no detector hit. **Treating a zeroed six-component state as a valid ray** would introduce a zero direction and a false hit at the origin.

If a mechanical edge lies on the front asphere, test the intersection after $T_1$ and before refraction by $R_1$. Use the actual geometry for a separate baffle, a thick stop or a mask defined in another projection plane.

## 2. Transform from 3D space to the stop's coordinates

Let C be the center and U and V the orthogonal unit vectors of the local axes. The normal is $N=U\times V$. This permits decenter, tilt and rotation. Substitute the ray $P+tD$ into the plane equation.

$$
t_a=\frac{N^T(C-P)}{N^TD},\qquad H=P+t_aD,\qquad
\begin{bmatrix}u\\v\end{bmatrix}=
\begin{bmatrix}U^T\\V^T\end{bmatrix}(H-C).
$$

First check for a parallel ray and verify that the intersection lies ahead within the current segment. Two local coordinates describe the aperture pattern. The ray retains its full 3D position and direction.

For a rotation $\phi$ about z alone, define $\Delta x=H_x-C_x$ and $\Delta y=H_y-C_y$. Apply the inverse rotation to obtain local coordinates.

$$
u=\Delta x\cos\phi+\Delta y\sin\phi,\qquad
v=-\Delta x\sin\phi+\Delta y\cos\phi.
$$

This example uses the Chapter 6 exit state with extra digits so it can run independently.

~~~pycon
>>> import torch
>>> X4 = torch.tensor([4.64543187, 6.24447657, 5.48969369,
...                    -.04316099, -.17827657, .98303336], dtype=torch.float64)
>>> P, D = X4[:3], X4[3:]
>>> C = P.new_tensor([3., 2., 20.])
>>> U, V, N = torch.eye(3, dtype=P.dtype)
>>> ta = ((C-P) @ N) / (D @ N)
>>> tb = (50-P[2]) / D[2] - ta
>>> assert ta > 0 and tb > 0
>>> H = P + ta*D
>>> print([round(x, 4) for x in H.tolist()])
[4.0083, 3.613, 20.0]
>>> uv0 = torch.stack([U, V]) @ (H-C)
>>> uv90 = torch.stack([V, -U]) @ (H-C)
>>> print([round(x, 4) for x in uv90.tolist()])
[1.613, -1.0083]
>>> torch.testing.assert_close(H + tb*D, P + ((50-P[2])/D[2])*D)

~~~

### Entry by entry · Where do rotation and decenter go?

Represent the hit in homogeneous coordinates $(x,y,z,1)^T$. The final 1 makes translation a matrix operation. Put the local basis vectors in the first three rows, with the corresponding negative dot products $-U^TC,-V^TC,-N^TC$ in their final column. Both matrices below map world coordinates to the stop frame.

$$
A_0=\begin{bmatrix}
1&0&0&-3\\0&1&0&-2\\0&0&1&-20\\0&0&0&1
\end{bmatrix},\quad
A_{90}=\begin{bmatrix}
0&1&0&-2\\-1&0&0&3\\0&0&1&-20\\0&0&0&1
\end{bmatrix}.
$$

After rotation, row 1 reads $u=y-2$, row 2 reads $v=-x+3$ and row 3 gives signed height above the stop plane, $w=z-20$. Row 4 preserves the homogeneous coordinate. Insert the actual hit.

$$
A_{90}\begin{bmatrix}4.008343\\3.612981\\20\\1\end{bmatrix}
\approx\begin{bmatrix}1.612981\\-1.008343\\0\\1\end{bmatrix}.
$$

~~~pycon
>>> A90 = P.new_tensor([[0,1,0,-2], [-1,0,0,3], [0,0,1,-20], [0,0,0,1]])
>>> local = A90 @ torch.cat([H, H.new_ones(1)])
>>> torch.testing.assert_close(local[:2], uv90)
>>> print(local[2:].tolist())
[0.0, 1.0]

~~~

This step changes only the coordinate representation. To transform a direction, set the final component to 0 so decenter does not affect it. After the test, continue with the global ray state.

## 3. Describe the opening with a simple polygon

In local coordinates, start with a square spanning −2 to +2 mm in each direction. Remove the upper-right quarter. A and B mark the same world-space hit before and after rotating the aperture.

~~~text
 v
+2   ┌────────┐
     │  Open  │    A ×  Cutout
 0   │        └────────┐
     │  Open       B ● │
−2   └─────────────────┘
    −2        0        +2  u
~~~

Cast an **auxiliary mathematical half-line** from the test point along local +u. An odd number of boundary crossings means the point lies inside. The half-open interval below prevents double counting at vertices. This example passes points on the outer edge and blocks points on obstruction edges. The tolerance is illustrative for millimeter coordinates.

~~~pycon
>>> def inside(point, polygon, eps=1e-9):
...     u, v = point
...     hit = False
...     for (a,b), (c,d) in zip(polygon, polygon[1:] + polygon[:1]):
...         dx, dy = c-a, d-b
...         length = (dx*dx + dy*dy)**.5
...         if length == 0:
...             continue
...         cross = (u-a)*dy - (v-b)*dx
...         if (abs(cross) <= eps*length and min(a,c)-eps <= u <= max(a,c)+eps
...                 and min(b,d)-eps <= v <= max(b,d)+eps):
...             return True
...         if (b > v) != (d > v) and u < a + (v-b)*dx/dy:
...             hit = not hit
...     return hit
>>> opening = [(-2,-2), (2,-2), (2,0), (0,0), (0,2), (-2,2)]
>>> obstruction = [(1.4,-1.2), (1.8,-1.2), (1.8,-.8), (1.4,-.8)]
>>> def passes(uv, blocks=()):
...     p = uv.tolist()
...     return inside(p, opening) and not any(inside(p, b) for b in blocks)
>>> print(passes(uv0), passes(uv90), passes(uv90, [obstruction]))
False True False
>>> assert inside((2., -1.), opening) and not inside((1., 1.), opening)

~~~

Replace the vertices to test other simple concave polygons. Take unions for multiple openings and subtract internal obstructions. Circular arcs allow analytic tests. For bitmaps, map physical dimensions to pixels. Self-intersections require a fill rule. This example covers geometry only and omits diffraction, scattering and partial transparency.

### Entry by entry · Which matrix blocks light?

Add the obstruction above after rotating the stop by 90°. Use the skew ray in this chapter and two rays with local hits at (−1, 1) and (1, 1) mm. Test the geometry before filling the power-weight matrix.

$$
M_{\rm mask}=\begin{bmatrix}0&0&0\\0&1&0\\0&0&0\end{bmatrix},\qquad
M_{\rm mask}\begin{bmatrix}0.2\\0.5\\0.3\end{bmatrix}
=\begin{bmatrix}0\\0.5\\0\end{bmatrix}.
$$

Row i and column i both identify ray i. The first hits the obstruction, the second passes through the opening and the third hits the cutout. The diagonal is therefore 0, 1, 0. Off-diagonal entries vanish because a geometric hard mask transfers no power between rays. Just one ray in three passes, yet throughput is 50% since it carries half the incident power.

~~~pycon
>>> points = [uv90, P.new_tensor([-1., 1.]), P.new_tensor([1., 1.])]
>>> m = P.new_tensor([passes(p, [obstruction]) for p in points])
>>> power = P.new_tensor([.2, .5, .3])
>>> print((torch.diag(m) @ power).tolist())
[0.0, 0.5, 0.0]
>>> torch.testing.assert_close(m * power, torch.diag(m) @ power)

~~~

For a batch, use elementwise multiplication `m * power`. This diagonal matrix acts on ray powers. It cannot be inserted directly into the six-component state product in Chapter 6.

## 4. How can optimization sense an aperture edge?

For an ideal binary stop, write the forward test as $m_i=\mathbf 1[(u_i,v_i)\in\Omega]$. In a batch, retain a validity mask or continue tracing only the transmitted rays while preserving original indices. If ray i represents incident power $w_i$, geometric throughput is

$$
\tau=\frac{\sum_i w_i m_i}{\sum_i w_i}.
$$

The denominator includes all incident power. Normalize the spot centroid and RMS by transmitted power. Report full blockage as an invalid spot. An asymmetric stop can affect throughput and centroid differently across fields, so check each field.

- **Fixed aperture with no clipping allowed.** Constrain each valid ray to keep a minimum clearance from the boundary.
- **Optimizing aperture position or outline.** Boolean masks and `tolist()` provide no continuous boundary gradient. Define signed distance $\delta$ as positive inside the opening and negative outside. Approximate transmission by $\sigma(\delta/\epsilon)$. Compute distance with tensor operations so gradients can reach position, rotation or vertex parameters. Concave corners and switches between nearest edges can still be nondifferentiable.
- **Final validation.** Restore the hard outline and retest throughput and spot size for every field and wavelength with denser independent pupil samples. [Chapter 5](05-apertures.md) shows why optimizing only spot size can encourage clipping.

**Exercise** Could a single radial threshold around the center reproduce the effect of rotating this L-shaped opening?

**Answer** No. The hit stays about 1.90 mm from the center. Only its azimuth changes. Asymmetric apertures require local directional information.

[Previous · The complete 6×6 matrix chain](06-skew-ray.md) · [Next · A 4f relay with four aperture masks →](08-4f.md)
