[中文](../zh-CN/10-boundary.md) · **English**

# 10 · Differentiating a hard stop

[Chapter 9](09-aiming.md) followed the aimed rays. Now hold launch points fixed during differentiation. How do transmitted rays move, and how much power crosses the edge? Rebuild the samples after each design update.

## 1 · From endpoints to outward normals

Traverse the L counterclockwise. Rotate each edge displacement column clockwise by 90° and divide by its length. The first row selects the vertical displacement and the second negates the horizontal one. The bottom edge runs 7.6 mm from left to right.

$$
n=\frac{1}{7.6}\begin{bmatrix}0&1\\-1&0\end{bmatrix}
\begin{bmatrix}7.6\\0\end{bmatrix}=\begin{bmatrix}0\\-1\end{bmatrix}.
$$

~~~pycon
>>> from boundary import edges, boundary
>>> from aiming import aim, mapping, design, prefix, AREA
>>> import torch
>>> q, normals, ds = edges(1)
>>> q[1,1,0].tolist(), normals[0].tolist(), round(ds.sum().item(), 2)
([0.0, -1.9], [0.0, -1.0], 27.8)

~~~

## 2 · Compute one edge contribution

At 4° and 587.6 nm, aim at the bottom midpoint. Rows are stop coordinates and columns are launch coordinates. Each entry differentiates the hit after four surfaces. Cross terms vanish in this symmetry plane.

$$
B_{ij}=\partial F_i/\partial p_j,\quad
B=\begin{bmatrix}0.900558&0\\0&0.903001\end{bmatrix},\quad
|\det B|=0.813204.
$$

~~~pycon
>>> x = design().requires_grad_()
>>> p, _ = aim(x.detach(), q, True)
>>> B = mapping(x.detach(), p, False)[2][1,1,0]
>>> round(p[1,1,0,1].item(), 6), round(B.det().item(), 6)
(-2.945429, 0.813204)

~~~

At fixed launch position the hit derivative is a 2×39 matrix with one column per normalized variable. Left multiplication by the outward normal gives all 39 normal derivatives. Upward motion admits power along the bottom edge. With one midpoint for the entire edge, the first column gives

$$
-\frac{7.6}{81\pi(0.813204)}
\begin{bmatrix}0&-1\end{bmatrix}
\begin{bmatrix}0\\0.01791758\end{bmatrix}
\approx 0.00065805.
$$

~~~pycon
>>> h = prefix(x,p)[0][1,1,0]
>>> speed, = torch.autograd.grad(h @ normals[0], x)
>>> round((-ds[0]*speed[0]/(AREA*B.det())).item(), 8)
0.00065805

~~~

## 3 · Combine edge and interior

For one field and color, let $f$ denote a power or image moment integrand and $A$ the entrance area. Differentiate the boundary constraint for the entrance normal velocity. The arc length conversion cancels the normal scaling factor.

$$
v_n=-\frac{n^TF_x}{\|B^Tn\|},\quad ds_p=\frac{\|B^Tn\|}{|\det B|}ds,\qquad
I_x=\frac1A\int_\Omega f_x\,dp-\frac1A\oint_{\partial D}f\frac{n^TF_x}{|\det B|}\,ds.
$$

[The implementation](../../boundary.py) uses `h-h.detach()` for zero forward edge weight with a live hit derivative. Launch points and determinants stay frozen during this backward pass to avoid counting boundary motion twice. Only the boundary derivative changes below.

~~~pycon
>>> a, _ = boundary(x, 6)
>>> b, _ = boundary(x, 6, include_edge=False)
>>> torch.equal(a,b), round(a[0].item()*100,6)
(True, 20.205728)
>>> torch.autograd.grad(a[0],x)[0].norm().item() > 0, torch.autograd.grad(b[0],x)[0].norm().item()
(True, 0.0)

~~~

**Exercise** Does surface five's curvature contribute to throughput at this edge?

**Answer** No. The surface follows the stop, so its hit derivative column vanishes. It can still change the image spot. This assumes an invertible map and no other clipping.

## 4 · How does a skew ray cross the notch?

[Open the interactive diagram](../stop-edge.html#en) · [Ray tracing](../../aiming.py) · [Prescription](../../triplet.py)

On GitHub, preview the figure below and download the single HTML file to open offline. Move the slider from −0.25 to +0.25 and watch the orange marker on the right. Grey denotes the obstruction. The arrow points out of the opening. The inset measures displacements in micrometers from the midpoint of the vertical notch edge.

![L-shaped stop and enlarged notch edge at an initial change of −0.25](../stop-edge.svg)

### 4.1 · From surface four to the stop

Use the three lenses with tenth-order aspheres from Experiment 05 at 4° and 587.6 nm. Aim at the notch midpoint once at the baseline prescription, then hold the launch position and direction fixed. Re-aiming at every step would hide the crossing. Only the first normalized variable changes. Curvature is in inverse millimeters.

$$
c_1=1/40+0.0015\tanh(\theta_1+\Delta\theta_1),\qquad
p=(1.110926,2.835637)\ \mathrm{mm}.
$$

The surface-four hit from `prefix` is relative to the vertex of surface five. Restore its global axial coordinate first. The first two thicknesses sum to 9 mm and the stop bisects the second air gap. Indices `[1,1,0]` select field, wavelength and sample.

~~~pycon
>>> from triplet import prescription
>>> target = x.new_tensor([1., 3.3]).expand(3,3,1,2)
>>> launch_xy, _ = aim(x.detach(), target, True)
>>> ix = (1,1,0)
>>> hits, (local, direction) = prefix(x, launch_xy)
>>> gap1, gap2, _ = prescription(x)[1]
>>> z5, za = 9 + gap1 + gap2, 9 + gap1 + gap2/2
>>> P, D = local[ix].clone(), direction[ix]
>>> P[2] += z5
>>> def six(a):
...     return [round(v,6) for v in a.detach().flatten().tolist()]
>>> six(launch_xy[ix]), six(P), six(D)
([1.110926, 2.835637], [0.986608, 3.082624, 11.279625], [0.005993, 0.09727, 0.99524])

~~~

The six components are position followed by unit direction. The first three rows add distance times the corresponding direction to each coordinate. The last three copy direction. Compute the distance per ray and retain its dependence on the design during differentiation.

$$
t=\frac{z_a-P_z}{D_z}\approx2.234767\ \mathrm{mm},\quad
\begin{bmatrix}
1&0&0&t&0&0\\0&1&0&0&t&0\\0&0&1&0&0&t\\
0&0&0&1&0&0\\0&0&0&0&1&0\\0&0&0&0&0&1
\end{bmatrix}
\begin{bmatrix}P\\D\end{bmatrix}
\approx
\begin{bmatrix}1\\3.3\\13.503754\\0.005993\\0.097270\\0.995240\end{bmatrix}.
$$

~~~pycon
>>> t = (za-P[2])/D[2]
>>> T = torch.eye(6, dtype=x.dtype)
>>> T[:3,3:] = t*torch.eye(3, dtype=x.dtype)
>>> result = T @ torch.cat((P,D))
>>> six(t), six(result)
([2.234767], [1.0, 3.3, 13.503754, 0.005993, 0.09727, 0.99524])
>>> torch.testing.assert_close(result[:2], hits[ix])

~~~

### 4.2 · From hit coordinates to a power mask

Clearance is positive inside. The last term cuts out the upper right corner. This sign test need not give Euclidean signed distance near corners. All displayed hits lie near the same vertical edge, so the expression simplifies.

$$
g=\min(u+3.8,3.8-u,v+1.9,4.4-v,\max(1-u,2.2-v))
=1-u.
$$

Each column is the hit of the same launch for one of three prescriptions. Its clearance determines the corresponding diagonal entry. Off-diagonal entries vanish because the runs exchange no power. Count the edge as transmitted.

$$
\Delta\theta_1=(-0.25,0,0.25),\qquad
Q\approx\begin{bmatrix}1.001885&1&0.998536\\3.304804&3.3&3.296270\end{bmatrix},\quad
M=\operatorname{diag}(\mathbf1_{g_i\ge0})=
\begin{bmatrix}0&0&0\\0&1&0\\0&0&1\end{bmatrix}.
$$

~~~pycon
>>> from aiming import margin
>>> @torch.no_grad()
... def sample(i):
...     trial = x.detach().clone()
...     trial[0] += i*0.05
...     return prefix(trial, launch_xy)[0][ix]
>>> Q = torch.stack([sample(i) for i in (-5,0,5)], dim=1)
>>> six(Q)
[1.001885, 1.0, 0.998536, 3.304804, 3.3, 3.29627]
>>> mask = torch.diag((margin(Q.T) >= -1e-12).to(x.dtype))
>>> (mask @ x.new_ones(3)).tolist()
[0.0, 1.0, 1.0]

~~~

A $10^{-12}$ mm tolerance handles aiming roundoff. These columns represent different prescriptions, so their average is not the throughput of one lens.

### 4.3 · Soft transmission and hard-edge flux at the same hit

Let $F=(u,v)^T$. The columns of $B$ vary the two launch coordinates. The 39 columns of $C$ vary the normalized design variables at fixed launch. Both matrices have horizontal and vertical hit coordinates as rows. The vertical edge faces right, so projection selects horizontal motion.

$$
B=F_p\approx\begin{bmatrix}0.900436&0.000630\\0.000340&0.899914\end{bmatrix},
\quad C=F_x,\quad C_{:,1}\approx\begin{bmatrix}-0.00672904\\-0.01714611\end{bmatrix},
\quad n^T=[1,0].
$$

A single hard ray switches discontinuously at the edge. A sigmoid with width parameter 0.1 mm transmits half the power there. Its single-ray derivative is

$$
S=\sigma(g/\epsilon),\quad
\partial_{\theta_1}S=\frac{S(1-S)}{\epsilon}(-n^TC_{:,1})\approx0.0168226.
$$

For the hard stop, apply section 3. A midpoint rule over the 2.2 mm edge approximates its contribution to the throughput derivative for one field and wavelength. The two quantities have different normalizations, so their magnitudes cannot be compared directly.

$$
-\frac{2.2\,n^TC_{:,1}}{81\pi|\det B|}\approx 7.1794\times10^{-5}.
$$

~~~pycon
>>> B = mapping(x.detach(), launch_xy, False)[2][ix]
>>> C = torch.stack([torch.autograd.grad(z,x,retain_graph=True)[0] for z in hits[ix]])
>>> six(B), six(B.det()), C.shape, six(C[:,0])
([0.900436, 0.00063, 0.00034, 0.899914], [0.810314], torch.Size([2, 39]), [-0.006729, -0.017146])
>>> vn_hit = x.new_tensor([1.,0.]) @ C[:,0]
>>> round(float(-0.25*vn_hit/0.1),7), round(float(-2.2*vn_hit/(AREA*B.det().abs())),9)
(0.0168226, 7.1794e-05)

~~~

**Exercise** Increase the parameter by 0.25 and use the first column for a linear prediction. Does the ray pass? How far off is the predicted horizontal hit?

**Answer** Both predict transmission. The curvature mapping and refraction are nonlinear over a finite step. Recheck the hit after each update.

~~~pycon
>>> predicted = 1 + 0.25*C[0,0]
>>> round(float(predicted),6), round(float((Q[0,2]-predicted)*1000),3)
(0.998318, 0.218)

~~~

[Previous](09-aiming.md) · [Experiment 05](../../reports/05-boundary.md) · [Contents](README.md) · [Next](11-mirror.md)
