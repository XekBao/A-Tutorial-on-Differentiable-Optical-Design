[中文](../zh-CN/18-mixed.md) · **English**

# 18 · How does one prescription control six fitted surfaces?

Separate three questions. Which number does the designer change? How does it alter the surface? How does a ray read that surface? [Experiment 13](../../reports/13-mixed.md) timed native analytic surfaces. This worked example connects its prescription to method D from [Experiment 12](../../reports/12-variable.md) to demonstrate the first intersection and its gradient.

## 1 · Fill the prescription row by row

Use zero-based indices. Rows 0 and 1 of $F$ describe the front and back of the first lens, 2 and 3 the second, 4 and 5 the third. Columns are $(c,k,A_4,A_6,A_8,A_{10})$. Curvature is in inverse millimeters, conic constant is dimensionless, and the four coefficients are height contributions in mm at normalized radius 1.

$$
F\approx\begin{bmatrix}
 .025771&-.673848&-.020618&-.016854& .000839&-.000335\\
-.015487&-.343311& .008773&-.001213&-.006535&-.001071\\
-.022586&-.480940& .014739& .021915& .003696& .001970\\
 .024722&-.547595&-.014119&-.018578&-.001379&-.001132\\
 .021574&-.333766& .007920&-.012293&-.001798&-.002053\\
-.021047&-.350048&-.005927& .020387& .005250& .003370
\end{bmatrix}.
$$

The code reads the full precision prescription. Each row generates 64×64 control heights, giving a three-dimensional tensor. For a 2D interface flatten each grid in row order to $6\times4096$. Store $C_{j,i,k}$ in row $j$, column $64i+k$.

```pycon
>>> import torch
>>> from gpu_trace import DeviceSystem
>>> from variable_fit import Builder
>>> from fit_ray import hit, patch
>>> m = DeviceSystem('asphere','cpu')
>>> f = torch.stack(m.faces).requires_grad_()
>>> b = Builder('cpu')
>>> c = b.build(f,'D')
>>> f.shape, c.shape, c.flatten(1).shape
(torch.Size([6, 6]), torch.Size([6, 64, 64]), torch.Size([6, 4096]))

```

## 2 · How can one curvature alter a whole grid?

Sample at $X_i=22((i+0.5)/512-0.5)$ and likewise for Y. Substitute row j into the equation to fill a $512\times512$ height grid. Each surface uses its vertex as the origin.

$$
r^2=X_i^2+Y_l^2,\quad
Z_j[i,l]=\frac{c_jr^2}{1+\sqrt{1-(1+k_j)c_j^2r^2}}
+\sum_{q=2}^{5} A_{2q,j}(r^2/100)^q .
$$

The 512×64 basis matrix per axis has entries $B_{ia}=B_a(X_i)$, the weight of cubic basis a at sample i. Solve $BC_jB^T\approx Z_j$ by least squares. A fixed grid requires one QR factorization, as in [Chapter 17](17-variable.md).

$$
P=B^\dagger,\quad C_j=PZ_jP^T,\quad
C_j[a,b]=\sum_{i,l}P_{ai}Z_j[i,l]P_{bl}.
$$

A control height combines samples and generally differs from sag at the knot. Increasing first-surface curvature by $10^{-5}$ raises row 26, column 11 by 0.00029536 mm. The other five grids are unchanged.

```pycon
>>> def show(v):
...     return [round(t,8) for t in v.detach().flatten().tolist()]
>>> changed = f.detach().clone()
>>> changed[0,0] += 1e-5
>>> new = b.build(changed,'D')
>>> show(new[0,26,11]-c[0,26,11]), torch.equal(new[1:],c[1:])
([0.00029536], True)

```

## 3 · One ray reads just 16 nearby values at each evaluation

Take ray 1700 at +8° and 587.6 nm. Set $h=p+td$ and start at the vertex plane. Four iterations each select a fresh local patch. Here are the final hit and indices.

```pycon
>>> show(m.rays[0][2,1,1700]), show(m.rays[1][2,1,1700])
([-1.77299631, -10.28871641, -20.0], [0.0, 0.1391731, 0.99026807])
>>> dx = f.new_tensor(0.,requires_grad=True)
>>> h = hit(m,c[0],dx)
>>> z,s,i,j,a,r,block = patch(c[0],h[:2])
>>> show(h), i.tolist(), j.tolist()
([-1.77299631, -7.3747899, 0.73366442], [25, 26, 27, 28], [10, 11, 12, 13])

```

For the horizontal coordinate, $u=(h_x+11)61/22$ has floor 25. Its fractional part $v=u-\lfloor u\rfloor$ gives the weights below. Repeat for the vertical coordinate.

$$
a(v)=\tfrac16[(1-v)^3,\ 4-6v^2+3v^3,\ 1+3v+3v^2-3v^3,\ v^3]^T .
$$

Select horizontal rows 25 through 28 and vertical columns 10 through 13 of the first grid. Each entry is a control height in mm.

$$
Q\approx\begin{bmatrix}
.834020&.765610&.700221&.637899\\
.814501&.746017&.680561&.618180\\
.798219&.729674&.664163&.601733\\
.785183&.716589&.651035&.588566
\end{bmatrix}.
$$

Apply the two weight vectors to this patch to get one height. Replacing either vector with its physical-coordinate derivative gives a slope and hence the normal $(-z_x,-z_y,1)$.

```pycon
>>> show(a), show(r)
([0.0120016, 0.42522213, 0.52958616, 0.03319011], [0.14212158, 0.66406099, 0.19379437, 2.306e-05])
>>> show(a @ block @ r), show(s)
([0.73366442], [-0.04455996, -0.18534732])
>>> show(hit(m,new[0],dx))
[-1.77299631, -7.37475013, 0.73394741]

```

## 4 · Decenter changes the lookup position

Move the whole lens right by 0.1 mm. The local shape stays fixed and the ray origin shifts left by 0.1 mm in the first frame. Entry 44 of the Experiment 13 vector times 0.5 mm gives the first x decenter. Rows represent local x, y, z. The first three columns transform directions and the last column applies only to points.

$$
\begin{bmatrix}1&0&0&-0.1\\0&1&0&0\\0&0&1&0\end{bmatrix}
\begin{bmatrix}-1.77299631\\-10.28871641\\-20\\1\end{bmatrix}
=\begin{bmatrix}-1.87299631\\-10.28871641\\-20\end{bmatrix}.
$$

```pycon
>>> from mixed_lens import Layout
>>> x = f.new_zeros(57)
>>> x[44] = .2
>>> show(Layout(m).pack(x)[54:66])
[1.0, 0.0, 0.0, -0.1, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]
>>> show(hit(m,c[0],dx+.1))
[-1.87299631, -7.37416241, 0.73812925]

```

## 5 · Two gradient paths

To isolate the first surface, take the teaching objective $L=h_z$. Set $D=d_z-z_xd_x-z_yd_y$. The hit condition $h_z=z(h_x,h_y)$ gives

$$
\frac{\partial L}{\partial Q_{ij}}=\frac{d_z}{D}a_i r_j,\quad
\frac{\partial L}{\partial c_0}=\sum_{ij}\frac{\partial L}{\partial Q_{ij}}\frac{\partial Q_{ij}}{\partial c_0},
\qquad \frac{\partial L}{\partial \Delta x}=-\frac{d_z}{D}z_x.
$$

For instance patch entry (1,1) maps to grid entry (26,11) and has gradient about 0.275205. The example differentiates through four iterations in PyTorch. The actual RMS gradient also includes the normal and the next five surfaces.

```pycon
>>> gf,gd,gc = torch.autograd.grad(h[2],(f,dx,c))
>>> show(gc[0,26,11]), show(gf[0,0]), show(gd)
([0.27520466], [28.30000608], [0.04342869])
>>> show(gf[0,0]*.0015), show(gd*.5)
([0.04245001], [0.02171435])

```

**Exercise** If only the first center thickness changes from 6 to 6.1 mm, how many control grids change? What translation column maps surface one to surface two?

**Answer** Zero. Both surfaces share the lens rotation, and the translation column is $(0,0,-6.1)^T$. Subsequent vertices and the nominal image plane move too.

[Previous](17-variable.md) · [Ray example](../../fit_ray.py) · [Prescription](../../mixed_lens.py) · [Contents](README.md) · [Next](19-basis.md)
