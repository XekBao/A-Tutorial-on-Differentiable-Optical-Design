[中文](../zh-CN/13-fit.md) · **English**

# 13 · Fitting a control matrix to an existing surface

[Chapter 12](12-scaling.md) optimized controls directly. [Experiment 08](../../reports/08-fit.md) starts with a known mirror or lens surface, fits its sag and checks optical errors with independent 3D rays.

## 1 · From sampled heights to control heights

Use surface one from Experiment 03. Sample 512 cell centers along each axis. Rows and columns of Z index sampled x and y. Each row of B holds the spline weights for one coordinate, with one column per control. In the 32×32 case each row has at most four nonzero entries.

$$
x_i=-10.5+21(i+1/2)/512,\quad Z_{ij}=z(x_i,x_j),\quad B_{ir}=B_r(x_i),
$$
$$
Z_{512\times512}\approx B_{512\times32} C_{32\times32} B^T_{32\times512},
\qquad C=B^\dagger Z(B^\dagger)^T.
$$

Solve two least-squares problems, first horizontally, then vertically after transposing. The control heights generally differ from samples of the surface.

~~~pycon
>>> import torch
>>> from fit_surface import reference, basis, grid, fit, analytic, evaluate, normal, axis
>>> c = reference('asphere')
>>> B = basis(grid(512),32)
>>> model = fit(c,32)
>>> C, base = model
>>> B.shape, C.shape, round(float(B[0].sum()),6)
(torch.Size([512, 32]), torch.Size([32, 32]), 1.0)

~~~

## 2 · Extract 16 nearby controls

At (3,4) mm the local block spans zero-based rows 18 through 21 and columns 20 through 23. Vectors a and b hold the local horizontal and vertical weights. Calculations use full precision before rounding for display.

$$
C_{\rm local}\approx\begin{bmatrix}
0.17427630&0.24155416&0.32212226&0.41585980\\
0.21465715&0.28186211&0.36233159&0.45593886\\
0.26843128&0.33553117&0.41585979&0.50928246\\
0.33553117&0.40248711&0.48262461&0.57579910
\end{bmatrix},\quad \hat z=a^TC_{\rm local}b.
$$

~~~pycon
>>> p = c.new_tensor([[3.,4.]])
>>> index, weights, derivatives = axis(p[0],32)
>>> index.tolist()
[[18, 19, 20, 21], [20, 21, 22, 23]]
>>> a,b = weights
>>> block = C[18:22,20:24]
>>> z,s = analytic(c,p)
>>> pred,slopes = evaluate(model,p)
>>> torch.testing.assert_close(a @ block @ b, pred[0])
>>> round(float(z[0]),10), round(float(pred[0]),10), round(float((pred-z)[0]*1e6),6)
(0.3210201086, 0.3210200777, -0.030835)

~~~

## 3 · Check the normal too

Replace the weights along one axis with their derivatives per millimeter. Multiply the two slope errors by a million to inspect small changes.

$$
\hat z_x=a_x^TC_{\rm local}b,\qquad \hat z_y=a^TC_{\rm local}b_y,\quad
n=\frac{(-z_x,-z_y,1)^T}{\sqrt{1+z_x^2+z_y^2}}.
$$

~~~pycon
>>> ax,by = derivatives
>>> torch.testing.assert_close(torch.stack((ax@block@b,a@block@by)),slopes[0])
>>> [round(v,4) for v in ((slopes-s)*1e6)[0].tolist()]
[-0.2398, 0.1471]
>>> angle = 2*torch.asin((normal(slopes)-normal(s)).norm()/2)
>>> 0 < float(angle)*1e6 < 1
True

~~~

**Exercise** Is 32×32 sufficient for the optimized XY mirror if every validation ray must move less than 0.1 µm at the detector?

**Answer** No. The RMS displacement is 0.0300 µm but the maximum is 0.1818 µm. At 64×64 the maximum falls to 0.0261 µm. This applies to the validation bundle in the report.

[Previous](12-scaling.md) · [Implementation](../../fit_surface.py) · [Measurements](../../run_fit.py) · [Contents](README.md) · [Next](14-compare.md)
