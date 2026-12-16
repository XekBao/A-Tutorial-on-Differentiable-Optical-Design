**中文** · [English](../en/13-fit.md)

# 13　如何把已有曲面拟合成一张控制点矩阵？

[上章](12-scaling.md)直接优化控制点。[实验 08](../../reports/08-fit.md)给定一张已知镜面或透镜表面，先拟合矢高，再用独立的三维光线检查光学误差。

## 1　由采样高度求控制高度

取实验 03 第一面。横纵方向都用 512 个单元中点。矩阵 Z 的行、列对应采样的 x、y。B 的每行给出该坐标的全部样条权重，每列对应一个控制点。以 32×32 为例，每行至多四个非零元素。

$$
x_i=-10.5+21(i+1/2)/512,\quad Z_{ij}=z(x_i,x_j),\quad B_{ir}=B_r(x_i),
$$
$$
Z_{512\times512}\approx B_{512\times32} C_{32\times32} B^T_{32\times512},
\qquad C=B^\dagger Z(B^\dagger)^T.
$$

用两次最小二乘求解。第一次沿横轴求系数，第二次转置后沿纵轴求系数。控制高度通常不同于曲面采样值。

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

## 2　取出交点附近的 16 个参数

取 (3,4) mm。局部矩阵由零基行号 18 至 21、列号 20 至 23 组成。公式中的 a、b 是局部横纵基向量。计算用完整精度，显示值经过舍入。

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

## 3　再看法线

只需将一个方向的权重替换成每毫米的导数。将两条斜率误差放大一百万倍，观察微小变化。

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

**练习**　若要求每条验证光线的落点变化都小于 0.1 µm，优化后的 XY 镜用 32×32 够吗？

**答案**　不够。该镜的落点 RMS 为 0.0300 µm，最大值为 0.1818 µm。64×64 的最大值降到 0.0261 µm。此结论限于报告中的验证光束。

[上一章](12-scaling.md) · [实现](../../fit_surface.py) · [测量](../../run_fit.py) · [目录](README.md) · [下一章](14-compare.md)
