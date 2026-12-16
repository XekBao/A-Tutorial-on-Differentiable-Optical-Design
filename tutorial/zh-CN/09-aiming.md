**中文** | [English](../en/09-aiming.md)

[教程目录](README.md) / 09

# 在三片非球面镜头里瞄准非对称光阑

[第 8 章](08-4f.md)的理想 4f 系统直接给出中心面坐标。这次使用[实验 03](../../reports/03-newton.md)优化后的六面镜头。前四个面改变了光线方向，给定光阑上的点，我们要反求入射瞳上的位置。

## 1　把开口放在第 4 面和第 5 面之间

光阑跟随第二段空气间隔的中点，基准 z = 13.503754 mm。用两个内部互不重叠的矩形拼出凹多边形，单位 mm。

$$
\Omega=[-3.8,3.8]\times[-1.9,2.2]\ \cup\
[-3.8,1.0]\times[2.2,4.4].
$$

选 4° 视场、587.6 nm。物在无穷远，方向由视场固定。设 $p=(x_0,y_0)^T$ 是光线在第一顶点平面的位置，$F(p,\theta)=(u,v)^T$ 是它经过前四个面后的光阑坐标。目标为 $b=(2,-1)^T$。

## 2　用 2×2 矩阵修正发射位置

从 $p_0=b$ 猜起，实际落点为 $(1.799949,-0.148473)$。误差是实际位置减目标。雅可比第一行记录 u 对两个入射坐标的偏导，第二行记录 v 的偏导。

$$
J_p=\begin{bmatrix}
\partial u/\partial x_0&\partial u/\partial y_0\\
\partial v/\partial x_0&\partial v/\partial y_0
\end{bmatrix}
\approx\begin{bmatrix}
0.900909&-0.000624\\
-0.001148&0.899778
\end{bmatrix}.
$$

例如起点沿 x 移动 1 µm，光阑上的 u 约增加 0.900909 µm，v 约减少 0.001148 µm。解线性方程得到第一个修正量。

$$
J_p\Delta p = \begin{bmatrix} -0.200051\\0.851527\end{bmatrix},
\qquad p_1=p_0-\Delta p\approx(2.221399,-1.946093)^T.
$$

~~~pycon
>>> import torch
>>> from aiming import aim, design, mapping, margin, solve
>>> torch.set_num_threads(1)
>>> x = design()
>>> b = x.new_tensor([2., -1.]).expand(3, 3, 1, 2)
>>> h0, _, J0 = mapping(x, b, False)
>>> p1 = b - solve(J0, h0-b)
>>> print([round(y, 6) for y in p1[1, 1, 0].tolist()])
[2.221399, -1.946093]
>>> p, steps = aim(x, b, True)
>>> hit, _, J = mapping(x, p, False)
>>> torch.testing.assert_close(hit, b, atol=1e-10, rtol=0)
>>> print(steps, [round(y, 6) for y in p[1, 1, 0].tolist()])
3 [2.221024, -1.945251]
>>> print((margin(x.new_tensor([[2.,-1.], [2.,3.]])) >= 0).tolist())
[True, False]

~~~

## 3　瞄准成功率为什么不等于通光率？

瞄准让所有目标都落在开口内，却不能说明所有入射能量都能通过。用收敛时的雅可比将光阑面积换回入射瞳面积。

$$
J_* \approx \begin{bmatrix}0.901653&-0.001196\\-0.001786&0.901350\end{bmatrix},
\quad dA_p = dA_b/|\det J_*|.
$$

~~~pycon
>>> det = torch.linalg.det(J[1, 1, 0])
>>> print(round(det.item(), 6), round(1/det.item(), 6))
0.812703 1.230462

~~~

在这个点附近，开口内 1 mm² 的微元按局部线性近似对应入射面 1.230462 mm²。对各采样点分别换算，再除以整个入射瞳面积 $\pi\,9^2$。当映射出现折叠、一个点对应多个起点或目标超出入射瞳时，必须重新确定有效积分域和分支。

## 4　把瞄准梯度传回处方

固定局部目标 b，对 $F(p,\theta)=b$ 求导。六个面和三段间隔共 39 个优化变量，因此右侧有 39 列，每列对应一个参数。

$$
\underbrace{J_p}_{2\times2}
\underbrace{\frac{dp}{d\theta}}_{2\times39}
=-\underbrace{\frac{\partial F}{\partial\theta}}_{2\times39}.
$$

[实现](../../aiming.py)用线性求解代替求逆。展开法记录整个瞄准迭代，隐式法只在根处接回瞄准梯度。面积权重也随镜头变化，因此最终映射的雅可比必须支持求导。这里保留末次映射的完整曲面求交图，避免将第 4 章的一阶技巧误当作二阶导数。

~~~pycon
>>> from aiming import aimed
>>> from run_aiming import gradients
>>> x = x.requires_grad_()
>>> val, grad, info = gradients(lambda t: aimed(t, 4, True), x)
>>> print(info["samples"], info["passed"], round(100*val[0].item(), 4))
288 288 20.2057
>>> print(tuple(grad.shape))
(2, 39)

~~~

最后这张 2×39 表的两行分别是通光率和百倍均方半径的梯度。它与上面发射位置的导数形状相同，物理意义不同。

**练习**　若在第 5 面改变曲率，能否复用第 4 面之后的瞄准结果？

**答案**　当前模型中可以。光阑位置由前四面和空气间隔决定。仍需重新追迹后两面，核对遮挡和像面落点。

[上一章](08-4f.md) · [实验 04](../../reports/04-aiming.md) · [教程目录](README.md) · [下一章](10-boundary.md)
