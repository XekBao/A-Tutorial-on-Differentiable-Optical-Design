**中文** · [English](../en/14-compare.md)

# 14　如何让两种曲面对同一组参数反传？

[上章](13-fit.md)把 66 个 XY 系数拟合成一张样条控制表。若直接优化 64×64 个高度，得到 4,096 个梯度分量。要与原来的 66 个分量比较，需让控制高度随原处方变化。以下取[实验 09](../../reports/09-compare.md)的优化后反射镜。

## 1　预计算幂基的投影

采样横纵轴相同。V 的每行对应一个采样坐标，每列是 0 至 10 次幂。B 的列对应样条控制点。最小二乘投影 P 将 512 个样本变成 64 个控制高度。T 的每列就是一个单项式的控制向量。

$$
V_{ij}=(x_i/10)^j,\quad P=B^\dagger,\quad
T_{64\times11}=P_{64\times512}V_{512\times11},\quad
C=TAT^T.
$$

A 是[第 11 章](11-mirror.md)的 11×11 系数表。第 32 行的前四项以及 C 中心四个元素如下，索引从零开始。

$$
T_{31,0:4}\approx[1,-0.01721311,-0.00009876,0.00001530],
\quad C_{31:33,31:33}\approx
\begin{bmatrix}-0.00030899&-0.00032444\\-0.00032873&-0.00032201\end{bmatrix}.
$$

~~~pycon
>>> import torch
>>> from trace_compare import System, Projection
>>> from mirror import IX, IY
>>> m = System('mirror')
>>> c = m.c.clone().requires_grad_()
>>> project = Projection(64,False)
>>> T,C = project.t,project(c)
>>> def eight(x):
...     return [round(v,8) for v in x.detach().flatten().tolist()]
>>> T.shape, eight(T[31,:4]), eight(C[31:33,31:33])
(torch.Size([64, 11]), [1.0, -0.01721311, -9.876e-05, 1.53e-05], [-0.00030899, -0.00032444, -0.00032873, -0.00032201])

~~~

## 2　把梯度映射回 66 个系数

固定采样位置，T 不随处方变化。将控制表微分代入损失的矩阵内积，利用迹的循环性质得到反传公式。只取总次数不超过十的部分。

$$
dC=T\,dA\,T^T,\quad dL=\operatorname{tr}(G_C^T dC),\qquad
G_A=T^TG_C T,\quad
g_{ij}=(G_A)_{ij},\ i+j\le10.
$$

常数列全为 1，故常数项导数就是所有控制高度导数的和。下例依次输出常数、横向一次、纵向一次项的梯度。

~~~pycon
>>> L = m.loss(m.detector(C))
>>> GC,g = torch.autograd.grad(L,(C,c))
>>> torch.testing.assert_close((T.T @ GC @ T)[IX,IY],g)
>>> torch.testing.assert_close(GC.sum(),g[0])
>>> GC.shape, g.shape, eight(g[:3])
(torch.Size([64, 64]), torch.Size([66]), [4.855e-05, 0.00043734, 0.00114594])

~~~

## 3　区分成像误差与梯度误差

使用相同的发射光线和固定目标。下例输出两种目标 RMS（µm）和梯度相对差（百分比）。

~~~pycon
>>> native = m.loss(m.detector(c))
>>> ref, = torch.autograd.grad(native,c)
>>> def discrepancy(v):
...     return round(float((v-ref).norm()/ref.norm())*100,5)
>>> round(native.item()**.5*1000,6), round(L.item()**.5*1000,6), discrepancy(g)
(4.405103, 4.405043, 0.03551)

~~~

**练习**　若本处方要求梯度相对差低于 0.01%，加密到 128×128 是否足够？

~~~pycon
>>> dense = Projection(128,False)(c)
>>> discrepancy(torch.autograd.grad(m.loss(m.detector(dense)),c)[0])
0.00395

~~~

**答案**　这次足够。更新处方后应再次核对。上式适用于线性 XY 系数表。非球面的圆锥项是非线性的，代码会重新计算矢高并穿过投影反传。

[上一章](13-fit.md) · [实现](../../trace_compare.py) · [测量](../../run_trace_compare.py) · [目录](README.md) · [下一章](15-gpu.md)
