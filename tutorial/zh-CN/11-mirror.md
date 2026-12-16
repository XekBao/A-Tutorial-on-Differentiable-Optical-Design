**中文** · [English](../en/11-mirror.md)

# 11　从十阶 XY 自由曲面到反射矩阵

选[实验 06](../../reports/06-mirror.md)初始处方的第 257 条训练光线。长度单位为 mm。先找交点，然后由该点的斜率构建反射矩阵。

## 1　怎样填入 66 个系数？

横纵坐标除以 10 mm，得到无量纲变量。系数表的行是横坐标幂次，列是纵坐标幂次，均从零开始。总次数超过十的格子填零。两侧分别乘以幂向量，得到相对 40 mm 的矢高。

$$
u=x/10,\quad v=y/10,\quad a(u)=[1,u,\ldots,u^{10}]^T,\quad
F=z-40-a(u)^T C a(v),\quad C\in\mathbb R^{11\times11}.
$$

初值按总次数排列，前六个数填入左上三角区域。其余有效元素按从 1 开始的序号取 $0.002\sin k$。例如交叉项对矢高的贡献是 $0.015uv$。

$$
C=\begin{bmatrix}0&-0.009&-0.54&\cdots\\0.012&0.015&\cdots&\cdots\\-0.46&\cdots&\cdots&\cdots\\\vdots&\vdots&\vdots&\ddots\end{bmatrix}.
$$

~~~pycon
>>> import torch
>>> from mirror import initial, launch, intersect, surface, reflect, trace, loss, IX, IY
>>> c = initial().requires_grad_()
>>> C = c.new_zeros(11,11).index_put((IX,IY),c)
>>> c.numel(), C[1,1].item(), C[9,2].item()
(66, 0.015, 0.0)

~~~

## 2　交点怎样传递梯度？

从参考平面开始更新四次。沿光线的斜率是分母，若接近零，求交和梯度都会变得敏感。固定发射位置与方向，对收敛根求导。

$$
H=P+td,\qquad t\leftarrow t-\frac{F(H)}{\nabla F(H)^Td},\qquad
\frac{\partial t}{\partial c_{ij}}=\frac{u^iv^j}{\nabla F(H)^Td}.
$$

~~~pycon
>>> def six(a):
...     return [round(v,6) for v in a.detach().flatten().tolist()]
>>> rays = tuple(a[256:257] for a in launch(16))
>>> p,d = rays
>>> six(p), six(d)
([-2.697147, -3.931059, 0.0], [0.19518, 0.09759, 0.9759])
>>> h,n = intersect(c,rays,True)
>>> f,raw = surface(c,h)
>>> six(h), six(raw @ d.T), six(n)
([5.278481, 0.056755, 39.87814], [0.985223], [0.047357, 0.000706, 0.998878])
>>> dt, = torch.autograd.grad(((h-p)*d).sum(),c,retain_graph=True)
>>> torch.testing.assert_close(dt[0],1/(raw*d).sum())

~~~

例如常数项的分子为 1，距离导数约为 1.015。反传仍须在可微交点重新计算法线，才能保留交点移动造成的斜率变化。

## 3　按列读反射矩阵

单位法线是 $N=\nabla F/\|\nabla F\|$。入射方向在法线上的分量翻转，切向分量保留。矩阵每列是一个坐标基向量反射后的方向，每行给出一个输出分量。交点保持不动，所以六维状态矩阵的上半块是单位阵。

$$
R_{ij}=\delta_{ij}-2N_iN_j,\qquad
R\approx\begin{bmatrix}
0.995515&-0.000067&-0.094607\\
-0.000067&0.999999&-0.001410\\
-0.094607&-0.001410&-0.995514
\end{bmatrix},\qquad
\begin{bmatrix}H\\d'\end{bmatrix}=
\begin{bmatrix}I_3&0\\0&R\end{bmatrix}
\begin{bmatrix}H\\d\end{bmatrix}.
$$

~~~pycon
>>> R = torch.eye(3,dtype=c.dtype) - 2*n.T@n
>>> out = (R @ d.T).T
>>> torch.testing.assert_close(out, reflect(d,n,False))
>>> six(out), six(trace(c,rays,True,True))
([0.101971, 0.096201, -0.990125], [10.415317, 4.902938])

~~~

反射后轴向分量为负，沿正传播距离到达探测面。实验优化相对固定目标的均方误差，包括落点整体偏移。

$$
Q=H_{xy}+\frac{-10-H_z}{d'_z}d'_{xy},\quad L=\frac1m\sum_{k=1}^m\|Q_k-(10,5)^T\|^2.
$$

~~~pycon
>>> bundle = launch(16)
>>> grads = [torch.autograd.grad(loss(c,bundle,k),c)[0] for k in "ABCD"]
>>> six(grads[1][:3])
[0.147537, 4.765805, -0.721816]
>>> all(torch.allclose(g,grads[0],atol=1e-11,rtol=1e-10) for g in grads)
True

~~~

A、C 展开 Newton，B、D 隐式求导。A、B 直接点积，C、D 显式乘矩阵。以上为同一点的梯度检验，完整计时及中心差分见[报告](../../reports/06-mirror.md)。

**练习**　若法线方向反转，反射方向会改变吗？

**答案**　不会。两个负号相消，$(-N)(-N)^T=NN^T$。

~~~pycon
>>> torch.testing.assert_close(reflect(d,-n,True),out)

~~~

[上一章](10-boundary.md) · [模型](../../mirror.py) · [运行实验](../../run_mirror.py) · [目录](README.md) · [下一章](12-scaling.md)
