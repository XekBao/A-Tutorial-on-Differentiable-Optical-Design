**中文** · [English](../en/16-kernel.md)

# 16　手写 CUDA 如何把一条光线的梯度传回来？

[实验 11](../../reports/11-kernel.md)让一个线程处理一条光线。训练前向每面保存交点、入射方向和距离，共 7 个双精度数。以三片镜头为例，20,736 条光线的六面记录占 6,967,296 字节。纯追迹跳过这次存储。

## 1　从像面开始

取优化 XY 镜的第一条光线。四次 Newton 更新给出交点 $h$ 和单位法线 $n$。反射方向 $o=d-2(d^Tn)n$ 决定投影矩阵第三列。像面位于 $z=-10$ mm。

$$
h\approx(1.019041,0.031090,39.994554)^T,\quad
o\approx(0.175924,0.097326,-0.979581)^T,\quad
s=\frac{-10-h_z}{o_z},\quad q=h_{xy}+s o_{xy}.
$$

固定方向时，下面两行对应像面横、纵坐标，三列对应交点的三个坐标。交点沿轴移动会改变剩余传播距离。对方向求导还要乘距离 $s$。

$$
J=\frac{\partial q}{\partial h}=
\begin{bmatrix}1&0&-o_x/o_z\\0&1&-o_y/o_z\end{bmatrix}
\approx\begin{bmatrix}1&0&0.179591\\0&1&0.099355\end{bmatrix},
\quad \frac{\partial q}{\partial o}=sJ.
$$

均方损失给出 $u=2(q-(10,5)^T)/9216$。把二维梯度变回三维，得到 $\bar h=J^Tu,\ \bar o=s\bar h$。

```pycon
>>> import torch
>>> from gpu_trace import DeviceSystem
>>> m = DeviceSystem('mirror', 'cpu')
>>> h, n = m.hit(m.table(m.c), *m.rays, False, True)
>>> d = m.rays[1][0]
>>> o = d - 2*(d @ n[0])*n[0]
>>> J = torch.eye(2, 3, dtype=o.dtype)
>>> J[:, 2] = -o[:2]/o[2]
>>> q = m.detector(m.c)
>>> [round(float(x), 6) for x in q[0]]
[9.997626, 4.998283]
>>> u = 2*(q[0]-m.target)/len(q)
>>> [round(float(x), 10) for x in J.T @ u]
[-5.152e-07, -3.725e-07, -1.295e-07]

```

## 2　从反射回到面形

设 $r=(-z_x,-z_y,1)^T$，$n=r/\|r\|$。对反射和归一化依次求导，把斜率的梯度记为 $a$。

$$
\bar n=-2[(n^T\bar o)d+(d^Tn)\bar o],\qquad
a=-[(\bar n-n(n^T\bar n))/\|r\|]_{xy}.
$$

交点移动也会改变法线。用曲面二阶导修正横向梯度，再对 $h_z-z(h_x,h_y,c)=0$ 隐式求导。每个系数的基函数记作 $B=\partial z/\partial c_j$。

$$
b=\bar h+(z_{xx}a_x+z_{xy}a_y,z_{xy}a_x+z_{yy}a_y,0)^T,\quad
w=\frac{b^Td}{r^Td},\quad
\bar c_j=wB+a_x B_x+a_y B_y.
$$

核对第一条光线的常数项。它的基函数恒为 1，斜率项为零，故贡献恰为 $w$。用两次独立前向验证这个分量。

```pycon
>>> c = m.c.clone().requires_grad_()
>>> def one(v):
...     return (m.detector(v)[0]-m.target).square().sum()/len(q)
>>> g, = torch.autograd.grad(one(c), c)
>>> delta = torch.zeros_like(c)
>>> delta[0] = 1e-6
>>> fd = (one(m.c+delta)-one(m.c-delta))/2e-6
>>> torch.isclose(g[0], fd, rtol=1e-5, atol=1e-13).item()
True

```

**练习**　若上游梯度改为 $(1,0)^T$，交点轴向梯度是多少？回放 CUDA Graph 是否改变该数值？

**答案**　取第一行第三列，约 0.179591。回放复用相同运算。跨光线原子累加的次序仍可能改变总梯度的末位。

[上一章](15-gpu.md) · [内核](../../trace_kernel.cu) · [接口](../../kernel_trace.py) · [目录](README.md) · [下一章](17-variable.md)
