[教程目录](README.md)　/　02　·　**中文** | [English](../en/02-backward.md)

# 从像面反推曲率

**本章问题**　探测器固定在 120 mm 处，光线落在轴上方 0.4 mm。应该增加还是减小曲率？变化多少才合适？

## 1　把第一章的矩阵乘开

入射高度 2 mm，折射率差 0.5，折射后 $u=-0.5\times 2c=-c$。传播矩阵的右上角为 80 mm。因此用 mm 作数值单位时，

$$
y'=2-80c,\qquad L=\tfrac12(y')^2.
$$

目标是让这一条光线落到原点。当前 $c=0.02$，所以 $L=0.08$ mm²。从损失出发，依次问每个节点收到什么梯度。

| 节点 | 前向数值 | 损失对该节点的导数 |
|---|---:|---:|
| 损失 $L$ | 0.08 | 1 |
| 像高 $y'$ | 0.4 | $1\times y'=0.4$ |
| 曲率 $c$ | 0.02 | $0.4\times(-80)=-32$ |

负号表示在当前点略微增加曲率会使损失减小。取学习率 0.0001，按 $c_{new}=c-\alpha\,dL/dc$ 更新一次，得到 $c_{new}=0.0232$，像高降至 0.144 mm。直接解 $2-80c=0$，最优曲率为 0.025 mm⁻¹，对应半径 40 mm。

## 2　让 PyTorch 沿矩阵反向走一遍

~~~pycon
>>> import torch
>>> c = torch.tensor(0.02, dtype=torch.float64, requires_grad=True)
>>> one, zero = c.new_tensor(1.), c.new_tensor(0.)
>>> R = torch.stack([one, zero, -.5*c, one]).reshape(2, 2)
>>> T = c.new_tensor([[1., 80.], [0., 1.]])
>>> y = (T @ R @ c.new_tensor([2., 0.]))[0]
>>> y.retain_grad()
>>> L = .5 * y.square()
>>> L.backward()
>>> print(round(y.grad.item(), 4), round(c.grad.item(), 4))
0.4 -32.0
>>> with torch.no_grad():
...     updated = c - .0001*c.grad
>>> print(round(updated.item(), 4), round((2-80*updated).item(), 4))
0.0232 0.144

~~~

`torch.stack` 把依赖曲率的元素接进计算图。若先用 `c.item()` 取出 Python 数字，再组装矩阵，数值相同，曲率的求导路径却会断掉。`retain_grad()` 让中间节点留下梯度，便于观察。多轮优化前要清掉上一轮累积的梯度。

## 3　矩阵为什么要转置

设 $Y=MX$，把损失对输出的梯度记作列向量 $G_Y$。如果仅改变输入的第 j 项，输出的第 i 项就按 $M_{ij}$ 倍变化。收集所有输出对损失的贡献，

$$
\frac{\partial L}{\partial X_j}=\sum_i M_{ij}(G_Y)_i,
\qquad G_X=M^T G_Y.
$$

如果改变的是矩阵元素 $M_{ij}$，只有第 i 项输出直接变化，变化率为 $X_j$。于是

$$
G_M=G_Y X^T,\qquad
\frac{dL}{dc}=\sum_{ij}(G_M)_{ij}\frac{\partial M_{ij}}{\partial c}.
$$

回到本例。像面梯度为 $(0.4,0)^T$。乘 $T^T$ 后，折射后的状态梯度为 $(0.4,32)^T$。折射矩阵左下角的梯度是 $32\times2=64$，再乘该元素对曲率的导数 $-0.5$，仍得到 **−32**。

这是损失灵敏度沿计算图向输入传递。光线本身仍向右传播。若矩阵依赖输入位置，还要对矩阵本身求导。一般层 $Y=f(X)$ 的反传为 $G_X=J_f^TG_Y$，其中 $J_f$ 是局部雅可比矩阵。程序可以直接计算这个乘积。

### 处方算例 · 反向读出每一个矩阵元素的贡献

接着第 1 章末尾的 N-BK7 光线，取 $L=y_4^2/2$。先看最后一段空气间隔 g。输出梯度是 $(0.210013,0)^T$，因为损失只读像高。把它左乘传播矩阵的转置：

$$
G_3=\begin{bmatrix}1&0\\40.833322&1\end{bmatrix}
\begin{bmatrix}0.210013\\0\end{bmatrix}
\approx\begin{bmatrix}0.210013\\8.575508\end{bmatrix}.
$$

第二项表示后表面出射方向的误差会被长达 40.83 mm 的传播放大。要看矩阵中哪个格子值得改，把输出梯度与这段的输入状态做外积。

$$
G_{T_2}=\begin{bmatrix}0.210013\\0\end{bmatrix}
\begin{bmatrix}4.810713&-0.112670\end{bmatrix}
\approx\begin{bmatrix}1.010310&-0.023662\\0&0\end{bmatrix}.
$$

行索引表示输出分量，列索引表示输入分量。空气间隔只写在第一行第二列，所以 $dL/dg=-0.023662$。左上角虽有梯度，但那个 1 是固定的，不能让优化器随意改写。

再向前一层，后折射面的权重梯度为

$$
G_{R_2}=G_3 X_2^T\approx
\begin{bmatrix}1.010310&-0.012059\\41.254309&-0.492423\end{bmatrix}.
$$

曲率只出现在左下角，所以取 41.254309。用同样的方法继续向前，可得前面左下角的梯度为 44.715753。两面在处方中联动，不能只读其中一项。

## 4　多条光线共享曲率时，梯度怎样汇总

单条光线瞄准原点的损失不适合直接用于离轴成像，否则优化器会把不同视场都往轴上拉。实验给每个视场设置一个三色共同质心 $\mu_f$。设共有 M 条等权光线，像面落点为 $Q_i$。

$$
J=\frac1M\sum_i\|Q_i-\mu_{f(i)}\|^2,\qquad
\frac{\partial J}{\partial Q_i}=\frac2M(Q_i-\mu_{f(i)}).
$$

质心也随参数变化。求导后，所有乘以同一质心导数的项相加，恰好包含 $\sum_{i\in f}(Q_i-\mu_f)=0$，所以消掉了。三个颜色共用质心可保留横向色差。若每个颜色各自去质心，颜色之间的整体偏移就会消失。

同一曲率影响所有光线，梯度要对所有光线相加。实验 01 还有一个依赖：为固定焦距，后曲率 $c_2$ 随前曲率 $c_1$ 变化。

$$
\frac{dJ}{dc_1}=
\frac{\partial J}{\partial c_1}+
\frac{\partial J}{\partial c_2}\frac{dc_2}{dc_1}.
$$

打开[交互实验室](../../MapleRay-Lab.html)，选第一帧，在“梯度如何汇总”中检查两条路径的和。试着换一条入瞳光线，观察哪一列发生变化。

### 处方算例 · 用 PyTorch 验证两条曲率路径

在对称初始点，固定焦距的约束给出 $dc_2/dc_1=1$。两界面的折射率差符号相反，合计梯度为 $(41.254309-44.715753)(1.51679844-1)\approx-1.788869$。这是这一条光线的损失梯度。

~~~pycon
>>> from optics import Setup
>>> from paraxial import layers
>>> s = Setup()
>>> c1 = c.new_tensor(1/45, requires_grad=True)
>>> gap = c.new_tensor(40.8333218046367, requires_grad=True)
>>> mats = layers(s, c1, gap)
>>> v = c.new_tensor([5., 0.])
>>> for layer in mats:
...     v = layer[1] @ v
>>> dc, dg, front, rear = torch.autograd.grad(.5*v[0]**2, [c1, gap, mats[0], mats[2]])
>>> print([round(z.item(), 6) for z in (front[1,1,0], rear[1,1,0], dc, dg)])
[44.715753, 41.254309, -1.788869, -0.023662]

~~~

再用实验 01 的全部光束。最佳调焦基准处，单条光线仍希望移动探测器，全部光线对 g 的梯度却相互抵消。

~~~pycon
>>> from optics import bundle, field_mse, trace
>>> rays = bundle(s, 12, 24)
>>> J = field_mse(trace(s, rays, c1, gap)).mean()
>>> dc_all, dg_all = torch.autograd.grad(J, (c1, gap))
>>> print(round(dc_all.item(), 6), abs(dg_all.item()) < 1e-12)
-0.774284 True

~~~

这里换用了实验的精确追迹与全光束 J，不能将单条近轴光线的数值直接乘以光线总数。

**练习**　若学习率改为 0.001，仍沿负梯度更新，损失一定会降吗？

**答案**　曲率会跳到 0.052，像高变成 −2.16 mm。梯度告诉我们局部方向，步长仍需选择。实验用 L-BFGS 配合线搜索选择步长，一轮可能试算多个候选点。

[上一章](01-rays.md)　·　[求解器源码](../../experiment.py)　·　[下一章：走出近轴条件 →](03-surfaces.md)
