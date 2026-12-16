[教程目录](README.md)　/　05　·　**中文** | [English](../en/05-apertures.md)

# 自由空间和孔径：光线走多远，哪些光线能通过？

设光从一片镜片出射，在空气里走向一个圆孔。可以把它拆成三步：先传播到孔径所在平面，再判断是否通过，最后在探测器上评价成像与通光率。

本章是独立的教学算例。实验 01–03 对裁光直接报错，尚未接入本章的软孔径方法。

## 1　为什么在代码里找不到自由空间的大矩阵？

给定沿光线的几何距离 t，均匀介质中的状态满足

$$
\begin{bmatrix}P'\\D'\end{bmatrix}
=\begin{bmatrix}I_3&tI_3\\0&I_3\end{bmatrix}
\begin{bmatrix}P\\D\end{bmatrix}
=\begin{bmatrix}P+tD\\D\end{bmatrix}.
$$

只更新位置就能得到相同结果。若目标是相距 d 的平行平面，方向为单位向量，则 $t=d/D_z$。只有沿轴光线才有 $t=d$。倾角 30° 的光走到前方 10 mm 的平面，实际走了约 11.547 mm。

~~~pycon
>>> import torch
>>> P = torch.zeros(3, dtype=torch.float64)
>>> D = P.new_tensor([0., .5, 3**.5/2])
>>> d = P.new_tensor(10., requires_grad=True)
>>> t = d / D[2]
>>> I = torch.eye(3, dtype=P.dtype)
>>> M = torch.cat([torch.cat([I, t*I], 1), torch.cat([0*I, I], 1)], 0)
>>> state = M @ torch.cat([P, D])
>>> torch.testing.assert_close(state[:3], P+t*D)
>>> print(round(t.item(), 3), round(state[1].item(), 3))
11.547 5.774
>>> print(round(torch.autograd.grad(state[1], d)[0].item(), 6))
0.57735

~~~

最后一个数是 $\partial y'/\partial d=D_y/D_z=\tan30^\circ$。把孔径向前移 1 mm，光线在孔径上的高度约增加 0.577 mm。这个导数没有用小角度近似。

### 哪种状态能共享同一个传播矩阵？

若两个平面都垂直于 z 轴，选取斜率 $p=D_y/D_z$，在均匀介质内有

$$
\begin{bmatrix}y'\\p'\end{bmatrix}
=\begin{bmatrix}1&d\\0&1\end{bmatrix}
\begin{bmatrix}y\\p\end{bmatrix}.
$$

**这是精确的二维线性传播**，适用于所有能向前穿过这两个平面的光线。与第 1 章的区别在于使用真实斜率而非约化角度。换成曲面后，各条光线的轴向交点不再相同。改用斜率也不能让曲面折射变成固定线性层。

在 [triplet.py](../../triplet.py) 中，`q = h - distance*axis` 将坐标原点平移到下一面顶点。真正的传播包含在下一次求交的 `q + t*d` 里。这里代码变量 `d` 表示方向向量，对应公式中的大写 D。若额外再传播一段片间距，就会重复计算。

## 2　如果传播的是复光场呢？

标量波动光学中，固定波长的平面复光场可看作一大列复数。均匀介质中的平面间传播可以写成线性算子。以角谱法为例，采用正向相位 $e^{ik_zd}$ 约定，

$$
U_d=\mathcal F^{-1}\!\left[H_d\,\mathcal F(U_0)\right],
\quad H_d=\exp(i k_z d),\quad
k_z=\sqrt{(2\pi n/\lambda_0)^2-k_x^2-k_y^2}.
$$

这里 $\lambda_0$ 是真空波长，$k_x,k_y$ 是横向角空间频率。倏逝分量取向前衰减的根。离散后矩阵形式为 $F^{-1}\operatorname{diag}(H_d)F$。实现时通常用 FFT、逐点乘法、逆 FFT。相位因子对距离的导数为 $ik_zH_d$。传播会混合不同位置的场值，采样间距和窗口也会影响结果。这条路径仅用于理解模型差别，当前实验只执行几何追迹。

### 物理算例 · 一段空气传播怎样填复数矩阵

取波长 0.5 µm、空气折射率 1、传播距离 1 µm。为便于手算，只取周期为 1 µm 的两个横向采样点，傅里叶频率选 0 和 −1 周期/µm。它们的纵向波数分别是 $4\pi$ 与 $2\pi\sqrt3$ rad/µm。记 $h=\exp(i2\pi\sqrt3)$。

$$
F=\begin{bmatrix}1&1\\1&-1\end{bmatrix},\quad
H=\begin{bmatrix}1&0\\0&h\end{bmatrix},\quad
A=F^{-1}HF=\frac12\begin{bmatrix}1+h&1-h\\1-h&1+h\end{bmatrix}.
$$

F 的第一行取两点之和，第二行取两点之差。H 对角线分别乘两种空间频率积累的相位，非对角线为零，表示均匀介质中这两个频率分量互不耦合。A 的第一列就是输入场 $(1,0)^T$ 的输出。

~~~pycon
>>> import math
>>> F = torch.tensor([[1., 1.], [1., -1.]], dtype=torch.complex128)
>>> H = torch.diag(torch.exp(1j * torch.tensor([4*math.pi, 2*math.pi*math.sqrt(3)], dtype=torch.float64)))
>>> A = F.conj().T @ H @ F / 2
>>> print([round(v, 4) for v in A[:, 0].abs().square().tolist()])
[0.4437, 0.5563]
>>> torch.testing.assert_close(A.conj().T @ A, torch.eye(2, dtype=A.dtype))

~~~

两点总强度为 1，初始只亮一个点的光场已发生重新分布。这个两点周期模型用于核对相位和矩阵填法，不能用来预测实际镜头的衍射斑。

## 3　硬裁光的梯度去了哪里？

沿用第 1 节的例子，若圆孔半径为 5.5 mm，这条光线在孔径平面上距离轴线 5.774 mm，因而被挡住。若把孔径向光源移动 1 mm，它又能通过。光线高度随距离连续变化，但这条光线的通过状态会突然改变。

假设采样光线在圆孔处的径向距离为 $r_i$，孔半径为 a。硬通过权重为 $w_i=\mathbf 1[r_i\le a]$。对固定的有限样本，权重在边缘之外局部恒定，边缘处不连续。PyTorch 的布尔比较不建立对 a 的梯度路径。通过的光线仍可对其位置求导，丢失的是通光集合变化的影响。

连续光束则可能有平滑的通光率。例如半径 b 的均匀圆形光束被同心圆孔限制，当 $0<a<b$ 时，通光率为 $a^2/b^2$，导数是 $2a/b^2$。单条离散光线的硬判断无法直接给出这个面积导数。

## 4　为什么只优化光斑会诱发裁光？

取三条等功率光线，前两条落在像面中央附近，第三条偏得较远。挡住第三条，RMS 会明显缩小，同时损失三分之一的能量。

~~~pycon
>>> r = P.new_tensor([1., 3., 5.])
>>> y = P.new_tensor([-.1, .1, 1.])
>>> def measure(w):
...     center = (w*y).sum()/w.sum()
...     mse = (w*(y-center).square()).sum()/w.sum()
...     return mse, w.mean()
>>> for radius in (6., 4.):
...     mse, throughput = measure((r <= radius).double())
...     print(round(mse.sqrt().item(), 3), round(throughput.item(), 3))
0.478 1.0
0.1 0.667

~~~

这里假设每条光线初始权重相等且至少一条通过。真实系统要按入射功率和瞳面采样权重归一化，单独报告各场色的通光率。全遮挡意味着没有可测的光斑，不能把它记为零误差。

## 5　优化时可以怎样处理？

如果设计要求整束无遮挡，可用每条光线到孔径边缘的有符号余量 $a-r_i$ 构造约束。若设计允许渐晕，可在优化阶段用平滑的透射权重近似硬边。

$$
w_i=\sigma((a-r_i)/\epsilon),\qquad
\frac{\partial w_i}{\partial a}=\frac{w_i(1-w_i)}{\epsilon}.
$$

$\epsilon$ 与半径同单位。越小，变化越集中在边缘，越需要在边缘附近有足够样本。下例把 90% 作为教学用的最低通光率，罚项权重也仅用于演示。

~~~pycon
>>> a = P.new_tensor(5., requires_grad=True)
>>> w = torch.sigmoid((a-r)/.2)
>>> mse, throughput = measure(w)
>>> penalty = 10 * torch.relu(.9-throughput).square()
>>> spot_grad, = torch.autograd.grad(mse, a, retain_graph=True)
>>> total_grad, = torch.autograd.grad(mse + penalty, a)
>>> print(spot_grad.item() > 0, total_grad.item() < 0)
True True

~~~

第一项为正，说明只最小化光斑时，负梯度会推动孔径缩小。加入通光罚项后，该点的总梯度为负，更新方向反转。罚项不能保证达到硬指标。最终必须恢复真实硬孔径，用更密、不同位置的独立光线复测 RMS 与通光率。未求到交点、全反射、求解器不收敛要另行诊断，不能一律算作裁光。

### 将同一束光的软边权重填进矩阵

上例 $a=5$ mm，$\epsilon=0.2$ mm。在三个半径处，sigmoid 的输入为 20、10、0。若入射功率均为 1，则

$$
M_\epsilon\approx\begin{bmatrix}
1.000000&0&0\\0&0.999955&0\\0&0&0.500000
\end{bmatrix},\quad
\frac{\partial M_\epsilon}{\partial a}\approx\begin{bmatrix}
0&0&0\\0&0.000227&0\\0&0&1.250000
\end{bmatrix}\ \mathrm{mm}^{-1}.
$$

两张表的行列都是光线编号。第三条正好在边缘，通过权重 0.5，灵敏度最大。第一条远离边缘，其导数在六位小数下显示为零。二值模型则按边界约定决定是否通过。[第 7 章](07-aperture-mask.md)用非对称开口演示同样的填法。

**练习**　若半径 b = 10 mm 的均匀圆光束通过同心圆孔 a = 5 mm，半径增加 0.1 mm，通光率变化多少？

**答案**　从 25% 变为 26.01%，增加 1.01 个百分点。用局部导数估算为 1 个百分点。可用这个简单情形检验离散采样和软边宽度的影响。

[上一章](04-newton.md)　·　[下一章：两个十阶非球面，五个 6×6 矩阵 →](06-skew-ray.md)
