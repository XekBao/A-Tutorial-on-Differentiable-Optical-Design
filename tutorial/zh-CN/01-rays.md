[教程目录](README.md)　/　01　·　**中文** | [English](../en/01-rays.md)

# 用矩阵追一条光线

**本章问题**　平行光在离轴 2 mm 处通过一个曲率半径 50 mm 的折射面，进入折射率 1.5 的介质。探测器位于介质内，距顶点 120 mm。光线在探测器上落在哪里？

先算一个近轴答案。下一章我们再把光线往轴上移。

## 1　选对光线状态

在子午面里，记录高度 $y$ 和倾角 $\theta$ 就能描述一条直线。我们把第二项改成约化角度 $u=n\theta$，以便把两个介质的折射率放进同一个方程。

$$
X=\begin{bmatrix}y\\u\end{bmatrix}
$$

沿 z 轴向右传播，高度向上为正。向下倾斜的光线有负的 $u$。每次构建矩阵，先问两个问题：输出高度由哪些输入决定？输出角度呢？这两行答案就是矩阵的两行。

## 2　传播只改变高度

沿轴走 $d$，实际高度增量为 $d\tan\theta$。在小角度下用 $\theta$ 代替 $\tan\theta$，代入 $\theta=u/n$。

$$
\begin{aligned}
y' &= 1\cdot y+(d/n)\cdot u\\
u' &= 0\cdot y+1\cdot u
\end{aligned}
\qquad\Longrightarrow\qquad
T=\begin{bmatrix}1&d/n\\0&1\end{bmatrix}
$$

用量纲检查：$d/n$ 具有长度单位，乘约化角度得到高度增量。在本例里 $d/n=120/1.5=80$ mm。

### 处方算例 · 玻璃内的传播矩阵

用[实验 01](../../reports/01-singlet.md)的初始 N-BK7 单片。选 d 线，$n=1.51679844$，中心厚度 5 mm。第一面折射后的状态取 $(5,-0.05742205)^T$，下一节算它的来源。

$$
T_g=\begin{bmatrix}1&5/1.51679844\\0&1\end{bmatrix}
=\begin{bmatrix}1&3.296417\\0&1\end{bmatrix},\quad
T_g\begin{bmatrix}5\\-0.05742205\end{bmatrix}
\approx\begin{bmatrix}4.810713\\-0.05742205\end{bmatrix}.
$$

第一列表示初始高度增加 1 mm 的影响。第二列表示约化角度每增加一个单位，高度增加 3.296417 mm，约化角度原样保留。光线在玻璃里向下走了 0.189287 mm。

## 3　近轴折射只改变约化角度

曲率 $c=1/R$。在正曲率面的上半部，指向出射侧的法线向下倾斜，近轴倾角 $\alpha\simeq-cy$。斯涅尔定律中的角度相对法线测量，因此

$$
n_1(\theta_1-\alpha)=n_2(\theta_2-\alpha).
$$

整理即得 $u_2=u_1-(n_2-n_1)cy$。在顶点面近似中高度不变。

$$
R_s=\begin{bmatrix}1&0\\-(n_2-n_1)c&1\end{bmatrix}
$$

对本例，$c=0.02$ mm⁻¹，左下角为 $-0.01$ mm⁻¹。若上半部的平行光折射后继续向上走，应先检查法线和曲率符号。

### 处方算例 · 前后两面为什么填相同的数？

同一片镜片的半径分别为 +45、−45 mm。前面空气进玻璃，后面玻璃进空气。把材料顺序和曲率符号分别代入：

$$
(R_1)_{21}=-\frac{1.51679844-1}{45},\qquad
(R_2)_{21}=-\frac{1-1.51679844}{-45}.
$$

两次都是 −0.01148441 mm⁻¹。入射光线高度 5 mm，方向平行于轴。前表面把高度映射成向下的约化角度。

$$
R_1X_0=\begin{bmatrix}1&0\\-0.01148441&1\end{bmatrix}
\begin{bmatrix}5\\0\end{bmatrix}
=\begin{bmatrix}5\\-0.05742205\end{bmatrix}.
$$

这里第一行保持高度，第二行第一项负责弯折，第二项保留先前的倾斜。两个面的矩阵相同，但第二面接收到的高度和方向已经不同。

## 4　先折射，再传播

$$
\underbrace{\begin{bmatrix}2\\0\end{bmatrix}}_{\text{入射}}
\;\xrightarrow{R_s}\;
\underbrace{\begin{bmatrix}2\\-0.02\end{bmatrix}}_{\text{折射后}}
\;\xrightarrow{T}\;
\underbrace{\begin{bmatrix}0.4\\-0.02\end{bmatrix}}_{\text{探测器}}
$$

答案是 **光轴上方 0.4 mm**。写成一个式子就是 $X_2=T R_s X_0$。使用列向量时，最先经过的元件紧挨着输入，放在乘积右侧。

~~~pycon
>>> import torch
>>> X = torch.tensor([2., 0.], dtype=torch.float64)
>>> R = X.new_tensor([[1., 0.], [-.01, 1.]])
>>> T = X.new_tensor([[1., 80.], [0., 1.]])
>>> print([round(v, 5) for v in (T @ R @ X).tolist()])
[0.4, -0.02]
>>> print([round(v, 5) for v in (R @ T @ X).tolist()])
[2.0, -0.02]

~~~

第二行计算有意交换顺序。入射平行光先传播时高度不变，直到探测器才发生折射，当然来不及改变像高。矩阵乘法的顺序决定了实际光路。

## 5　从一条光线到 2,592 条

真实追迹将位置和方向分开存储。`P[..., 2]` 取出全部光线的 z 坐标，`P[..., 2:]` 会保留长度为 1 的坐标轴，便于广播。

~~~pycon
>>> from optics import Setup, bundle
>>> from paraxial import propagate
>>> s = Setup()
>>> P, D = bundle(s, 12, 24)
>>> print(tuple(P.shape), tuple(D.shape))
(3, 1, 288, 3) (3, 1, 288, 3)
>>> c = P.new_tensor(1/45)
>>> Q = propagate(s, (P, D), c, P.new_tensor(41.))
>>> print(tuple(Q.shape))
(3, 3, 288, 2)

~~~

这里已切换到实验 01 的双凸单片。第一维是视场，第三维是 12 个等面积环 × 24 个方位角。发射时三色光线共用几何状态，第二维只需存 1 份。不同波长的折射矩阵参与计算后，这一维广播成 3。最后每条光线返回像面坐标 $(x,y)$。

在 [paraxial.py](../../paraxial.py) 的 `propagate` 中，状态最后两维是 2 × 2。第一个 2 表示高度和约化角度，第二个 2 表示两个横向方向。一次左乘同时处理 x 和 y。

### 处方算例 · 用四个矩阵复查中间状态

采用实验 01 的最佳调焦基准间隔 40.833322 mm。前两层刚刚算过，再乘后两层：

$$
X_3=\begin{bmatrix}1&0\\-0.01148441&1\end{bmatrix}
\begin{bmatrix}4.810713\\-0.05742205\end{bmatrix}
\approx\begin{bmatrix}4.810713\\-0.11267025\end{bmatrix},
\quad
X_4=\begin{bmatrix}1&40.833322\\0&1\end{bmatrix}X_3
\approx\begin{bmatrix}0.210013\\-0.11267025\end{bmatrix}.
$$

~~~pycon
>>> from paraxial import layers
>>> state = P.new_tensor([5., 0.])
>>> for m in layers(s, c, P.new_tensor(40.8333218046367)):
...     state = m[1] @ state
...     print([round(v, 6) for v in state.tolist()])
[5.0, -0.057422]
[4.810713, -0.057422]
[4.810713, -0.11267]
[0.210013, -0.11267]

~~~

`m[1]` 选第二个波长。0.210013 mm 是这条光线在近轴模型下的像高。报告里的 RMS 还需要对全光束去质心并求均方根。

**练习**　保持折射面不变，把探测器移到哪里可以接住轴上交点？

**答案**　解 $0=2+(d/1.5)(-0.02)$ 得 $d=150$ mm。想让探测器留在 120 mm 处，就要改曲率。下一章手算怎么改。

[光束生成源码](../../optics.py)　·　[下一章：从像面反推曲率 →](02-backward.md)
