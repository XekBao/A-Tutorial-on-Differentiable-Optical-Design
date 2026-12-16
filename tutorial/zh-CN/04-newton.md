[教程目录](README.md)　/　04　·　**中文** | [English](../en/04-newton.md)

# 只在交点处求导：从 Newton 到 39 个变量

**本章问题**　假设找交点用了四步。为了知道非球面系数变化时交点移动多少，反向传播是否也要穿过这四步？

先把“找到交点”和“求交点的导数”拆开。前者依赖求解算法，后者可以从交点必须满足的几何约束推出。

## 1　把三维求交变成一元方程

将坐标移到当前面顶点，光线为 $H(t)=q+tD$。实验 03 的曲面用弧矢函数表示，令 $r^2=x^2+y^2$，$v=(r/10\,\mathrm{mm})^2$。

$$
s(r^2)=\frac{cr^2}{1+\sqrt{1-(1+k)c^2r^2}}+
a_4v^2+a_6v^3+a_8v^4+a_{10}v^5.
$$

这四个 a 是在半径 10 mm 处每一项贡献的弧矢，单位为 mm。若以 mm 为长度单位，传统系数 $A_4=a_4/10^4$。直接把 a 填进常规镜头处方会严重放大高阶项。

定义残差 $F=H_z-s(H_x^2+H_y^2)$。交点满足 $F=0$。从顶点平面距离 $t_0=-q_z/D_z$ 出发，用当前切线估算下一个根。

$$
t_{j+1}=t_j-\frac{F(t_j)}{F_t(t_j)},\quad
F_t=\nabla_H F\cdot D,\quad
\nabla_H F=(-2H_xs',-2H_ys',1).
$$

这里 $s'$ 是对 $r^2$ 的导数。`triplet.residual` 返回 F 和**未归一化**的空间梯度。求 Newton 步长时要用原始梯度，计算折射时才将其归一化。否则分母会丢失比例。

### 处方算例 · 把 Newton 每一行算出来

取实验 03 的第一面，使用[第 6 章](06-skew-ray.md)的斜光线。从 $q=(4,7,-10)^T$ 发射，$D$ 由 $(0.06,-0.035,1)^T$ 归一化。每一行将最后一列作为下一行的输入。

| 更新 | t / mm | 残差 F / mm | 方向导数 $F_t$ | 新 t / mm |
|---|---:|---:|---:|---:|
| 1 | 10.024095969 | −0.827824475 | 0.996491085 | 10.854835438 |
| 2 | 10.854835438 | −0.000042451 | 0.996388883 | 10.854878043 |
| 3 | 10.854878043 | −1.13 × 10⁻¹³ | 0.996388878 | 10.854878043 |

第一步的负号表示光线在顶点平面时还没碰到弧面。末行的 t 就是第 6 章 $T_1$ 中第 (1,4)、(2,5)、(3,6) 格的值。这里求的是单条光线，整批光线会等残差最大的样本也达到容差。

## 2　如何绕过迭代历史

交点处有 $F(t^*(\theta),\theta)=0$。对任意输入参数求全导数，

$$
F_t\frac{dt^*}{d\theta}+F_\theta=0
\quad\Longrightarrow\quad
\boxed{\frac{dt^*}{d\theta}=-\frac{F_\theta}{F_t}}.
$$

$F_\theta$ 是固定 t 时的偏导。这里的参数可以是曲率、上游一面的空气间隔，甚至是入射方向的一个分量。只要它影响残差，计算图就能沿这条路径回传。

**量纲检查**　取简单的 $s=A_4r^4$。轴向平行入射时 $D_z=1$，横向坐标不变，故 $F_t=1$，$F_{A_4}=-r^4$。高度 5 mm 的光线遇到 $A_4$ 增加 $10^{-6}$ mm⁻³，交点沿轴移动 $625\times10^{-6}$ mm，即 0.625 µm。

如果根没有收敛，或者 $F_t$ 接近零，隐式公式就不可靠。多根之间切换时还要核对前后是否命中了同一支曲面。实验对失效光线报错，不能用删除失败光线的方法改善损失。

### 处方算例 · 交点的 3×3 雅可比怎么填

同一交点处 $a=\nabla_H F=(-0.119097,-0.169589,1)^T$。先让入射起点改变，方向和面型固定。由 $H=q+tD$ 和 $dt/dq=-a^T/(a^TD)$ 得

$$
J_q=\frac{\partial H}{\partial q}
=I-\frac{Da^T}{a^TD}
\approx\begin{bmatrix}
1.007155&0.010188&-0.060073\\
-0.004173&0.994057&0.035042\\
0.119242&0.169795&-0.001212
\end{bmatrix}.
$$

第 i 行是交点的第 i 个输出坐标，第 j 列是起点的第 j 个输入坐标。先在对角线写 1、其他位置写 0，再逐格减去 $D_i a_j/0.996388878$。例如将起点沿 x 移动 1 µm，交点的 z 约增加 0.119 µm。若只沿原射线移动起点，则 $J_q D=0$，因为几何直线没有变化。

~~~pycon
>>> import torch
>>> from triplet import initial, prescription, intersect, residual
>>> face = prescription(initial())[0][0]
>>> q = face.new_tensor([4., 7., -10.])
>>> D = face.new_tensor([.06, -.035, 1.])
>>> D = D / D.norm()
>>> H, _ = intersect(q, D, face, True)
>>> _, normal = residual(H, face)
>>> Jq = torch.eye(3, dtype=q.dtype) - torch.outer(D, normal)/(normal @ D)
>>> actual = torch.autograd.functional.jacobian(lambda p: intersect(p, D, face, True)[0], q)
>>> torch.testing.assert_close(actual, Jq)
>>> print(round(Jq[2, 0].item(), 6), (Jq @ D).norm().item() < 1e-12)
0.119242 True

~~~

这个矩阵把**输入扰动**传到交点。第 6 章的 6×6 矩阵则把**光线状态**传到下一层。两者的用途不同。

## 3　理解 detach 的三个步骤

[triplet.py](../../triplet.py) 的 `intersect` 用以下方式把一阶导数接回计算图。这里摘录函数内部逻辑，变量由调用方提供。

~~~python
with torch.no_grad():
    t = newton(q, d, face, stats)
err, n = residual(q + t*d, face)
t = t - (err - err.detach()) / dot(n, d).detach()
~~~

1. 关闭梯度记录求出距离。这样迭代中的张量不用保留到反向阶段。
2. 在根处重新计算残差。这时 t 固定，q、D 和面型系数仍然可求导。
3. `err - err.detach()` 的值为零，导数与 err 相同。分母取当前 $F_t$ 的值。前向距离保持原样，反向得到 $-F_\theta/F_t$。

最后用修正后的 t 重新构造 H 和单位法向。如果直接返回关闭梯度时算出的交点，交点移动的梯度就丢了。此技巧针对一阶导数，不能直接据此计算正确的二阶导数。

### 先用一个可手算的根验算

令 $F=t^2-a$，取 $a=9$ 的正根。预期导数为 $1/(2t)=1/6$。

~~~pycon
>>> import torch
>>> a = torch.tensor(9., dtype=torch.float64, requires_grad=True)
>>> with torch.no_grad():
...     t = a.sqrt()
>>> err = t.square() - a
>>> root = t - (err - err.detach()) / (2*t).detach()
>>> grad, = torch.autograd.grad(root, a)
>>> print(root.item(), round(grad.item(), 6))
3.0 0.166667

~~~

## 4　换成三片镜头，核对所有变量

六个表面，每面有曲率、圆锥常数、四个偶次项，共 36 项。加上两段空气间隔和末面至像面距离，得到 39 项。`initial()` 返回的零向量表示从初始处方开始。物理量由 `prescription` 映射为 $p=p_0+s\tanh x$。

因此程序返回的无量纲参数梯度为 $dL/dx=(dL/dp)s(1-\tanh^2x)$。靠近变量边界时，即使物理灵敏度很大，优化变量梯度也可能很小。

~~~pycon
>>> from optics import bundle
>>> from triplet import S, initial, loss, optimize
>>> torch.set_num_threads(1)
>>> rays = bundle(S, 5, 12, rotation=.11)
>>> x = initial().requires_grad_()
>>> stats = []
>>> a, = torch.autograd.grad(loss(x, rays, False, stats), x)
>>> b, = torch.autograd.grad(loss(x, rays, True), x)
>>> print(b.numel(), len(stats), min(stats) > 1)
39 6 True
>>> torch.testing.assert_close(a, b, rtol=1e-8, atol=1e-10)

~~~

这里 `False` 将 Newton 步骤全部展开，`True` 在根处使用隐式微分。两条路径共用同一个折射公式。`stats` 按面记录整批光线的更新次数。

两个程序给出相同梯度时，仍要排除共同错误。选第一面四阶项对应的变量 `x[2]`，用独立的中心差分检查方向和大小。

~~~pycon
>>> h = torch.zeros_like(x)
>>> h[2] = 1e-5
>>> with torch.no_grad():
...     fd = (loss(x+h, rays, False) - loss(x-h, rays, False)) / 2e-5
>>> torch.testing.assert_close(fd, b[2], atol=1e-7, rtol=2e-5)

~~~

扰动的是处方参数。光线没有重新随机采样。中心差分只用于验算，两次扰动的计算不参与优化。

### 处方算例 · 39 个梯度对应哪些格子？

将 `x[:36]` 排成 6 × 6 参数表，行表示面，列依次表示 $c,k,a_4,a_6,a_8,a_{10}$。在初始处方上，第一行为 $(0.025,-0.3,0.014,-0.006,0.002,-0.0005)$，第二行为 $(-1/60,-0.3,-0.014,0.006,-0.002,0.0005)$。其余四行按相同规则填入相应面数据。

这张表负责存参数，不直接乘光线。第 1 行第 3 列对应 `x[2]`。在初始点，增加 0.001 个优化变量单位会使 $a_4$ 约增加 0.00004 mm。对上一节那条斜光线，$dt/da_4=v^2/F_t\approx0.430021$，所以交点沿射线约移动 0.0172 µm。后面还有法向变化与其他光学面，完整损失梯度会继续把这些贡献相加。

## 5　跑一次小优化

实验用 $L=100J+(f-f_0)^2$，其中 $J$ 是三色共同质心下的均方半径，第二项是焦距偏离初值的惩罚。权重由实验选定。它允许焦距小幅改变，与实验 01 直接解出后曲率的硬约束不同。

~~~pycon
>>> fitted, history = optimize(rays, implicit=True, iterations=4)
>>> print(bool(loss(fitted, rays, True) < loss(initial(), rays, True)))
True
>>> print(bool(torch.isfinite(fitted).all()))
True

~~~

`optimize` 中的 `closure` 每次清除旧梯度，追迹全部光线，求损失，再调用 `backward()`。线搜索会反复调用它，所以 `history` 记录所有试算，最后一个试探点未必是最终接收点。请使用返回的 `fitted` 复测。

[完整实验 03](../../reports/03-newton.md)用 2,592 条训练光线、30 步优化、31,104 条复测光线。两种方法都得到 43.72 µm。稠密光束的反向耗时从 170.91 ms 降至 82.09 ms，前向则从 113.43 ms 增至 118.78 ms。求根工作仍在，节省的是迭代历史的反向计算与保存。

**练习**　为什么球面实验没有出现同样的提速？

**答案**　球面有解析交点，原程序无需记录反复求根的历史。换成隐式反传仍有构造局部导数的成本。比较优化方案时要同时测前向、反向和完整求解时间。

[上一章](03-surfaces.md)　·　[计时与梯度验证源码](../../run_triplet.py)　·　[返回目录](README.md)
[下一章：自由空间和孔径 →](05-apertures.md)
