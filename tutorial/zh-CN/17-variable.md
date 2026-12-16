**中文** · [English](../en/17-variable.md)

# 17　只优化曲率，4096 个控制点怎样更新？

[实验 12](../../reports/12-variable.md)沿用三片镜头。选第一面曲率时，只给 Adam 一个无量纲变量 $x$，用 $c=c_0+0.0015x$ 换回实际曲率。第六面的 Newton 试探达到 10.521 mm，因此本章把采样半宽从 10.5 调到 11 mm。

```pycon
>>> import torch
>>> from gpu_trace import DeviceSystem
>>> from variable_fit import Builder, Variables
>>> m = DeviceSystem('asphere','cpu')
>>> v = Variables(m.faces,1)
>>> x = m.c.new_zeros(1,requires_grad=True)
>>> f = v.rows(x)
>>> [round(t,7) for t in f.detach()[0].tolist()]
[0.0257705, -0.6738482, -0.0206181, -0.016854, 0.0008387, -0.0003352]

```

## 1　构建一行雅可比

每个面一行处方，列顺序为 $(c,k,A_4,A_6,A_8,A_{10})$。沿用第 14 章的双轴投影 $PZP^T$。在 512 个等距中点计算单轴基函数 $B_{ij}=B_j(x_i)$，$P=B^\dagger$ 的 64 行对应控制点，512 列对应采样位置。令 $r^2=X^2+Y^2$，圆锥部分为

$$
s=\sqrt{1-(1+k)c^2r^2},\qquad z=\frac{cr^2}{1+s},\quad
z_c=\frac{r^2}{s(1+s)},\qquad z_k=\frac{cz^2}{2s}.
$$

将六张导数表分别投影并按行展平，得到 $4096\times6$ 的局部雅可比 $J$。每行对应一个控制高度，每列对应一个物理参数。在零起始索引 $(40,40)$，行号为 $40\times64+40=2600$。

$$
J_{2600,:}=\left[(PDP^T)_{40,40}\right]_{D\in(z_c,z_k,u^2,u^3,u^4,u^5)},\quad u=r^2/100
$$

$$
\approx [9.3826454,\ 0.00074482,\ 0.03467670,\ 0.00636691,\ 0.00115791,\ 0.00020856].
$$

```pycon
>>> b = Builder('cpu')
>>> b.refresh(f)
>>> row = torch.cat((b.local[1:,0,40,40],b.high[:,2600]))
>>> [round(t,8) for t in row.tolist()]
[9.38264541, 0.00074482, 0.0346767, 0.00636691, 0.00115791, 0.00020856]
>>> C = b.build(f,'E')
>>> round(C[0,40,40].item(),10)
0.2404886971

```

## 2　更新并反传

E 在锚点 $f_0$ 附近使用 $\mathrm{vec}(C)\approx\mathrm{vec}(C_0)+J(f-f_0)$。实际代码分开存放两张非线性导数表和四张共享幂基表。增加曲率 $10^{-5}$ 后，比较 D 的完整非线性投影与 E 的局部近似。

```pycon
>>> moved = v.rows(x+1e-5/.0015)
>>> [round(b.build(moved,mode)[0,40,40].item(),10) for mode in 'DE']
[0.2405825236, 0.2405825235]

```

令 $g$ 为控制高度的上游梯度，则 $\bar f=J^Tg$。只开放曲率时，$\bar x=0.0015\bar f_0$，下标 0 表示第一个分量。给控制点 2600 单位梯度，其余为零，可单独核对这一行。

```pycon
>>> gx, = torch.autograd.grad(C[0,40,40],x)
>>> round(gx.item(),9)
0.014073968
>>> torch.testing.assert_close(gx[0],.0015*row[0])

```

**练习**　实验中 E 单变量第 62 步原生梯度范数约 $8.48\times10^{-7}$，相对差 5.36%。绝对差约为多少？方向一定错了吗？

**答案**　约 $4.55\times10^{-8}$。两者同号，方向余弦为 1。接近驻点时同时检查绝对差与原生面复算的损失。

[上一章](16-kernel.md) · [拟合](../../variable_fit.py) · [优化](../../run_variable_fit.py) · [目录](README.md) · [下一章](18-mixed.md)
