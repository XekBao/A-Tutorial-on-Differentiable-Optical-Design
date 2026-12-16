**中文** · [English](../en/19-basis.md)

# 19　把三次基函数提前算进控制表

沿用[第 18 章](18-mixed.md)第一面 +8°、587.6 nm 的第 1700 号光线。[实验 14](../../reports/14-basis.md)测试四条等价路径。我们先推导权重，再把位置无关的计算移到追迹之前。

## 1　从递推到矩阵

均匀节点以间距为单位，令当前单元为 $0\le t<1$。零次只有 $N_{0,0}=1$，其余为零。Cox–de Boor 递推为

$$
N_{i,p}=\frac{t-i}{p}N_{i,p-1}+\frac{i+p+1-t}{p}N_{i+1,p-1}.
$$

一次得到 $[1-t,t]$，二次得到 $[(1-t)^2,1+2t-2t^2,t^2]/2$。三次中第二列的分子为 $(t+2)(1-t)^2+(2-t)(1+2t-2t^2)=4-6t^2+3t^3$。同样展开其余三列。矩阵行是幂次 0 至 3，列是从左到右四个控制点的权重多项式。

$$
T(t)=[1,t,t^2,t^3],\quad
M=\frac16\begin{bmatrix}
1&4&1&0\\-3&0&3&0\\3&-6&3&0\\-1&3&-3&1
\end{bmatrix},\quad B(t)=T(t)M.
$$

用实际交点计算两个局部坐标。每轴 64 个控制点给出 61 格，格宽 22/61 mm。下面比较递推与矩阵两种写法。

```pycon
>>> import torch
>>> from variable_fit import Builder
>>> from gpu_trace import DeviceSystem
>>> from fit_ray import hit
>>> m = DeviceSystem('asphere','cpu')
>>> c = Builder('cpu').build(torch.stack(m.faces),'D')
>>> h = hit(m,c[0],m.c.new_tensor(0.))
>>> q = c[0,25:29,10:14]
>>> M = q.new_tensor([[1,4,1,0],[-3,0,3,0],[3,-6,3,0],[-1,3,-3,1]])/6
>>> t = ((h[:2]+11)*61/22).frac()
>>> def T(x): return torch.stack((x**0,x,x**2,x**3))
>>> def recur(x):
...     w = {0:1.}
...     for p in (1,2,3):
...         w = {i:((x-i)*w.get(i,0)+(i+p+1-x)*w.get(i+1,0))/p for i in range(-p,1)}
...     return torch.stack(list(w.values()))
>>> u,v = T(t[0]),T(t[1])
>>> torch.testing.assert_close(recur(t[0]),u@M)
>>> def show(x): return [round(a,8) for a in x.flatten().tolist()]
>>> show(t),show(u@M)
([0.58396479, 0.05171891], [0.0120016, 0.42522213, 0.52958616, 0.03319011])

```

## 2　把矩阵乘法换个顺序

第 18 章给出的控制块 $Q$ 对应整表第 25 至 28 行、第 10 至 13 列。定义 $A=MQM^T$，则 $A_{ij}$ 是局部项 $t_x^i t_y^j$ 的系数。每个元素等于 $\sum_{kl}M_{ik}Q_{kl}M_{jl}$。

$$
A\approx\begin{bmatrix}
0.74706345&-0.06696809&0.00151394&7.77\,10^{-6}\\
-0.01796705&-6.42\,10^{-5}&3.51\,10^{-6}&-9.34\,10^{-8}\\
0.00162484&6.36\,10^{-6}&-3.33\,10^{-7}&8.6\,10^{-9}\\
1.45\,10^{-6}&-8.64\,10^{-8}&2.2\,10^{-9}&\approx 0
\end{bmatrix}.
$$

左上角是单元起点高度。只要该块控制点不变，所有落入本格的光线都能复用这张系数表。

$$
z=(T_xM)Q(T_yM)^T=T_xAT_y^T.
$$

```pycon
>>> A = M@q@M.T
>>> show(A[0])
[0.74706345, -0.06696809, 0.00151394, 7.77e-06]
>>> show(u@A@v),show((u@M)@q@(v@M))
([0.73366442], [0.73366442])

```

## 3　从系数梯度回到控制高度

固定查询位置，取局部高度为目标。幂系数的梯度是外积，变换两侧分别转置即可传回控制点。邻格共享的控制点要把贡献相加。

$$
\bar A=T_x^TT_y,\qquad \bar Q=M^T\bar A M.
$$

```pycon
>>> G = M.T@torch.outer(u,v)@M
>>> show(G[1,1])
[0.28237343]
>>> torch.testing.assert_close(G,torch.outer(u@M,v@M))

```

**练习**　为什么第 18 章同一个控制点的梯度是 0.275205？

**答案**　本章固定横纵坐标，第 18 章让交点沿光线移动。需再乘 $d_z/(d_z-z_xd_x-z_yd_y)$。两种导数对应不同的物理问题。

[上一章](18-mixed.md) · [求值](../../trace_kernel.cu) · [系数变换](../../patches.cu) · [目录](README.md) · [下一章](20-density.md)
