**中文** · [English](../en/12-scaling.md)

# 12　4,096 个控制点如何接收光线的梯度？

沿用[上一章](11-mirror.md)的斜入射方向和偏心焦点。[实验 07](../../reports/07-scaling.md)只保留初始面的二次及以下项，在这个公共基面上加可训练的高度修正。全部修正从零开始。

$$
z_0=40+0.0012x-0.0009y-0.0046x^2+0.00015xy-0.0054y^2,\quad
F=z-z_0-\sum_j c_j B_j(x,y).
$$

## 1　五种方法在计算什么？

先用六个 XY 变量。每列灵敏度对应一个系数，顺序为 $1,u,v,u^2,uv,v^2$，其中 $u=x/10,v=y/10$。前向差分重用初始损失，中心差分取正负两侧。两者都返回损失和整个梯度，因此分别追迹 7 次和 13 次。

$$
g_j^+=\frac{L(c+h e_j)-L(c)}{h},\qquad
g_j^\pm=\frac{L(c+h e_j)-L(c-h e_j)}{2h}.
$$

~~~pycon
>>> from scaling import Mirror, METHODS
>>> import torch
>>> m = Mirror('xy2')
>>> rows = [m.compute(m.zero,k) for k in METHODS]
>>> len(rows), rows[0][1].shape, round(1000*rows[0][0].sqrt().item(),3)
(5, torch.Size([6]), 558.065)
>>> [float((g-rows[-1][1]).norm()/rows[-1][1].norm()) < 1e-8 for _,g in rows]
[False, True, True, True, True]

~~~

后三种分别展开四步 Newton、只在根处接回梯度、手写伴随。上例用伴随作快速比较，报告用外部复步长实现作独立核对。

## 2　从三维交点选出 16 个控制点

换成 64×64 三次均匀 B 样条。每轴把 21 mm 划成 61 格。用横坐标举例，整数部分选中连续四行，小数部分决定行权重。纵坐标同理选列。

$$
\xi=(x+10.5)\frac{61}{21},\quad i=\lfloor \xi\rfloor,\quad j=\lfloor(y+10.5)61/21\rfloor,\quad t=\xi-i,\quad
a(t)=\frac16\begin{bmatrix}
1&-3&3&-1\\4&0&-6&3\\1&3&3&-3\\0&0&0&1
\end{bmatrix}
\begin{bmatrix}1\\t\\t^2\\t^3\end{bmatrix}.
$$

矩阵每行对应一个相邻控制点，列是幂次。第一条光线的局部高度修正为 $a^TC_{\rm local}b$。局部矩阵每项从一维参数向量读取，下表给出从零开始的下标。

$$
K_{rs}=64(i+r)+(j+s),\quad r,s\in\{0,1,2,3\},\qquad
K=\begin{bmatrix}
2014&2015&2016&2017\\2078&2079&2080&2081\\2142&2143&2144&2145\\2206&2207&2208&2209
\end{bmatrix}.
$$

~~~pycon
>>> m = Mirror('bs64')
>>> loss, (hit,raw,n,out,length,e,hessian,basis) = m.trace(m.zero,second=True)
>>> idx,a,b,da,db = basis
>>> def six(x):
...     return [round(u,6) for u in x.tolist()]
>>> six(hit[0]), idx[0,1].tolist()
([0.22096, 0.002876, 40.000038], [2078, 2079, 2080, 2081])
>>> six(a[0]), six(b[0])
([0.105332, 0.647976, 0.246216, 0.000476], [0.019806, 0.473928, 0.484371, 0.021895])
>>> idx.unique().numel(), m.size
(2956, 4096)

~~~

## 3　单条光线怎样贡献到总梯度？

取第 2 行第 2 列。该控制点抬高时，交点沿光线前移。用上一章的隐式公式得到距离导数。

$$
\frac{\partial t_{\rm ray}}{\partial c_{2079}}
=\frac{0.647976\times0.473928}{0.976150}\approx0.314597.
$$

~~~pycon
>>> slope = raw[0] @ m.d[0]
>>> round(float(a[0,1]*b[0,1]/slope),6)
0.314597

~~~

记 $\bar t$ 为包含交点移动对法线影响的距离伴随量，$\bar r$ 为未归一化法线的伴随量。每条光线生成一个 4×4 小矩阵。第一项处理距离变化，后两项处理斜率直接变化。两个导数向量已含每毫米的尺度换算。

$$
G=\frac{\bar t}{\nabla F^Td}ab^T-\bar r_x a_x b^T-\bar r_y a b_y^T.
$$

将所有光线的局部梯度按下标相加。第 2079 号的损失导数汇集了多条光线，量纲和前面的距离导数不同。

~~~pycon
>>> _,g = m.adjoint(m.zero)
>>> round(g[2079].item(),8), g.count_nonzero().item()
(0.00424594, 2956)
>>> torch.testing.assert_close(g,m.compute(m.zero,'implicit')[1])

~~~

**练习**　未被采样的 1,140 个点是否可以永久删除？

**答案**　仅凭当前样本无法判断。圆盘外的部分支撑域可能始终无效，但增加采样或改变视场、处方都可能改变覆盖范围。用更密的独立光线验证优化结果。

[上一章](11-mirror.md) · [模型](../../scaling.py) · [基准](../../run_scaling.py) · [目录](README.md) · [下一章](13-fit.md)
