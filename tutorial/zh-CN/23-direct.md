**中文** · [English](../en/23-direct.md)

# 23　省掉幂系数表后，如何直接求导？

[实验 18](../../reports/18-direct.md)保留控制高度、节点、开放点索引和反传光路。省去的是每个单元的 16 个双三次幂系数。先用[第 22 章](22-sparse.md)的三个开放点做一次计算。

## 1　控制高度可以直接使用

取 8×8 教学网格的单元 (1,1)，用 $Q_{ij}=i+j$ mm 填入局部 4×4 高度表。局部行列从零开始，分别沿 x 和 y。矩阵 M 的行按常数到三次幂排列，列对应四个控制点。中点横纵幂向量都是 $T=[1,1/2,1/4,1/8]$。

$$
Q=\begin{bmatrix}0&1&2&3\\1&2&3&4\\2&3&4&5\\3&4&5&6\end{bmatrix},
\quad M=\frac16\begin{bmatrix}1&4&1&0\\-3&0&3&0\\3&-6&3&0\\-1&3&-3&1\end{bmatrix}.
$$

按第 19 章可先存 $A=MQM^T$，也可先算 $b=TM$，再读 16 个控制高度。两者在这里都给出 3 mm。

```pycon
>>> import torch
>>> from sparse_trace import masks
>>> x = torch.arange(4,dtype=torch.float64)
>>> Q = x[:,None]+x[None,:]
>>> M = x.new_tensor([[1,4,1,0],[-3,0,3,0],[3,-6,3,0],[-1,3,-3,1]])/6
>>> T = .5**x
>>> b = T@M
>>> round(float(b@Q@b),8),round(float(T@(M@Q@M.T)@T),8)
(3.0, 3.0)

```

## 2　直接向三个梯度位置累加

假设单元物理宽度为 1 mm，教学目标为高度加上 0.2 mm 乘横向斜率。令 $b'_x=[0,1,1,3/4]M$，则第 i 行第 j 列贡献为 $(b_i+0.2b'_{x,i})b_j$。只写开放点，不生成幂系数梯度。

```pycon
>>> db = x.new_tensor([0,1,1,.75])@M
>>> slots,active = masks(8,torch.tensor([27,28,35]))
>>> local = slots.view(6,8,8)[0,1:5,1:5]
>>> i,j = torch.where(local>=0)
>>> grad = x.new_zeros(3)
>>> _ = grad.index_add_(0,local[i,j].long(),(b[i]+.2*db[i])*b[j])
>>> q = Q.clone().requires_grad_()
>>> loss = b@q@b+.2*(db@q@b)
>>> ref, = torch.autograd.grad(loss,q)
>>> torch.testing.assert_close(grad,ref[i,j])
>>> [round(t,6) for t in grad.tolist()]
[0.289497, 0.012587, 0.021962]

```

真实追迹的三个权重来自交点与法线的上游梯度。非均匀网格还要用各自的基矩阵和物理宽度。直接路径需要在反传结束前保持控制表不变。

## 3　存储和速度的取舍

六面 512 档的单份系数表占 189.76 MiB。直接路径仍保留六张控制表和稀疏映射。

```pycon
>>> round(6*509**2*16*8/2**20,2),6*512**2*8/2**20
(189.76, 12.0)

```

**练习**　若只开放一个局部块，且每次都要追迹很多光线，去掉缓存一定会提速吗？

**答案**　不一定。局部更新可以复用绝大部分系数，直接路径每次求交都要计算权重。实验中加密均匀光束、集中开放 64 点时，D 约 5.07 ms，F 约 7.07 ms。

[上一章](22-sparse.md) · [稀疏接口](../../sparse_trace.py) · [内核](../../trace_kernel.cu) · [目录](README.md) · [下一章](24-order.md)
