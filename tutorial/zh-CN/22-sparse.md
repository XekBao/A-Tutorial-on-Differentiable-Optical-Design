**中文** · [English](../en/22-sparse.md)

# 22　只开放三个控制点时，梯度写到哪里？

[第 21 章](21-adaptive.md)只刷新局部系数。[实验 17](../../reports/17-sparse.md)进一步让优化器只接收开放点的梯度。实际测试每面 512×512，本章先用 8×8 教学网格手算。

## 1　给开放点编号

全局索引为 $i=(fK+r)K+c$，面、行、列都从 0 开始。第一面的 (3,3)、(3,4)、(4,3) 对应 27、28、35。将它们依次映射到长度为 3 的梯度向量。其余位置标为 −1。

```pycon
>>> import torch
>>> from sparse_trace import masks
>>> ids = torch.tensor([27,28,35])
>>> slots,active = masks(8,ids)
>>> patch = slots.view(6,8,8)[0,1:5,1:5]
>>> patch.tolist()
[[-1, -1, -1, -1], [-1, -1, -1, -1], [-1, -1, 0, 1], [-1, -1, 2, -1]]

```

这张 4×4 表行列分别对应原网格的 1 到 4 行和 1 到 4 列，元素是梯度写入位置。单元标记 $H_{ij}$ 由该块是否含有非负编号决定。每面 5×5 格，第一面只有最后一格不受影响。

$$
H_{ij}=\max_{0\le a,b<4}\mathbf{1}[s_{i+a,j+b}\ge0],\qquad
H=\begin{bmatrix}
1&1&1&1&1\\1&1&1&1&1\\1&1&1&1&1\\1&1&1&1&1\\1&1&1&1&0
\end{bmatrix}.
$$

```pycon
>>> active.sum().item(), active[0,4,4].item()
(24, 0)

```

## 2　直接累加到三个位置

取单元 (1,1) 的中点，两个轴的均匀三次基函数权重都是 $b=[1,23,23,1]^T/48$。用固定坐标的曲面高度作目标，局部导数矩阵是 $bb^T$。只读取刚才编号为 0、1、2 的位置。

$$
g=\frac{1}{2304}[529,23,23]^T.
$$

```pycon
>>> b = torch.tensor([1.,23.,23.,1.],dtype=torch.float64)/48
>>> keep = patch>=0
>>> g = b.new_zeros(3)
>>> _ = g.index_add_(0,patch[keep].long(),torch.outer(b,b)[keep])
>>> (g*2304).round().int().tolist()
[529, 23, 23]

```

真实追迹还需要交点移动和法线变化的贡献，详见[第 16 章](16-kernel.md)。若当前格没有开放高度，可以跳过这里的参数写入，仍须把光线位置和方向的梯度传回前面的元件。

## 3　同样的开放数量为何耗时不同？

读取实验 17 的加密均匀网格数据。六面共开放 65,536 个点，统计包含开放点的单元数量及光线交点覆盖百分比。

```pycon
>>> import json, sparse_trace
>>> from pathlib import Path
>>> path = Path(sparse_trace.__file__).parent/'reports/data/sparse.json'
>>> cases = json.loads(path.read_text(encoding='utf8'))['grids']['uniform'][1]['cases']
>>> def coverage(kind):
...     row = next(r for r in cases[kind] if r['count']==65536)
...     return row['cells'], round(100*row['hit_fraction'],2)
>>> coverage('cluster'), coverage('random')
((69874, 8.15), (767557, 49.75))

```

**练习**　若同一个控制点出现在两个交点的局部块中，第二次写入能否覆盖第一次？

**答案**　不能。两次贡献都要相加。上例若有两个相同的中点查询且上游权重均为 1，首项为 $1058/2304$。CUDA 使用原子加法处理并发写入。

[上一章](21-adaptive.md) · [映射](../../sparse_trace.py) · [内核](../../trace_kernel.cu) · [目录](README.md) · [下一章](23-direct.md)
