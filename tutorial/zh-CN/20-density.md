**中文** · [English](../en/20-density.md)

# 20　加密网格时，光线会读更多控制点吗？

[实验 15](../../reports/15-density.md)沿用[第 19 章](19-basis.md)的六张三次样条面。每次查询仍取 4×4 个数。网格加密会改变这些数所在的位置，以及整张表的存储和刷新成本。

## 1　跟踪同一条光线

每轴 K 个控制点对应 $K-3$ 个单元。第一面的控制矩阵 $C$ 行沿 x 轴，列沿 y 轴，元素是投影得到的控制高度，单位 mm。将交点 $h$ 换成单元索引和局部坐标。

$$
u=\frac{K-3}{22}(h_x+11,h_y+11),\quad (i,j)=\lfloor u\rfloor,\quad t=u-\lfloor u\rfloor.
$$

第 1700 号光线从 64 档的第 25 行、第 10 列附近移动到 128 档的第 52 行、第 20 列附近。每次都用新拟合的曲面重新求交。

```pycon
>>> import torch
>>> from gpu_trace import DeviceSystem
>>> from variable_fit import Builder
>>> from fit_ray import hit
>>> m = DeviceSystem('asphere','cpu')
>>> def locate(k):
...     c = Builder('cpu',k).build(torch.stack(m.faces[:1]),'D')[0]
...     h = hit(m,c,m.c.new_tensor(0.))
...     u = (h[:2]+11)*(k-3)/22
...     i,j = u.floor().long().tolist()
...     return (i,j),c[i:i+4,j:j+4].shape,round(h[2].item(),9)
>>> locate(64)
((25, 10), torch.Size([4, 4]), 0.733664416)
>>> locate(128)
((52, 20), torch.Size([4, 4]), 0.733664422)

```

## 2　估算系数缓存

每格保留第 19 章的 $A=MQM^T$，行列分别为局部 x、y 的幂次。六面双精度控制表和预计算表的字节数分别为

$$
S_C=6K^2\cdot8,\qquad S_A=6(K-3)^2\cdot16\cdot8.
$$

```pycon
>>> def mib(k):
...     return tuple(round(v/2**20,3) for v in (6*k*k*8,6*(k-3)**2*16*8))
>>> mib(64),mib(512)
((0.188, 2.725), (12.0, 189.757))

```

512 档中，单份系数表约 190 MiB。加密光束实测 D 训练增量峰值 491.38 MiB，包含中间状态和梯度，输入控制表另计。

## 3　选择可比较的梯度

两档控制点数不同。先把各自梯度传回同一组 36 个物理参数，再与解析面比较。下面直接读取归档，筛选最大落点偏差小于 0.1 μm 的加密光束结果。

```pycon
>>> import json
>>> from pathlib import Path
>>> import variable_fit
>>> path = Path(variable_fit.__file__).parent/'reports/data/density.json'
>>> cases = json.loads(path.read_text(encoding='utf8'))['cases']
>>> dense = [r for r in cases if r['rays']==331776]
>>> [r['size'] for r in dense if r['max_spot_um'] < .1]
[64, 128, 256, 512]
>>> [round(r['modes']['physical']['C']['analytic_relative'],9) for r in dense[2:4]]
[5.743e-06, 3.88e-07]

```

**练习**　若最大偏差需小于 0.01 μm，哪个实测网格最小？从 64 档加密到该档，每次查询多少数值？

**答案**　128×128，加密光束的最大偏差约 0.00659 μm。每次查询仍是 16 个值。Newton 会重复查询并可能换格。

[上一章](19-basis.md) · [扫描脚本](../../run_density.py) · [目录](README.md) · [下一章](21-adaptive.md)
