**中文** · [English](../en/24-order.md)

# 24　同为 12 阶，为什么精度不同？

取实验 19 的半径 10 mm、边缘修正量 100 µm。令 $v=(r/10)^2$，r 以 mm 计。单项和混合项的高度分别为

$$
h_s=100v^6,\qquad h_m=20(v^2+v^3+v^4+v^5+v^6).
$$

在半径 5 mm 和 10 mm 处计算高度，单位为 µm。

```pycon
>>> import torch
>>> from run_order import profiles
>>> v = torch.tensor([.25, 1.], dtype=torch.float64)
>>> rows = [(h,d) for n,f,h,d in profiles(v) if n==12]
>>> [[round(x,6) for x in (100*h).tolist()] for h,d in rows]
[[0.024414, 100.0], [1.665039, 100.0]]

```

用链式法则换算边缘斜率，100 µm 等于 0.1 mm。这里 f 表示单位边缘高度的修正函数。

$$
\frac{dh}{dr}=0.1\, f'(v)\frac{2r}{100}.
$$

```pycon
>>> [round(float(.1*d[-1]*20/100),6) for h,d in rows]
[0.12, 0.08]

```

在 64×64 直接拟合中，查阅独立验证集的误差。

```pycon
>>> import json
>>> from fit_surface import ROOT
>>> data = json.loads((ROOT/'reports/data/order_edge.json').read_text(encoding='utf8'))
>>> r = next(t for t in data['rows'] if (t['k'],t['family'],t['order'],t['mode'],t['amp_um'])==(64,'single',12,'direct',100))
>>> [round(r[k],3) for k in ('rms_nm','pv_nm','max_nm','hit_max_um')]
[0.362, 3.606, 1.949, 2.492]

```

**练习**　要求全孔径绝对高度误差不超过 1 nm，能通过吗？

**答案**　不能。圆盘 RMS 虽为 0.362 nm，圆周已出现 1.949 nm 偏差。最后一个数是玻璃内距顶点 30 mm 的平面上的落点最大偏差，单位 µm。

[上一章](23-direct.md) · [报告](../../reports/19-order.md) · [代码](../../run_order.py) · [目录](README.md)
