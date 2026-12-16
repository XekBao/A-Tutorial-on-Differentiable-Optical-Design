[中文](../zh-CN/24-order.md) · **English**

# 24　Why can two order-12 fits differ?

Use a 10 mm radius and 100 µm edge departure as in Experiment 19. Set $v=(r/10)^2$ with r in mm. The single and mixed departures are

$$
h_s=100v^6,\qquad h_m=20(v^2+v^3+v^4+v^5+v^6).
$$

Compute heights in µm at radii 5 and 10 mm.

```pycon
>>> import torch
>>> from run_order import profiles
>>> v = torch.tensor([.25, 1.], dtype=torch.float64)
>>> rows = [(h,d) for n,f,h,d in profiles(v) if n==12]
>>> [[round(x,6) for x in (100*h).tolist()] for h,d in rows]
[[0.024414, 100.0], [1.665039, 100.0]]

```

Convert the edge slope by the chain rule. The amplitude is 0.1 mm and f denotes the unit-edge departure.

$$
\frac{dh}{dr}=0.1\, f'(v)\frac{2r}{100}.
$$

```pycon
>>> [round(float(.1*d[-1]*20/100),6) for h,d in rows]
[0.12, 0.08]

```

Read the independent validation errors for the 64×64 direct fit.

```pycon
>>> import json
>>> from fit_surface import ROOT
>>> data = json.loads((ROOT/'reports/data/order_edge.json').read_text(encoding='utf8'))
>>> r = next(t for t in data['rows'] if (t['k'],t['family'],t['order'],t['mode'],t['amp_um'])==(64,'single',12,'direct',100))
>>> [round(r[k],3) for k in ('rms_nm','pv_nm','max_nm','hit_max_um')]
[0.362, 3.606, 1.949, 2.492]

```

**Exercise**　Does a 1 nm absolute height limit over the entire aperture pass?

**Answer**　No. Disk RMS is 0.362 nm, yet the rim reaches 1.949 nm. The last value is the maximum ray displacement in µm at a plane 30 mm from the vertex inside glass.

[Previous](23-direct.md) · [Report](../../reports/19-order.md) · [Code](../../run_order.py) · [Contents](README.md)
