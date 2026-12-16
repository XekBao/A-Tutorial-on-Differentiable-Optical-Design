**中文** · [English](../en/15-gpu.md)

# 15　如何在 GPU 上比较两种曲面？

[第 14 章](14-compare.md)统一了设计变量。[实验 10](../../reports/10-gpu.md)还要确保追迹、损失和梯度都留在同一设备上。以下例子在 CUDA 可用时使用 GPU，否则在 CPU 上核对公式。正式计时要求 CUDA。

## 1　哪些矩阵需要上传？

以优化后的十阶 XY 反射镜为例。把 66 个系数按幂次填入 11×11 的 A。T 每行对应一个控制点，列依次对应 0 至 10 次幂。T 只需传输一次，每次改变系数都在设备上重建 C。

$$
A_{ij}=\begin{cases}c_{(i+j)(i+j+1)/2+j}&i+j\le10\\0&i+j>10\end{cases},
\qquad C_{64\times64}=T_{64\times11}A_{11\times11}T^T_{11\times64}.
$$

下标从零开始。混合项 xy 对应第 4 号系数。取 C 的中心四项，数值单位为 mm。

~~~pycon
>>> import torch
>>> from gpu_trace import DeviceSystem, DeviceProjection
>>> device = 'cuda' if torch.cuda.is_available() else 'cpu'
>>> m = DeviceSystem('mirror',device)
>>> project = DeviceProjection(64,False,device)
>>> x = m.c.clone().requires_grad_()
>>> A = m.table(x)
>>> C = project(x)
>>> A.shape, project.t.shape, C.shape, bool(A[1,1] == x[4])
(torch.Size([11, 11]), torch.Size([64, 11]), torch.Size([64, 64]), True)
>>> [round(v,8) for v in C[31:33,31:33].detach().flatten().tolist()]
[-0.00030899, -0.00032444, -0.00032873, -0.00032201]

~~~

## 2　先确认光学误差，再看速度

两种面形都从相同的 9,216 条入射光线开始。每条光线求交后按反射定律传播到探测面。按行比较同一发射光线的落点，最后把 mm 换成 µm。

$$
\delta_i=1000\|Q_i^{\rm spline}-Q_i^{\rm native}\|_2,\qquad
\delta_{\rm RMS}=\sqrt{\sum_{i=1}^{N}\delta_i^2/N}.
$$

~~~pycon
>>> with torch.no_grad():
...     ref = m.detector(x,check=True)
...     fit = m.detector(C,check=True)
...     delta = 1000*(fit-ref).norm(dim=-1)
>>> ref.shape, round(delta.square().mean().sqrt().item(),6), round(delta.max().item(),6)
(torch.Size([9216, 2]), 0.003176, 0.026087)

~~~

这里的 `check=True` 在计时外核对每条光路。计时期间使用预先验证的固定处方和四次 Newton 更新。改变面形或光线后需重新检查，尤其要防止越界、掠入射和全反射。

## 3　控制点梯度和系数梯度

同一个损失可以同时给出控制表和原始系数的梯度。仅后者能直接与原生解析面比较。用第 14 章的投影公式做交叉检查。

$$
G_A=T^TG_CT,\qquad
e=\|g_{\rm projected}-g_{\rm native}\|_2/\|g_{\rm native}\|_2.
$$

~~~pycon
>>> GC,g = torch.autograd.grad(m.loss(m.detector(C)),(C,x))
>>> g0, = torch.autograd.grad(m.loss(m.detector(x)),x)
>>> torch.testing.assert_close((project.t.T@GC@project.t)[m.indices],g)
>>> GC.numel(), g.numel(), round(100*((g-g0).norm()/g0.norm()).item(),5)
(4096, 66, 0.03551)

~~~

## 4　怎样读计时结果？

先预热，随后用同一 CUDA 流上的三个事件标出建图前向开始、反向开始和反向结束。读取时间前等最后一个事件完成。纯前向另测，关掉梯度并跳过损失。下例为教学时间戳，单位 ms。

~~~pycon
>>> start, loss_ready, done = 2.0, 5.5, 7.0
>>> loss_ready-start, done-loss_ready, done-start
(3.5, 1.5, 5.0)

~~~

**练习**　假设另测纯前向为 2.8 ms，能把它与 1.5 ms 相加作为完整梯度耗时吗？

**答案**　不能。完整梯度需要保留计算图和损失，教学例中总计 5.0 ms。CUDA Graph 回放还要单独预热与捕获，比较时应区分单次计算与固定形状重复执行。

[上一章](14-compare.md) · [设备模型](../../gpu_trace.py) · [计时脚本](../../run_gpu_trace.py) · [目录](README.md) · [下一章](16-kernel.md)
