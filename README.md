# MapleRay 实验与分析报告

**实验 01–19 阶段总结 · [中文](reports/summary.md) / [English](reports/summary-en.md)**　求导方法、面形精度、GPU 性能与双求解器集成建议。

**[从一条光线到可微镜头 · 中文教程](tutorial/zh-CN/README.md) | [From one ray to a differentiable lens · English](tutorial/en/README.md)**　从手算传播矩阵开始，逐步实现反向传播、真实曲面折射和 39 变量非球面优化。

| 编号 | 报告 | 主要发现 | 数据快照 |
| --- | --- | --- | --- |
| 01 | [近轴矩阵和精确追迹优化单透镜](reports/01-singlet.md) | 精确优化使最佳调焦基准的 RMS 降低 30.47% | [单片](reports/data/singlet.json) |
| 02 | [非近轴投影矩阵与球面隐式反传](reports/02-matrix.md) | 两种精确模型结果一致，球面解析解下原自动微分最快 | [单片](reports/data/singlet.json) |
| 03 | [六面十阶非球面镜头的 Newton 反传成本](reports/03-newton.md) | 39 个变量，隐式微分节省约 29% 的完整优化时间 | [三片](reports/data/triplet.json) |
| 04 | [非对称光阑与可微光线瞄准](reports/04-aiming.md) | 对比均匀硬裁光、展开瞄准、隐式瞄准和自适应软边 | [光阑](reports/data/aiming.json) |
| 05 | [硬裁光的边界积分与软裁光](reports/05-boundary.md) | 六阶边界积分与自适应软边的耗时、存储和 39 维梯度误差 | [边界](reports/data/boundary.json) |
| 06 | [十阶 XY 自由曲面反射镜](reports/06-mirror.md) | 66 个系数，四种实现梯度一致，隐式求交配合点积优化耗时最低 | [反射镜](reports/data/mirror.json) |
| 07 | [五种梯度方法的规模对比](reports/07-scaling.md) | 6 到 4,096 个变量，比较完整梯度、存储与优化后的采样误差 | [梯度数据](reports/data/scaling.json) |
| 08 | [B-Spline 拟合非球面和自由曲面](reports/08-fit.md) | 比较六档控制网格的面形、法线和像面落点偏差 | [拟合数据](reports/data/fit.json) |
| 09 | [同精度解析面与样条面追迹](reports/09-compare.md) | 对比纯前向、建图前向、反向和同参数梯度 | [追迹数据](reports/data/trace_compare.json) |
| 10 | [GPU 上的解析面与 B-Spline](reports/10-gpu.md) | RTX 4090 Laptop 上比较常规执行与 CUDA Graph 回放 | [GPU 数据](reports/data/gpu_trace.json) |
| 11 | [手写 CUDA 追迹与反传](reports/11-kernel.md) | PyTorch 与手写内核在常规执行和 CUDA Graph 下的性能与梯度 | [计时](reports/data/kernel.json) · [差分](reports/data/kernel_fd.json) |
| 12 | [可微拟合与实际优化](reports/12-variable.md) | 1 至 36 个变量的五种构面方式、梯度与收敛 | [优化](reports/data/variable_fit.json) · [对照](reports/data/variable_control.json) |
| 13 | [混合参数统一反传](reports/13-mixed.md) | 六面镜头 36 至 57 个变量与正负视场验证 | [主实验](reports/data/mixed.json) · [对称训练](reports/data/symmetric.json) |
| 14 | [四种 B-Spline 求值方法](reports/14-basis.md) | 递推、展开、基矩阵和局部幂系数预计算 | [计时和梯度](reports/data/basis.json) |
| 15 | [控制网格密度与性能](reports/15-density.md) | 四种样条算法的追迹、反传、显存和梯度误差 | [网格扫描](reports/data/density.json) |
| 16 | [自适应节点与局部刷新](reports/16-adaptive.md) | 比较非均匀网格和增量更新对六面追迹的影响 | [数据](reports/data/adaptive.json) |
| 17 | [稀疏控制点反传](reports/17-sparse.md) | 64 至 1,572,864 个变量的集中与分散布局 | [数据](reports/data/sparse.json) |
| 18 | [无缓存稀疏反传](reports/18-direct.md) | 直接读取控制高度与缓存局部幂系数的速度和显存比较 | [数据](reports/data/direct.json) |
| 19 | [高阶非球面拟合极限](reports/19-order.md) | 20 mm 口径下按幅值与容差选择控制网格 | [数据](reports/data/order_edge.json) |

## 运行实验 19

运行 `run_order.py`。参阅[中文第 24 章](tutorial/zh-CN/24-order.md)和 [Chapter 24](tutorial/en/24-order.md)。

## 运行实验 18

使用实验 17 的 CUDA 环境运行 `run_direct.py`。参阅[中文第 23 章](tutorial/zh-CN/23-direct.md)和 [Chapter 23](tutorial/en/23-direct.md)。

## 运行实验 17

使用实验 16 的 CUDA 环境运行 `run_sparse.py`。参阅[中文第 22 章](tutorial/zh-CN/22-sparse.md)和 [Chapter 22](tutorial/en/22-sparse.md)。

## 运行实验 16

使用实验 15 的 CUDA 环境运行 `run_adaptive.py`。参阅[中文第 21 章](tutorial/zh-CN/21-adaptive.md)和 [Chapter 21](tutorial/en/21-adaptive.md)。

## 运行实验 15

使用实验 14 的 CUDA 环境运行 `run_density.py`。参阅[中文第 20 章](tutorial/zh-CN/20-density.md)和 [Chapter 20](tutorial/en/20-density.md)。

## 运行实验 14

使用实验 12 的 CUDA 环境运行 `run_basis.py`。参阅[中文第 19 章](tutorial/zh-CN/19-basis.md)和 [Chapter 19](tutorial/en/19-basis.md)。

## 运行实验 13

使用实验 12 的 CUDA 环境，运行 `run_mixed.py` 和 `symmetric_mixed.py`。参阅[中文第 18 章](tutorial/zh-CN/18-mixed.md)和 [Chapter 18](tutorial/en/18-mixed.md)。

## 运行实验 12

使用实验 11 的 CUDA 环境，依次运行 `run_variable_fit.py` 和 `check_variable_fit.py`。参阅[中文第 17 章](tutorial/zh-CN/17-variable.md)和 [Chapter 17](tutorial/en/17-variable.md)。

## 运行实验 11

使用实验 10 的 CUDA 环境，依次运行 `run_kernel.py` 和 `kernel_fd.py`。参阅[中文第 16 章](tutorial/zh-CN/16-kernel.md)和 [Chapter 16](tutorial/en/16-kernel.md)。

## 运行实验 10

本实验需要 CUDA 版 PyTorch。按[报告中的安装与复现命令](reports/10-gpu.md)运行 `run_gpu_trace.py`。参阅[中文第 15 章](tutorial/zh-CN/15-gpu.md)和 [Chapter 15](tutorial/en/15-gpu.md)。

## 运行实验 09

运行 `.\.venv\Scripts\python.exe -B run_trace_compare.py`。参阅[中文第 14 章](tutorial/zh-CN/14-compare.md)和 [Chapter 14](tutorial/en/14-compare.md)。

## 运行实验 08

运行 `.\.venv\Scripts\python.exe -B run_fit.py`。参阅[中文第 13 章](tutorial/zh-CN/13-fit.md)和 [Chapter 13](tutorial/en/13-fit.md)。

## 运行实验 07

依次运行 `run_scaling.py`、`optimize_scaling.py`、`summarize_scaling.py`。[报告](reports/07-scaling.md)列出复现命令。参阅[中文第 12 章](tutorial/zh-CN/12-scaling.md)和 [Chapter 12](tutorial/en/12-scaling.md)。

## 运行实验 06

运行 `.\.venv\Scripts\python.exe -B run_mirror.py`。参阅[中文第 11 章](tutorial/zh-CN/11-mirror.md)和 [Chapter 11](tutorial/en/11-mirror.md)。

## 运行实验 05

运行 `.\.venv\Scripts\python.exe -B run_boundary.py`。参阅[中文第 10 章](tutorial/zh-CN/10-boundary.md)和 [Chapter 10](tutorial/en/10-boundary.md)。

## 运行实验 04

沿用实验 03 的归档处方，无需同级 MapleRay 源码。[双语教程目录](tutorial/README.md)按语言分组，配套教程为[中文第 9 章](tutorial/zh-CN/09-aiming.md)和 [Chapter 9](tutorial/en/09-aiming.md)。

~~~powershell
.\.venv\Scripts\python.exe -B run_aiming.py
.\.venv\Scripts\python.exe -B tutorial\check.py
~~~

## 运行实验 03

按下方环境说明安装依赖，在当前目录运行。完整命令会读取同级 MapleRay 源码，删除 --mapleray 选项可仅运行本项目。输出为 triplet_results.json。报告引用的快照独立保存在 reports/data。

~~~powershell
.\.venv\Scripts\python.exe -B run_triplet.py --mapleray
~~~

## 实验 01 和 02 的单片回放


双击 **MapleRay-Lab.html** 浏览离线回放。上方滑块选择试算、视场、波长和入瞳高度。紫色虚线是近轴矩阵预测，点列图显示精确追迹。向下查看四个矩阵层，或在精确追迹计算图中切换前向与反向并点击节点。数据由 PyTorch 预先生成，页面内没有求解器。

## 复现

Windows PowerShell，Python 3.12，当前目录为 MapleRay-Experiments。已建好本地环境时，直接从第三行开始。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest -v
.\.venv\Scripts\python.exe -B experiment.py --mapleray
.\.venv\Scripts\python.exe build_viewer.py
```

没有同级 MapleRay 源码时去掉 `--mapleray`。实验脚本会覆盖当前目录的 results.json，生成器会用 viewer.html 模板重建 MapleRay-Lab.html。独立环境使用 CPU 双精度。主项目保持只读。

## 实验设计

- 以 MapleRay 顺序追迹测试中的双凸 N-BK7 单片为起点，半径 +45 / −45 mm，中心厚度 T = 5 mm，镜片半口径 10 mm。在前顶点平面固定半径 8 mm 的入射光束。轴向坐标 z 向右为正。
- 无限远物体，0°、3°、6° 视场，486.1、587.6、656.3 nm，等权。光线穿过 z = 0 处的圆形采样瞳，沿入射方向回推到 z = −20 mm 发射。材料常量来自 MapleRay 内置玻璃与空气折射率之比。
- 每个视场对全部波长求一个共同质心 μ。目标 J 是所有光线的 ‖Q − μ‖² 均值。综合 RMS 为 √J。训练每个场色使用 12 × 24 条等面积环光线，复测使用独立旋转的 48 × 72 条，共 31,104 条。两者共享场色，只检验瞳面采样变化。
- 固定 d 线近轴焦距 f，令 n 为该线折射率，c = 1/R。由厚透镜公式解出 c₂ = [c₁ − 1/(f(n−1))] / [1 − T(n−1)c₁/n]。优化时 c₁ = 1/45 + 0.02 tanh(u)，像面间隔 g = g₀ + 4 tanh(v)，单位为 mm 和其倒数。
- 基准 g₀ 是原镜片在精确模型下的最小均方半径像面。固定镜片时，去质心落点随 g 仿射变化，写作 A + Δg B，可直接求得 Δg = −Σ(A·B)/Σ(B·B)。避免单靠重新调焦制造优化收益。
- 三个优化模型都从 u = v = 0 开始。L-BFGS 对 100 J 做强 Wolfe 线搜索。回放保留精确模型的每次目标求值，包括未接受的试探点。页面的梯度针对未缩放的 J 和物理参数。
- 精确追迹保留球面求交、法向和矢量折射的完整计算图。遇到裁光、错面、切触或全反射等情况终止本次运行，未实现跨这些边界的平滑优化。没有用虚假零梯度替换失败光线。

## 代码与验证

| 文件 | 作用 |
| --- | --- |
| optics.py | 生成光束、精确球面追迹、三色共同质心与均方半径 |
| paraxial.py | 四层 ABCD 网络及各层状态、伴随梯度 |
| experiment.py | 解析调焦、两套模型的 L-BFGS 优化、独立采样复测、中心差分验算 |
| reference.py | 调用同级 MapleRay 的 Material、Surface、OpticalSystem、trace_ray，比对逐光线落点和近轴焦距 |
| build_viewer.py / viewer.html | 将每次试算的光路、点列、矩阵和反向梯度导出为自包含页面 |
| test_optics.py | 梯度、焦距、矩阵极限、复测、异常工况与质心测试 |

中心差分只用于验证，扰动前表面曲率与像面间隔时保持同一批入射光线。选取偏离最优焦点的探针，避免用接近零的导数计算相对误差。MapleRay 对照采用相同曲率约束和损失定义，独立执行标量追迹。它验证前向几何和参数导数，未对照主项目的优化器。

目前只验证固定材料、固定厚度、共轴球面单片的几何成像。ABCD 模型采用近轴假设，忽略口径裁切和高阶像差。有限口径下它的优化目标可能与精确追迹偏离。两者都不包含衍射、偏振、镀膜或制造公差。

## 实验 02 的变化

nonlinear.py 使用精确球面交点 H，法向 N = e_z − cH，投影 P = I − NNᵀ，切向分量 V = ηPD，出射方向为 V + N√(1 − V·V)。折射按 PyTorch 自动微分，求交用 SphereHit 自定义一阶反传。由球面约束直接求得 N·δH = ‖H‖² δc/2。反传同时处理入射位置、方向和曲率，支持共享参数的梯度求和。暂不支持二阶梯度。前向仍是球面解析解，未引入迭代求交或 C++ 绑定。

回放采用非近轴矩阵层运行的 L-BFGS 轨迹。results.json 中 nonlinear_matrix 是这次独立优化，optimized 是原矢量模型，matrix_design 是旧的近轴 ABCD 优化。全部镜片使用原矢量模型复测。界面中的投影矩阵可以切换前后表面。

compare.py 在同一偏离焦点的探针处比较目标值加两项物理梯度。benchmark 使用 2592 条光线，dense_benchmark 使用 31104 条。每种方法预热 5 次并轮换顺序，分别取 31 次和 15 次的中位耗时。有限差分调用原模型五次，包括中心值。implicit_compact 将 PD 写成 D − N(N·D)，只做梯度与性能对照。saved_bytes 统计反传保存张量按底层存储地址去重后的字节数，包含被引用的输入，不代表进程峰值内存。有限差分不保存反传图，仍需前向临时内存。

test_nonlinear.py 核对不同曲率的隐式梯度、广播、平面极限、裁光、切触和全反射。实验仍限定为折射式单片。
