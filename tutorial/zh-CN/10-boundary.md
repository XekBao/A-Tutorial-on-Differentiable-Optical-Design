**中文** · [English](../en/10-boundary.md)

# 10　硬裁光怎样传梯度？

[第 9 章](09-aiming.md)跟随瞄准点求导。这次把入瞳光线暂时固定，分开计算两件事。已经通过的光线怎样移动？边缘又有多少功率进出？每次更新处方后都重新取样。

## 1　从边的端点填外法线

L 形开口按逆时针绕行。将每条边的位移列向量顺时针转 90° 并除以长度。矩阵第一行取纵向位移，第二行取横向位移的负值。底边从左到右，长度 7.6 mm。

$$
n=\frac{1}{7.6}\begin{bmatrix}0&1\\-1&0\end{bmatrix}
\begin{bmatrix}7.6\\0\end{bmatrix}=\begin{bmatrix}0\\-1\end{bmatrix}.
$$

~~~pycon
>>> from boundary import edges, boundary
>>> from aiming import aim, mapping, design, prefix, AREA
>>> import torch
>>> q, normals, ds = edges(1)
>>> q[1,1,0].tolist(), normals[0].tolist(), round(ds.sum().item(), 2)
([0.0, -1.9], [0.0, -1.0], 27.8)

~~~

## 2　算出一条边的贡献

取 4°、587.6 nm，反求底边中点的入瞳坐标。矩阵行是光阑横纵坐标，列是入瞳横纵坐标，每项来自对前四面追迹结果的偏导。该光线位于对称平面，交叉项为零。

$$
B_{ij}=\partial F_i/\partial p_j,\quad
B=\begin{bmatrix}0.900558&0\\0&0.903001\end{bmatrix},\quad
|\det B|=0.813204.
$$

~~~pycon
>>> x = design().requires_grad_()
>>> p, _ = aim(x.detach(), q, True)
>>> B = mapping(x.detach(), p, False)[2][1,1,0]
>>> round(p[1,1,0,1].item(), 6), round(B.det().item(), 6)
(-2.945429, 0.813204)

~~~

固定发射位置，落点对处方的导数是 2×39 矩阵，每列对应一个归一化变量。用外法线左乘即可一次得到 39 个导数。底边向下的外法线使向上移动的光线增加通光量。用一个中点近似整条边，首列给出

$$
-\frac{7.6}{81\pi(0.813204)}
\begin{bmatrix}0&-1\end{bmatrix}
\begin{bmatrix}0\\0.01791758\end{bmatrix}
\approx 0.00065805.
$$

~~~pycon
>>> h = prefix(x,p)[0][1,1,0]
>>> speed, = torch.autograd.grad(h @ normals[0], x)
>>> round((-ds[0]*speed[0]/(AREA*B.det())).item(), 8)
0.00065805

~~~

## 3　合并边界与内部

对单组光线，令 $f$ 为功率、像面一阶矩或二阶矩的被积函数，$A$ 为入瞳面积。边界条件求导得到入瞳法向速度，弧长变换消去法线缩放因子。

$$
v_n=-\frac{n^TF_x}{\|B^Tn\|},\quad ds_p=\frac{\|B^Tn\|}{|\det B|}ds,\qquad
I_x=\frac1A\int_\Omega f_x\,dp-\frac1A\oint_{\partial D}f\frac{n^TF_x}{|\det B|}\,ds.
$$

[代码](../../boundary.py)用 `h-h.detach()` 保持边界前向权重为零，同时保留落点梯度。发射点和行列式在这次反传中冻结，避免重复计算边界移动。以下对比只切换边界导数。

~~~pycon
>>> a, _ = boundary(x, 6)
>>> b, _ = boundary(x, 6, include_edge=False)
>>> torch.equal(a,b), round(a[0].item()*100,6)
(True, 20.205728)
>>> torch.autograd.grad(a[0],x)[0].norm().item() > 0, torch.autograd.grad(b[0],x)[0].norm().item()
(True, 0.0)

~~~

**练习**　第五面的曲率会贡献这条边的通光率导数吗？

**答案**　不会。它在光阑之后，对应的落点导数列为零。但它会改变像面光斑。这里假定映射单值可逆，其他镜面没有裁光。

## 4　三维斜光线怎样跨过缺口？

[打开交互图](../stop-edge.html#zh-CN) · [追迹代码](../../aiming.py) · [处方](../../triplet.py)

在 GitHub 上可先看下图，再下载单个 HTML 文件用浏览器离线打开。将滑块从 −0.25 拖到 +0.25，观察右侧橙点。灰色是遮挡区，箭头指向开口外侧。右图以缺口竖边中点为原点，横纵位移用微米表示。

![L 形光阑与竖边局部，初始变化量为 −0.25](../stop-edge.svg)

### 4.1　从第四面传播到光阑

沿用实验 05 的三片十阶非球面镜头。仍取 4°、587.6 nm。先在基准处方上瞄准缺口中点，再固定发射点和方向。若每次都重新瞄准同一个点，就看不到光线跨过边界了。图中只改变首个归一化变量，曲率单位为每毫米。

$$
c_1=1/40+0.0015\tanh(\theta_1+\Delta\theta_1),\qquad
p=(1.110926,2.835637)\ \mathrm{mm}.
$$

`prefix` 返回的第四面交点以第五面顶点为局部原点。先加回顶点的全局轴向位置。两片厚度共 9 mm，光阑位于第二气隙中点。下标 `[1,1,0]` 依次选视场、波长、样本。

~~~pycon
>>> from triplet import prescription
>>> target = x.new_tensor([1., 3.3]).expand(3,3,1,2)
>>> launch_xy, _ = aim(x.detach(), target, True)
>>> ix = (1,1,0)
>>> hits, (local, direction) = prefix(x, launch_xy)
>>> gap1, gap2, _ = prescription(x)[1]
>>> z5, za = 9 + gap1 + gap2, 9 + gap1 + gap2/2
>>> P, D = local[ix].clone(), direction[ix]
>>> P[2] += z5
>>> def six(a):
...     return [round(v,6) for v in a.detach().flatten().tolist()]
>>> six(launch_xy[ix]), six(P), six(D)
([1.110926, 2.835637], [0.986608, 3.082624, 11.279625], [0.005993, 0.09727, 0.99524])

~~~

六维状态按位置、单位方向排列。前三行将对应方向乘以传播距离并加到原坐标，后三行复制方向。每条光线都要计算自己的距离，求导时保留它对处方的依赖。

$$
t=\frac{z_a-P_z}{D_z}\approx2.234767\ \mathrm{mm},\quad
\begin{bmatrix}
1&0&0&t&0&0\\0&1&0&0&t&0\\0&0&1&0&0&t\\
0&0&0&1&0&0\\0&0&0&0&1&0\\0&0&0&0&0&1
\end{bmatrix}
\begin{bmatrix}P\\D\end{bmatrix}
\approx
\begin{bmatrix}1\\3.3\\13.503754\\0.005993\\0.097270\\0.995240\end{bmatrix}.
$$

~~~pycon
>>> t = (za-P[2])/D[2]
>>> T = torch.eye(6, dtype=x.dtype)
>>> T[:3,3:] = t*torch.eye(3, dtype=x.dtype)
>>> result = T @ torch.cat((P,D))
>>> six(t), six(result)
([2.234767], [1.0, 3.3, 13.503754, 0.005993, 0.09727, 0.99524])
>>> torch.testing.assert_close(result[:2], hits[ix])

~~~

### 4.2　从落点填功率掩码

开口内裕量为正。下式最后一项切掉右上角。它用于判断内外，在角点附近未必等于欧氏有符号距离。图中所有落点都在同一条竖边附近，故可简化。

$$
g=\min(u+3.8,3.8-u,v+1.9,4.4-v,\max(1-u,2.2-v))
=1-u.
$$

依次取三次追迹，每一列是同一条入射光线在一个处方下的落点。对角元由对应列的裕量决定，非对角元为零，因为各次追迹不交换功率。边界按通过处理。

$$
\Delta\theta_1=(-0.25,0,0.25),\qquad
Q\approx\begin{bmatrix}1.001885&1&0.998536\\3.304804&3.3&3.296270\end{bmatrix},\quad
M=\operatorname{diag}(\mathbf1_{g_i\ge0})=
\begin{bmatrix}0&0&0\\0&1&0\\0&0&1\end{bmatrix}.
$$

~~~pycon
>>> from aiming import margin
>>> @torch.no_grad()
... def sample(i):
...     trial = x.detach().clone()
...     trial[0] += i*0.05
...     return prefix(trial, launch_xy)[0][ix]
>>> Q = torch.stack([sample(i) for i in (-5,0,5)], dim=1)
>>> six(Q)
[1.001885, 1.0, 0.998536, 3.304804, 3.3, 3.29627]
>>> mask = torch.diag((margin(Q.T) >= -1e-12).to(x.dtype))
>>> (mask @ x.new_ones(3)).tolist()
[0.0, 1.0, 1.0]

~~~

这里用 $10^{-12}$ mm 容差处理瞄准舍入误差。三列来自不同处方，不能把它们平均成一套镜头的通光率。

### 4.3　同一落点的软边梯度与硬边通量

令 $F=(u,v)^T$。矩阵 $B$ 的两列依次扰动入瞳横纵坐标，$C$ 的 39 列依次扰动归一化处方变量并固定发射点。两者的行依次对应横纵落点。竖边朝右，投影后只剩横向分量。

$$
B=F_p\approx\begin{bmatrix}0.900436&0.000630\\0.000340&0.899914\end{bmatrix},
\quad C=F_x,\quad C_{:,1}\approx\begin{bmatrix}-0.00672904\\-0.01714611\end{bmatrix},
\quad n^T=[1,0].
$$

单条光线的硬开关在边界跳变。用宽度参数 0.1 mm 的 sigmoid 平滑后，边界透过率为一半，单光线导数为

$$
S=\sigma(g/\epsilon),\quad
\partial_{\theta_1}S=\frac{S(1-S)}{\epsilon}(-n^TC_{:,1})\approx0.0168226.
$$

硬边积分用第 3 节的公式。以中点代表整条 2.2 mm 竖边，所得是这一段对单视场、单波长通光率导数的近似贡献。两式的归一化不同，不能直接比较数值大小。

$$
-\frac{2.2\,n^TC_{:,1}}{81\pi|\det B|}\approx 7.1794\times10^{-5}.
$$

~~~pycon
>>> B = mapping(x.detach(), launch_xy, False)[2][ix]
>>> C = torch.stack([torch.autograd.grad(z,x,retain_graph=True)[0] for z in hits[ix]])
>>> six(B), six(B.det()), C.shape, six(C[:,0])
([0.900436, 0.00063, 0.00034, 0.899914], [0.810314], torch.Size([2, 39]), [-0.006729, -0.017146])
>>> vn_hit = x.new_tensor([1.,0.]) @ C[:,0]
>>> round(float(-0.25*vn_hit/0.1),7), round(float(-2.2*vn_hit/(AREA*B.det().abs())),9)
(0.0168226, 7.1794e-05)

~~~

**练习**　把参数增加 0.25，用首列做线性预测。光线会通过吗？与重新追迹相差多少？

**答案**　预测和重追迹都通过。有限步长下曲率变换和折射都有非线性，优化后应重新检查落点。

~~~pycon
>>> predicted = 1 + 0.25*C[0,0]
>>> round(float(predicted),6), round(float((Q[0,2]-predicted)*1000),3)
(0.998318, 0.218)

~~~

[上一章](09-aiming.md) · [实验 05](../../reports/05-boundary.md) · [目录](README.md) · [下一章](11-mirror.md)
