[中文](../zh-CN/23-direct.md) · **English**

# 23 · How do we differentiate without the polynomial table?

[Experiment 18](../../reports/18-direct.md) retains control heights, knots, selected indices and the path needed for backward. It eliminates the 16 bicubic coefficients per cell. Start with the three selected controls from [Chapter 22](22-sparse.md).

## 1 · Use control heights directly

Use cell (1,1) of the 8×8 teaching grid and fill the 4×4 patch with $Q_{ij}=i+j$ mm. Local rows and columns start at zero and run along x and y. Rows of M go from constant to cubic powers and columns index four controls. At the midpoint both power vectors are $T=[1,1/2,1/4,1/8]$.

$$
Q=\begin{bmatrix}0&1&2&3\\1&2&3&4\\2&3&4&5\\3&4&5&6\end{bmatrix},
\quad M=\frac16\begin{bmatrix}1&4&1&0\\-3&0&3&0\\3&-6&3&0\\-1&3&-3&1\end{bmatrix}.
$$

As in Chapter 19, store $A=MQM^T$ first or compute $b=TM$ before reading 16 control heights. Both give 3 mm here.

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

## 2 · Accumulate directly into three gradient slots

Take a physical cell width of 1 mm and a teaching objective equal to sag plus 0.2 mm times the x slope. With $b'_x=[0,1,1,3/4]M$, entry i,j contributes $(b_i+0.2b'_{x,i})b_j$. Write only selected controls, without forming polynomial coefficient gradients.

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

In tracing, the three weights come from the hit and normal adjoints. Nonuniform grids use the basis and physical width of each cell. Keep the control grid unchanged until backward completes.

## 3 · Memory and speed

At 512 controls per axis, the six-surface coefficient table occupies 189.76 MiB. The direct path still stores six control tables and the sparse map.

```pycon
>>> round(6*509**2*16*8/2**20,2),6*512**2*8/2**20
(189.76, 12.0)

```

**Exercise** If only one patch is editable and every step traces many rays, must removing the cache be faster?

**Answer** No. Local updates reuse most coefficients while direct evaluation computes weights at each query. With dense rays, uniform knots and 64 clustered controls, D took about 5.07 ms and F about 7.07 ms.

[Previous](22-sparse.md) · [Sparse interface](../../sparse_trace.py) · [Kernel](../../trace_kernel.cu) · [Contents](README.md) · [Next](24-order.md)
