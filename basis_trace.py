"""Experiment 14. Four interchangeable uniform cubic implementations."""
import torch
from torch.autograd.function import once_differentiable
from kernel_trace import KernelSystem


class Patches(torch.autograd.Function):
    @staticmethod
    def forward(ctx,c,mod):
        ctx.mod = mod
        table = c.new_empty((6,61,61,4,4))
        mod.launch('f_patches',6*61*61,c,table)
        return table

    @staticmethod
    @once_differentiable
    def backward(ctx,grad):
        g = grad.new_zeros((6,64,64))
        ctx.mod.launch('b_patches',6*61*61,grad.contiguous(),g)
        return g,None


class BasisTrace(KernelSystem):
    def __init__(self,m,method):
        if not m.lens or method not in ('A','B','C','D'):
            raise ValueError('Expected the six-surface triplet and method A-D')
        super().__init__(m,basis=method)
        self.method = method
        self.cfg = torch.cat((self.cfg,self.cfg.new_tensor([6])))

    def prepare(self,c):
        if (c.shape!=(6,64,64) or c.dtype!=torch.float64 or c.device!=self.p.device
                or torch.cuda.current_device()!=c.device.index):
            raise ValueError('Need six FP64 control grids on the active GPU')
        c = c.contiguous()
        return Patches.apply(c,self.module) if self.method=='D' else c

    def tag(self,c):
        return 'multi_bs'

    def shapes(self):
        return ((6,61,61,4,4),) if self.method=='D' else ((6,64,64),)
