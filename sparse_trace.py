"""Experiment 17. The only differentiable input is the vector of open heights."""
import torch
from torch.autograd.function import once_differentiable
from adaptive import GridTrace


def masks(k,ids):
    slots = ids.new_full((6*k*k,),-1,dtype=torch.int32)
    slots[ids] = torch.arange(len(ids),device=ids.device,dtype=torch.int32)
    grid = (slots>=0).view(6,k,k)
    # Cell (i,j) reads controls i..i+3 and j..j+3.
    active = torch.nn.functional.max_pool2d(grid.float(),4,1).byte().contiguous()
    return slots,active


class OpenHeights(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,op):
        xy,table,path = op.evaluate_open(x,True)
        ctx.save_for_backward(table,path)
        ctx.op = op
        return xy

    @staticmethod
    @once_differentiable
    def backward(ctx,upstream):
        table,path = ctx.saved_tensors
        op = ctx.op
        args = (table,op.cfg,path,upstream.contiguous())
        if op.method=='A':
            powers = torch.zeros_like(table)
            op.module.launch('b_multi_bs',op.count,*args,powers)
            dense = torch.zeros_like(op.controls)
            op.module.launch('b_refresh',6*(op.size-3)**2,powers,dense,op.cfg)
            g = dense.flatten().index_select(0,op.open_ids)
        else:
            g = table.new_zeros(len(op.open_ids))
            name = 'b_selected' if op.method in ('B','E') else 'b_filtered'
            op.module.launch(name,op.count,*args,g,op.slots,op.active)
        return g,None


class SparseTrace(GridTrace):
    """Use serial replays for D/E/F. Rebuild objects after changing the active set."""
    def __init__(self,m,controls,ids,method,meta=None):
        k = controls.shape[-1]
        super().__init__(m,k,meta,direct=method in ('E','F'))
        if (method not in ('A','B','C','D','E','F') or controls.shape!=(6,k,k)
                or controls.device!=self.p.device or controls.dtype!=torch.float64
                or ids.device!=controls.device or ids.ndim!=1 or ids.dtype!=torch.long
                or not len(ids) or ids[0]<0 or ids[-1]>=controls.numel()
                or not (ids[1:]>ids[:-1]).all()):
            raise ValueError('Need sorted unique in-range indices, FP64 controls, method A-D')
        self.method = method
        self.controls = controls.detach().contiguous().clone()
        self.open_ids = ids.contiguous().clone()
        self.slots = self.active = None
        if method!='A':
            self.slots,self.active = masks(k,ids)
            if method in ('B','E'):
                self.active = None
        if method=='D':
            self.cache = self.prepare(self.controls)
            self.ids = torch.nonzero(self.active.flatten()).flatten().int().contiguous()

    def resident(self):
        tensors = (self.controls,self.open_ids,self.slots,self.active,self.cache,self.ids)
        return sum(t.numel()*t.element_size() for t in tensors if t is not None)+(self.cfg.numel()-61)*8

    def evaluate_open(self,x,save):
        if (x.shape!=self.open_ids.shape or x.dtype!=self.controls.dtype
                or x.device!=self.controls.device):
            raise ValueError('One FP64 height per selected control')
        self.controls.view(-1).index_copy_(0,self.open_ids,x)
        table = self.prepare(self.controls)
        xy,path = self.evaluate(table,save)
        return xy,table,path

    def detector(self,x):
        if torch.is_grad_enabled() and x.requires_grad:
            return OpenHeights.apply(x,self)
        return self.evaluate_open(x,False)[0]
