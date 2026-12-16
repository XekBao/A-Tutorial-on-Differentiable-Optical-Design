import unittest
import torch
from adaptive import select, heights
from run_adaptive import Check
from sparse_trace import SparseTrace, masks


class SparseTests(unittest.TestCase):
    def test_support(self):
        k = 8
        ids = torch.tensor([0,27,28,6*k*k-1])
        slot,active = masks(k,ids)
        self.assertEqual(slot[ids].tolist(),[0,1,2,3])
        self.assertEqual(int(active.sum()),21)
        self.assertEqual(int(active[1:5].sum()),0)
        self.assertEqual(int(active[-1,-1,-1]),1)

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
    def test_partial(self):
        m = Check('asphere')
        f = torch.stack(m.faces).cpu()
        info,p,meta,u,r = select(f,32)
        for grid,proj,knots in [(None,u,[0.]*6),(meta,p,info['strength'])]:
            c = (proj@heights(f,r)@proj.transpose(-1,-2)).contiguous().cuda()
            m.set_knots(32,knots)
            # The last five surfaces remain fixed but participate in the VJP.
            ids = torch.arange(0,1024,17,device=c.device)
            ops = [SparseTrace(m,c,ids,mode,grid) for mode in 'ABCDEF']
            for sign in [1,-1,0]:
                x = (c.flatten()[ids]+sign*1e-6).requires_grad_()
                full = c.flatten().index_copy(0,ids,x).view_as(c)
                ref = m.all_splines(full)
                seed = torch.cos(3*ref.detach())/ref.numel()
                grad, = torch.autograd.grad(ref,x,seed)
                for op in ops:
                    xy = op.detector(x)
                    torch.testing.assert_close(xy,ref,rtol=0,atol=1e-10)
                    torch.testing.assert_close(torch.autograd.grad(xy,x,seed)[0],grad,rtol=1e-8,atol=1e-11)
        with self.assertRaises(ValueError):
            SparseTrace(m,c,ids.new_tensor([4,4]),'D')
        with self.assertRaises(ValueError):
            SparseTrace(m,c,ids.new_tensor([-1]),'B')

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
    def test_direct_storage(self):
        from variable_fit import Builder
        m = Check('asphere')
        c = Builder('cuda',32).build(torch.stack(m.faces),'D')
        ids = torch.arange(17,6000,19,device=c.device)
        x = c.flatten()[ids].requires_grad_()
        for label in 'EF':
            op = SparseTrace(m,c,ids,label)
            self.assertIsNone(op.cache)
            self.assertEqual(op.prepare(op.controls).data_ptr(),op.controls.data_ptr())
            self.assertEqual(op.active is None,label=='E')
            loss = op.loss(op.detector(x))
            with torch.no_grad():
                op.detector(x+1e-7)
            with self.assertRaises(RuntimeError):
                torch.autograd.grad(loss,x)
