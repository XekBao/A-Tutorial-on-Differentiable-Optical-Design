import unittest
import torch
from basis_trace import BasisTrace
from run_basis import Reference
from run_kernel import Replay
from variable_fit import Builder


@unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
class BasisTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = Reference('asphere')
        cls.c = Builder('cuda').build(torch.stack(cls.m.faces),'D')

    def test_patch_adjoint(self):
        k = BasisTrace(self.m,'D')
        c = self.c.clone().requires_grad_()
        matrix = c.new_tensor([[1,4,1,0],[-3,0,3,0],[3,-6,3,0],[-1,3,-3,1]])/6
        blocks = c.unfold(1,4,1).unfold(2,4,1)
        ref = matrix@blocks@matrix.T
        got = k.prepare(c)
        seed = torch.arange(got.numel(),device=c.device,dtype=c.dtype).sin().reshape_as(got)
        torch.testing.assert_close(got,ref,rtol=0,atol=1e-13)
        torch.testing.assert_close(torch.autograd.grad(got,c,seed)[0],
                                   torch.autograd.grad(ref,c,seed)[0],rtol=0,atol=1e-12)
        with self.assertRaises(ValueError):
            k.detector(c)

    def test_nonradial(self):
        c = (self.c+torch.arange(self.c.numel(),device='cuda',dtype=self.c.dtype)
             .reshape_as(self.c).sin()*1e-5).requires_grad_()
        ref = self.m.all_splines(c)
        seed = torch.cos(ref.detach()*3)/ref.numel()
        g, = torch.autograd.grad(ref,c,seed)
        for mode in 'ABCD':
            k = BasisTrace(self.m,mode)
            xy = k.detector(k.prepare(c))
            torch.testing.assert_close(xy,ref,atol=1e-10,rtol=0)
            torch.testing.assert_close(torch.autograd.grad(xy,c,seed)[0],g,atol=1e-10,rtol=1e-8)

    def test_refresh(self):
        k = BasisTrace(self.m,'D')
        replay = Replay(k,self.c,k.prepare)
        changed = self.c.clone()
        changed[0,31,31] += 1e-5
        replay.input.detach().copy_(changed)
        replay.time()
        torch.testing.assert_close(replay.xy,self.m.all_splines(changed),atol=1e-10,rtol=0)
