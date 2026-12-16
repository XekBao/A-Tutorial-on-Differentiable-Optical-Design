import unittest
import torch
from basis_trace import BasisTrace
from run_basis import Reference
from variable_fit import Builder


class DensityTest(unittest.TestCase):
    def test_grid_scaling(self):
        for k in (16,33,128,512):
            b = Builder('cpu',k)
            self.assertGreaterEqual(b.samples,2*k)
            torch.testing.assert_close(b.P@b.B,torch.eye(k,dtype=b.P.dtype),
                                       rtol=0,atol=1e-11)
            f = b.P.new_tensor([[.025,-.4,.02,-.01,.002,.001]])
            torch.testing.assert_close(b.build(f,'C'),b.build(f,'D'),atol=1e-11,rtol=0)

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
    def test_odd_grid(self):
        m = Reference('asphere')
        c = Builder('cuda',33).build(torch.stack(m.faces),'D').requires_grad_()
        ref = m.all_splines(c)
        g, = torch.autograd.grad(m.loss(ref),c)
        for method in 'ABCD':
            k = BasisTrace(m,method,33)
            xy = k.detector(k.prepare(c))
            torch.testing.assert_close(xy,ref,atol=1e-10,rtol=0)
            torch.testing.assert_close(torch.autograd.grad(m.loss(xy),c)[0],g,atol=1e-10,rtol=1e-8)
            with self.assertRaises(ValueError):
                k.prepare(c[:,:32,:32])
        with self.assertRaises(ValueError):
            BasisTrace(m,'D',3)
