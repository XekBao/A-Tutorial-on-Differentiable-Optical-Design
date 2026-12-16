import unittest
import numpy as np
import torch
from scaling import Mirror, CASES, METHODS, cubic
from scaling_reference import oracle


class ScalingTests(unittest.TestCase):
    def test_reference(self):
        for k in CASES:
            m = Mirror(k,64)
            value,grad,_ = oracle(k,64)
            for method in METHODS[2:]:
                v,g = m.compute(m.zero,method)
                self.assertAlmostEqual(v.item(),value,places=12)
                np.testing.assert_allclose(g.numpy(),grad,rtol=1e-9,atol=2e-11)

    def test_nonzero_deformation(self):
        for key in CASES:
            m = Mirror(key,96)
            u = torch.arange(m.size,dtype=m.zero.dtype)
            c = 1e-4*u.sin()
            v,g = m.adjoint(c)
            for method in METHODS[2:4]:
                torch.testing.assert_close(m.compute(c,method),(v,g),atol=1e-11,rtol=1e-10)
            a = u.cos()/u.cos().norm()
            fd = (m.trace(c+1e-6*a)-m.trace(c-1e-6*a))/2e-6
            torch.testing.assert_close(g@a,fd,atol=1e-8,rtol=1e-7)

    def test_fd(self):
        m = Mirror('xy2',64)
        _,ref,_ = oracle('xy2',64)
        for method,tol in [('forward',1e-4),('central',1e-8)]:
            g = m.compute(m.zero,method)[1].numpy()
            self.assertLess(np.linalg.norm(g-ref)/np.linalg.norm(ref),tol)

    def test_partition(self):
        _,b,db,ddb = cubic(torch.linspace(-10.,10.,91,dtype=torch.float64),61/21,True)
        for x,expected in [(b,1.),(db,0.),(ddb,0.)]:
            torch.testing.assert_close(x.sum(1),torch.full_like(x[:,0],expected))
