import unittest
import torch
from fit_surface import DT, analytic, basis, detector, evaluate, fit, grid, reference, validation


class FitTests(unittest.TestCase):
    def test_tensor_fit(self):
        c = reference('mirror')
        matrix,_ = fit(c,8,48)
        x = grid(48)
        b = basis(x,8)
        z = analytic(c,torch.cartesian_prod(x,x))[0].view(48,48)
        self.assertLess(float((b.T@(b@matrix@b.T-z)@b).abs().max()),1e-11)

    def test_quadratic_reproduction(self):
        c = reference('mirror')
        c[6:] = 0
        p = validation(213)
        torch.testing.assert_close(evaluate(fit(c,4,64),p),analytic(c,p),atol=1e-12,rtol=0)
        torch.testing.assert_close(detector(c,fit(c,4,64)),detector(c),atol=1e-11,rtol=0)

    def test_slopes(self):
        for name in ('mirror','asphere'):
            c = reference(name)
            for hybrid in (False,True):
                p = validation(50).requires_grad_()
                z,s = evaluate(fit(c,16,128,hybrid),p)
                torch.testing.assert_close(torch.autograd.grad(z.sum(),p)[0],s,atol=1e-11,rtol=0)

    def test_convergence(self):
        p = validation(2048)
        for name in ('asphere','mirror','initial'):
            c = reference(name)
            z = analytic(c,p)[0]
            errors = [(evaluate(fit(c,k,256),p)[0]-z).square().mean().sqrt() for k in (16,32)]
            self.assertLess(float(errors[1]),1e-7)
            self.assertLess(float(errors[1]/errors[0]),.1)
        with self.assertRaises(ValueError):
            basis(torch.tensor([11.],dtype=DT),8)
