import unittest

import torch
from mirror import DT, TERMS, METHODS, initial, launch, loss, surface, intersect, reflect, trace


class MirrorTests(unittest.TestCase):
    def test_plane(self):
        c = torch.zeros(66,dtype=DT)
        p,d = launch(3)
        expected = p[:,:2]+90*d[:,:2]/d[:,2:]
        for flags in METHODS.values():
            torch.testing.assert_close(trace(c,(p,d),*flags),expected)

    def test_polynomial_and_normal(self):
        c = initial()
        h = torch.tensor([[3.,-6.,40.1]],dtype=DT,requires_grad=True)
        x,y,z = h.unbind(-1)
        f = z-40-sum(a*(x/10)**i*(y/10)**j for a,(i,j) in zip(c,TERMS))
        residual,n = surface(c,h)
        torch.testing.assert_close(f,residual)
        torch.testing.assert_close(n,torch.autograd.grad(f.sum(),h)[0])

    def test_reflection(self):
        rays = launch(5)
        _,n = intersect(initial(),rays,True)
        d = rays[1]
        out = reflect(d,n,True)
        torch.testing.assert_close(out.norm(dim=1),d.norm(dim=1))
        torch.testing.assert_close(out,reflect(d,-n,False))
        torch.testing.assert_close(reflect(out,n,False),d)

    def test_derivatives(self):
        c = initial().requires_grad_()
        rays = launch(4)
        self.assertEqual(len(TERMS),66)
        for k in METHODS:
            g, = torch.autograd.grad(loss(c,rays,k),c)
            for index in (0,4,55,60,65):
                step = torch.zeros_like(c)
                step[index] = 5e-6
                with torch.no_grad():
                    fd = (loss(c+step,rays,'A')-loss(c-step,rays,'A'))/1e-5
                torch.testing.assert_close(g[index],fd,rtol=1e-6,atol=1e-8)
