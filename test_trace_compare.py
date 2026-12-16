import unittest
import torch
from fit_surface import detector, fit
from trace_compare import Projection, System


class MatchedTests(unittest.TestCase):
    def test_projection(self):
        for name in ('asphere','initial','mirror'):
            m = System(name)
            c = m.c.clone()
            c[-1] += .0002
            project = Projection(32,m.lens,128)
            torch.testing.assert_close(project(c),fit(c,32,128)[0],rtol=0,atol=1e-10)

    def test_detector(self):
        for name in ('asphere','mirror','initial'):
            m = System(name)
            table = Projection(32,m.lens)(m.c)
            torch.testing.assert_close(m.detector(m.c),detector(m.c),atol=1e-10,rtol=0)
            torch.testing.assert_close(m.detector(table),detector(m.c,(table,None)),atol=1e-10,rtol=0)

    def test_common_gradient(self):
        for name in ('asphere','mirror'):
            m = System(name)
            c = m.c.clone().requires_grad_()
            if m.lens:
                m.rays = tuple(t[:,:,:31,:] for t in m.rays)
            else:
                m.rays = tuple(t[:151] for t in m.rays)
            project = Projection(32,m.lens,128)
            value = lambda v:m.loss(m.detector(project(v)))
            g, = torch.autograd.grad(value(c),c)
            direction = torch.arange(1,len(c)+1,dtype=c.dtype).cos()
            direction /= direction.norm()
            h = 1e-7
            with torch.no_grad():
                fd = (value(c+h*direction)-value(c-h*direction))/(2*h)
            torch.testing.assert_close(g@direction,fd,rtol=1e-5,atol=2e-8)
