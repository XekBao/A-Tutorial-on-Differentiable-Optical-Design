import unittest
import torch
from aiming import aimed, design, margin
from boundary import boundary, edges
from run_aiming import gradients


class BoundaryTests(unittest.TestCase):
    def test_rim(self):
        q,n,w = edges(4)
        self.assertAlmostEqual(float(w.sum()),27.8)
        self.assertTrue((margin(q-1e-6*n)>0).all())
        self.assertTrue((margin(q+1e-6*n)<0).all())
        self.assertAlmostEqual(float(((q[0,0]*n).sum(-1)*w).sum()/2),41.72)

    def test_transport(self):
        x = design().requires_grad_()
        v,g,_ = gradients(lambda t:boundary(t,6),x)
        a,b,_ = gradients(lambda t:aimed(t,10,True),x)
        torch.testing.assert_close(v,a,atol=1e-7,rtol=1e-6)
        self.assertTrue(((g-b).norm(dim=1)<1e-6*b.norm(dim=1)).all())
        v0,g0,_ = gradients(lambda t:boundary(t,6,include_edge=False),x)
        torch.testing.assert_close(v0,v)
        self.assertEqual(float(g0[0].norm()),0.)
        torch.testing.assert_close(g[:,24:36],g0[:,24:36])
        torch.testing.assert_close(g[:,38],g0[:,38])
