import unittest
from dataclasses import replace
import torch

from nonlinear import SphereHit, compact_trace, matrix_interface, matrix_trace
from optics import Setup, bundle, field_mse, trace


class MatrixTests(unittest.TestCase):
    def test_implicit_vjp(self):
        q = torch.tensor([[1., 2., -5.], [-1., 0., -5.]], dtype=torch.float64,
                         requires_grad=True)
        d = q.new_tensor([[0., .1, .995]], requires_grad=True)
        for c in (.025, 0., -.025):
            self.assertTrue(torch.autograd.gradcheck(
                SphereHit.apply, (q, d, q.new_tensor(c, requires_grad=True))))

    def test_matrix_and_compact(self):
        s = Setup()
        rays = bundle(s, 5, 12, rotation=.032)
        for c in (.01, .02222, .04):
            params = torch.tensor([c, 41.], dtype=torch.float64, requires_grad=True)
            expected = trace(s, rays, *params)
            grad, = torch.autograd.grad(field_mse(expected).mean(), params)
            for model in (matrix_trace, compact_trace):
                xy = model(s, rays, *params)
                torch.testing.assert_close(xy, expected, rtol=0, atol=1e-11)
                actual, = torch.autograd.grad(field_mse(xy).mean(), params)
                torch.testing.assert_close(actual, grad, rtol=1e-10, atol=1e-12)

    def test_invalid_rays(self):
        p = torch.tensor([[0., 0., -1.]], dtype=torch.float64)
        d = p.new_tensor([[.8, 0., .6]])
        with self.assertRaisesRegex(ValueError, "total internal"):
            matrix_interface(p, d, 0., 0., p.new_tensor(1.5), 10.)
        with self.assertRaisesRegex(ValueError, "clipped"):
            matrix_trace(replace(Setup(), clear_radius=6.), bundle(Setup(), 4, 8),
                         p.new_tensor(.02), p.new_tensor(41.))
        with self.assertRaisesRegex(ValueError, "tangent"):
            SphereHit.apply(p.new_tensor([[1., 0., -2.]]),
                            p.new_tensor([[0., 0., 1.]]), p.new_tensor(1.))
