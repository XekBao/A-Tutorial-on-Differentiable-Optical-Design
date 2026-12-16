import unittest
from dataclasses import replace

import torch

from experiment import best_gap, gradient_check, optimize
from optics import Setup, bundle, field_mse, interface, trace


class SingletTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.setup = Setup()
        cls.rays = bundle(cls.setup, 12, 24)
        cls.control, cls.result, _ = optimize(cls.setup, cls.rays)

    def test_gradient(self):
        gradient_check(self.setup, self.rays, self.control)

    def test_power_invariant(self):
        s = self.setup
        n = s.indices[1]
        for c1, _ in (self.control, self.result):
            c2 = s.back_curvature(c1)
            power = (n - 1) * (c1 - c2 + (n - 1) * s.thickness / n * c1 * c2)
            self.assertAlmostEqual(float(1/power), s.efl, places=11)

    def test_improves_over_best_focus_on_new_samples(self):
        rays = bundle(self.setup, 48, 72, rotation=.037)
        c0 = self.control[0]
        gap = best_gap(self.setup, rays, c0)
        initial = field_mse(trace(self.setup, rays, c0, gap)).mean()
        final = field_mse(trace(self.setup, rays, *self.result)).mean()
        self.assertLess(final, initial * .95)
        c1, gap1 = self.result
        self.assertAlmostEqual(float(gap1), float(best_gap(self.setup, self.rays, c1)), places=5)

    def test_matrix_layers(self):
        from paraxial import layers, propagate
        c1, gap = self.control
        mats = layers(self.setup, c1, gap)
        combined = mats[3] @ mats[2] @ mats[1] @ mats[0]
        self.assertAlmostEqual(-1/combined[1, 1, 0].item(), self.setup.efl, places=10)
        torch.testing.assert_close(combined.det(), torch.ones_like(combined.det()))
        params = torch.stack(self.control).requires_grad_()
        self.assertTrue(torch.autograd.gradcheck(
            lambda x: field_mse(propagate(self.setup, self.rays, *x)), params))
        tiny = replace(self.setup, fields=(0.,), pupil_radius=.001)
        rays = bundle(tiny, 2, 4)
        torch.testing.assert_close(trace(tiny, rays, c1, gap),
                                   propagate(tiny, rays, c1, gap), atol=1e-10, rtol=0)

    def test_clipping_rejected(self):
        with self.assertRaisesRegex(ValueError, "clipped"):
            trace(replace(self.setup, clear_radius=7.), self.rays, *self.control)

    def test_plane_limit_and_total_internal_reflection(self):
        p = torch.tensor([[0., 0., -1.]], dtype=torch.float64)
        d = p.new_tensor([[.8, 0., .6]])
        hit, out = interface(p, d, 0., 0., p.new_tensor(1.), 10.)
        torch.testing.assert_close(hit, p.new_tensor([[4/3, 0., 0.]]))
        torch.testing.assert_close(out, d)
        with self.assertRaisesRegex(ValueError, "total internal"):
            interface(p, d, 0., 0., p.new_tensor(1.5), 10.)

    def test_polychromatic_centroid(self):
        xy = torch.tensor([[[[-1., 0.]], [[1., 0.]]]])
        self.assertEqual(field_mse(xy).item(), 1.)


if __name__ == "__main__":
    unittest.main()

