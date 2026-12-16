import unittest

import torch
from optics import bundle
from triplet import S, initial, loss, trace, intersect, prescription, optimize, TOL, residual
from run_triplet import gradient_check, metrics


class TripletTests(unittest.TestCase):
    def test_all_derivatives(self):
        x = initial()
        x[:] = torch.linspace(-.24, .24, x.numel())
        check = gradient_check(x, bundle(S, 3, 8, .037))
        self.assertLess(check["relative_l2"], 1e-9)
        self.assertEqual(len(check["gradients"]), 39)

    def test_convergence_and_backprop(self):
        rays = bundle(S, 4, 8)
        face = prescription(initial())[0][0]
        h, _ = intersect(*rays, face, True)
        self.assertLessEqual(float(residual(h, face)[0].abs().max()), TOL)
        x = initial().requires_grad_()
        stats = []
        value = loss(x, rays, True, stats)
        self.assertEqual(len(stats), 6)
        self.assertGreater(min(stats), 1)
        value.backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        torch.testing.assert_close(trace(x, rays, True), trace(x, rays, False))

    def test_small_optimization(self):
        rays = bundle(S, 5, 8)
        a, _ = optimize(rays, True, 4)
        b, _ = optimize(rays, False, 4)
        torch.testing.assert_close(a, b, atol=1e-9, rtol=1e-9)
        test = bundle(S, 7, 12, .02)
        self.assertLess(metrics(a, test)["rms_um"], metrics(initial(), test)["rms_um"])

    def test_domain_failure(self):
        q = torch.tensor([[100., 0., -5.]], dtype=torch.float64)
        with self.assertRaisesRegex(ValueError, "Invalid sag"):
            intersect(q, q.new_tensor([[0., 0., 1.]]), prescription(initial())[0][0], True)
