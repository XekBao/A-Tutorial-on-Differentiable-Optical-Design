import unittest
import torch

from aiming import (AREA, DT, adaptive_nodes, aim, aimed, design, disk, hard, launch,
                    mapping, margin, prefix, soft, targets)
from run_aiming import gradients
from triplet import trace


class AimingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_cutout_and_area(self):
        h = torch.tensor([[0.,0.], [2.,3.], [-2.,3.], [1.,3.], [4.,0.]], dtype=DT)
        self.assertEqual((margin(h) >= 0).tolist(), [True, False, True, True, False])
        _, w = targets(5)
        self.assertAlmostEqual(w.sum().item(), 7.6*4.1 + 4.8*2.2, places=11)

    def test_split_ray_and_jacobian(self):
        x = design()
        p = disk(2)
        hit, rays, j = mapping(x, p, False)
        xy = trace(x, rays, True, start=4)
        torch.testing.assert_close(xy, trace(x, launch(p), True))
        for k in range(2):
            dp = torch.zeros_like(p)
            dp[..., k] = 1e-5
            fd = (prefix(x, p+dp)[0]-prefix(x, p-dp)[0])/2e-5
            torch.testing.assert_close(j[..., k], fd, atol=1e-8, rtol=1e-7)

    def test_inverse_gradient_and_flux(self):
        x = design().requires_grad_()
        results = [gradients(lambda t: aimed(t, 5, imp), x) for imp in (False, True)]
        torch.testing.assert_close(results[0][0], results[1][0])
        torch.testing.assert_close(results[0][1], results[1][1], rtol=1e-8, atol=1e-10)
        self.assertLess(results[1][2]["max_aim_error_mm"], 1e-10)
        self.assertTrue(.19 < results[1][0][0] < .22)
        dx = torch.linspace(-1,1,len(x), dtype=DT)*1e-5
        with torch.no_grad():
            diff = (aimed(x+dx, 5, True)[0]-aimed(x-dx, 5, True)[0])/2
        torch.testing.assert_close(results[1][1] @ dx, diff, rtol=1e-5, atol=1e-12)

    def test_quadrature_and_boundary(self):
        x = design().requires_grad_()
        with torch.no_grad():
            _, a, probes = adaptive_nodes(x, 4)
            self.assertGreater(probes, 0)
            self.assertAlmostEqual(a.sum().item(), 1., places=12)
        _, gh, _ = gradients(lambda t: hard(t, 5), x)
        _, gs, _ = gradients(lambda t: soft(t, 4), x)
        self.assertEqual(gh[0].norm().item(), 0)
        self.assertGreater(gs[0].norm().item(), 0)
        self.assertTrue(torch.isfinite(gs).all())
        torch.testing.assert_close(gs[0,24:36], torch.zeros(12,dtype=DT))

    def test_infeasible_target(self):
        with self.assertRaisesRegex(ValueError, "entrance pupil"):
            aim(design(), torch.tensor([[[[9.,0.]]]],dtype=DT).expand(3,3,1,2), True)

