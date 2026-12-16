import unittest
import torch
from gpu_trace import DeviceSystem,DeviceProjection
from kernel_trace import KernelSystem
from run_kernel import Replay,identity


@unittest.skipUnless(torch.cuda.is_available(),'Experiment 11 requires CUDA')
class FusedTests(unittest.TestCase):
    def test_vjp_at_perturbed_design(self):
        for name in ('asphere','mirror','initial'):
            m = DeviceSystem(name)
            kernel = KernelSystem(m)
            for c in (m.c,DeviceProjection(64,m.lens,'cuda')(m.c)):
                delta = torch.arange(c.numel(),device=c.device,dtype=c.dtype).cos().reshape_as(c)
                x = (c+delta*1e-6).requires_grad_()
                ref = m.detector(x,check=True)
                xy = kernel.detector(x)
                torch.testing.assert_close(ref,xy,atol=1e-10,rtol=0)
                # Nonuniform upstream weights test the full detector VJP.
                w = torch.arange(ref.numel(),device=c.device,dtype=c.dtype).sin().reshape_as(ref)
                g, = torch.autograd.grad(xy,x,w)
                expected, = torch.autograd.grad(ref,x,w)
                self.assertLess(float((g-expected).norm()/expected.norm()),1e-8)

    def test_replay_changed_input(self):
        m = DeviceSystem('mirror')
        k = KernelSystem(m)
        x = m.c.clone().requires_grad_()
        graph = Replay(k,x,identity)
        with torch.no_grad():
            graph.input[4] += .0001
        graph.time()
        xy = m.detector(graph.input,check=True)
        g, = torch.autograd.grad(m.loss(xy),graph.input)
        torch.testing.assert_close(graph.xy,xy,rtol=0,atol=1e-10)
        torch.testing.assert_close(graph.grad,g,rtol=1e-8,atol=1e-10)

    def test_shape_guard(self):
        m = DeviceSystem('mirror')
        k = KernelSystem(m)
        with self.assertRaises(ValueError):
            k.detector(m.c.new_zeros(32,32))
        with self.assertRaises(ValueError):
            k.detector(m.c.float())
