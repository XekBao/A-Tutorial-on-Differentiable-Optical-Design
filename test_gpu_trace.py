import unittest
import torch
from trace_compare import System, Projection
from gpu_trace import DeviceSystem, DeviceProjection


class DeviceTests(unittest.TestCase):
    def compare(self,device):
        for name in ('asphere','mirror','initial'):
            cpu = System(name)
            model = DeviceSystem(name,device)
            if cpu.lens:
                cpu.rays = tuple(t[:,:,:47,:] for t in cpu.rays)
            else:
                cpu.rays = tuple(t[::83] for t in cpu.rays)
            model.rays = tuple(t.to(device) for t in cpu.rays)
            for k in (None,32,64):
                x = cpu.c.clone().requires_grad_()
                y = model.c.clone().requires_grad_()
                a = Projection(k,cpu.lens)(x) if k else x
                b = DeviceProjection(k,cpu.lens,device)(y) if k else y
                xy = cpu.detector(a)
                uv = model.detector(b,check=True)
                torch.testing.assert_close(uv.cpu(),xy,atol=1e-10,rtol=0)
                gx, = torch.autograd.grad(cpu.loss(xy),x)
                gy, = torch.autograd.grad(model.loss(uv),y)
                torch.testing.assert_close(gy.cpu(),gx,atol=1e-9,rtol=1e-8)

    def test_device_equations(self):
        self.compare('cpu')

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
    def test_cuda(self):
        self.compare('cuda')
