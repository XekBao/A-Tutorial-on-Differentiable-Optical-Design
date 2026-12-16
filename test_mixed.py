import unittest
import torch
from gpu_trace import DeviceSystem
from mixed_lens import Layout, Rigid, rotation
from fit_ray import hit
from variable_fit import Builder


class MixedTest(unittest.TestCase):
    def test_maps(self):
        m = DeviceSystem('asphere','cpu')
        p = Layout(m)
        x = m.c.new_zeros(57)
        maps = p.pack(x)[54:].reshape(7,3,4)
        torch.testing.assert_close(maps[1:,:,3],-torch.stack(m.shifts))
        x[50:56] = x.new_tensor([.2,-.3,.4,-.2,.3,.4])
        r = rotation(p.physical(x)[5])
        torch.testing.assert_close(r.transpose(1,2)@r,p.eye.expand(3,3,3))
        torch.testing.assert_close(p.pack(x)[54:].reshape(7,3,4)[1::2,:,3],
                                   -torch.stack(m.shifts[::2]),atol=1e-12,rtol=0)

    def test_fit_ray(self):
        m = DeviceSystem('asphere','cpu')
        c = Builder('cpu').build(torch.stack(m.faces[:1]),'D')[0]
        dx = c.new_zeros((),requires_grad=True)
        g, = torch.autograd.grad(hit(m,c,dx)[2],dx)
        fd = (hit(m,c,dx+1e-5)[2]-hit(m,c,dx-1e-5)[2])/2e-5
        torch.testing.assert_close(g,fd,atol=1e-9,rtol=0)

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
    def test_rigid(self):
        m = DeviceSystem('asphere')
        k,p = Rigid(m),Layout(m)
        x = (.04*torch.arange(57,device='cuda',dtype=m.c.dtype).cos()).requires_grad_()
        out,ref = k.detector(p.pack(x)),p.reference(x)
        torch.testing.assert_close(out,ref,atol=1e-10,rtol=0)
        seed = torch.cos(out.detach()*2)/k.count
        torch.testing.assert_close(torch.autograd.grad(out,x,seed)[0],
                                   torch.autograd.grad(ref,x,seed)[0],atol=1e-11,rtol=1e-8)
        with self.assertRaises(ValueError):
            k.detector(x)
