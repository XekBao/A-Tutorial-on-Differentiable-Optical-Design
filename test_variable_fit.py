import unittest
import torch
from gpu_trace import DeviceSystem
from kernel_trace import MultiLens
from variable_fit import Builder, Variables


class TestVariables(unittest.TestCase):
    def test_selection(self):
        faces = tuple(torch.arange(36,dtype=torch.float64).reshape(6,6))
        for n in [1,6,18,36]:
            v = Variables(faces,n)
            x = torch.ones(n,dtype=torch.float64)
            self.assertEqual(int((v.rows(x)!=v.base).sum()),n)
        with self.assertRaises(ValueError):
            Variables(faces,7)

    def test_projection(self):
        b = Builder('cpu')
        f = torch.tensor([[.025,-.5,.01,.02,.003,.004]],dtype=torch.float64,requires_grad=True)
        b.refresh(f)
        probe = torch.linspace(-.5,1,4096,dtype=f.dtype).view(1,64,64)
        def pair(mode):
            c = b.build(f,mode)
            return c,torch.autograd.grad((c*probe).sum(),f)[0]
        ref = pair('B')
        for mode in 'CDE':
            torch.testing.assert_close(pair(mode),ref,atol=1e-9,rtol=1e-10)

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
    def test_all_faces(self):
        m = DeviceSystem('asphere')
        k = MultiLens(m,6)
        v = Variables(m.faces,36)
        x = torch.linspace(-.02,.03,36,device='cuda',dtype=torch.float64,requires_grad=True)
        f = v.rows(x)
        m.faces = f.unbind()
        xy = m.detector(f[0],check=True)
        out = k.detector(f)
        torch.testing.assert_close(out,xy,atol=1e-10,rtol=0)
        ref = torch.autograd.grad(m.loss(xy),f)[0]
        torch.testing.assert_close(torch.autograd.grad(m.loss(out),f)[0],ref,atol=1e-10,rtol=1e-9)
        with self.assertRaises(ValueError):
            k.detector(f[0])
        with self.assertRaises(ValueError):
            MultiLens(m,7)
