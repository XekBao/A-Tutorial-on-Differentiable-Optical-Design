import unittest
import torch
from run_order import profiles, detector, DT, basis, tables, reference


class OrderTests(unittest.TestCase):
    def test_derivatives(self):
        v = torch.tensor([.01,.65,1.],dtype=DT,requires_grad=True)
        for _,_,value,d in profiles(v):
            self.assertEqual(value[-1].item(),1.)
            g, = torch.autograd.grad(value.sum(),v,retain_graph=True)
            torch.testing.assert_close(g,d)

    def test_masked_solution(self):
        # Independent full-axis design matrix and SVD, no symmetry folding.
        k,n = 8,32
        base = reference('asphere').clone()
        base[2:] = 0
        co,_ = tables(k,n,base)
        x = (torch.arange(-n,n,dtype=DT)+.5)*10/n
        b = basis(x,k)
        v = (x[:,None]**2+x[None,:]**2)/100
        mask = v<=1
        i,j = torch.where(mask)
        A = (b[i,:,None]*b[j,None,:]).flatten(1)
        z = v[mask]**50
        ref = torch.linalg.lstsq(A,z,driver='gelsd').solution
        torch.testing.assert_close(A@ref,A@co[-2].flatten(),atol=1e-9,rtol=1e-8)

    def test_snell(self):
        p = torch.zeros(2,2,dtype=DT)
        s = torch.tensor([[0.,0.],[.75,0.]],dtype=DT)
        xy = detector(p,p[:,0],s)
        # sin(incidence)=0.6, sin(transmission)=0.4.
        expected = 30*torch.tan(torch.asin(p.new_tensor(.4))-torch.asin(p.new_tensor(.6)))
        torch.testing.assert_close(xy[1,0],expected)
        self.assertEqual(xy[0].norm(),0)
