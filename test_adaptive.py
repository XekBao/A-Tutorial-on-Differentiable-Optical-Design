import unittest
import torch
from adaptive import Axis, GridTrace, region
from run_adaptive import weights, Check, edit
from variable_fit import Builder


class AdaptiveTest(unittest.TestCase):
    def test_cells(self):
        for k in (16,64,256,512):
            axis = Axis(k,.34)
            e = axis.edges
            x = torch.cat((e[:-1],e[1:]-1e-9,(e[:-1]+e[1:])/2))
            n = k-3
            bin_id = ((x+11)*(4*n/22)).floor().long().clamp(0,4*n-1)
            i = axis.meta[bin_id].long()
            i += (x>=e[i+1]).long()
            self.assertTrue(torch.equal(i,torch.arange(n).repeat(3)))
            g = e.new_tensor([1,2,3])
            knots = torch.cat((e[0]-g.flip(0)*axis.width[0],e,e[-1]+g*axis.width[-1]))
            torch.testing.assert_close(axis.weights(x),weights(x,knots),atol=1e-10,rtol=1e-11)

    def test_region(self):
        self.assertEqual(len(region(64,0,28,28,8)),121)
        self.assertEqual(region(64,5,63,63,1).tolist(),[6*61*61-1])
        self.assertEqual(region(64,0,0,0,1).tolist(),[0])
        with self.assertRaises(ValueError):
            region(64,1,62,62,8)

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
    def test_cache(self):
        m = Check('asphere')
        c = Builder('cuda',32).build(torch.stack(m.faces),'D')
        meta = torch.stack([Axis(32,s).meta for s in [0,.06,.12,.18,.24,.34]])
        for cfg in (None,meta):
            k = GridTrace(m,32,cfg)
            full = GridTrace(m,32,cfg)
            k.initialize(c,0,12,12,8)
            for sign in (1,-1,0):
                v = edit(c,sign).requires_grad_()
                a,b = k.prepare(v),full.prepare(v)
                torch.testing.assert_close(a,b,atol=1e-12,rtol=0)
                seed = torch.cos(b.detach())
                torch.testing.assert_close(torch.autograd.grad(a,v,seed)[0],
                                           torch.autograd.grad(b,v,seed)[0],atol=1e-11,rtol=0)
            v = c.clone().requires_grad_()
            loss = k.loss(k.detector(k.prepare(v)))
            k.prepare(c)
            with self.assertRaises(RuntimeError):
                torch.autograd.grad(loss,v)
