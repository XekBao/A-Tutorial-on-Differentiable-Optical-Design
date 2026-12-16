"""Control for Experiment 13. Equal field weights including both signs."""
from pathlib import Path
import json
import torch
from gpu_trace import DeviceSystem
from mixed_lens import Layout, Rigid, GROUPS
from run_mixed import optimize, resample
from run_kernel import Replay
from optics import field_mse


class Both:
    def __init__(self,m):
        mirror = DeviceSystem('asphere')
        mirror.rays = tuple(a*a.new_tensor([1.,-1.,1.]) for a in mirror.rays)
        self.pos,self.neg = Rigid(m),Rigid(mirror)
        self.c = m.c

    def detector(self,c):
        return torch.cat((self.neg.detector(c)[1:].flip(0),self.pos.detector(c)))

    def loss(self,xy):
        return field_mse(xy).mean()


if __name__=='__main__':
    torch.set_num_threads(1)
    m = DeviceSystem('asphere')
    both = Both(m)
    p = Layout(m)
    cases = {}
    for n in GROUPS:
        replay = Replay(both,m.c.new_zeros(n),p.pack)
        ms,h = optimize(both,both,p.pack,replay,n)
        x = h[-1,1:]
        torch.testing.assert_close(both.loss(both.detector(p.pack(x))).sqrt()*1000,h[-1,0])
        cases[str(n)] = dict(history=h.tolist(),physical=[v.tolist() for v in p.physical(x)])
    resample(cases)
    for n,r in cases.items():
        print(n,r['history'][-1][0],r['symmetric_um'],r['field_um'])
    Path(__file__).with_name('symmetric_results.json').write_text(json.dumps(cases,allow_nan=False))
