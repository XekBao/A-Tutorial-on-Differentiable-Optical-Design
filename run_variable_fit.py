"""Benchmark fixed-budget fits and audit designs with the native prescription."""
import json
import math
import statistics
from pathlib import Path
from time import perf_counter
import torch
from gpu_trace import DeviceSystem
from kernel_trace import MultiLens
from variable_fit import Builder, Variables

STEPS = 100
PERIOD = 10
MODES = 'ABCDE'


def metrics(g,ref):
    return [(g-ref).norm()/ref.norm(), (g@ref)/(g.norm()*ref.norm())]


class Case:
    def __init__(self,m,b,n):
        self.v = Variables(m.faces,n)
        self.k = MultiLens(m,len(self.v.base))
        self.b = b
        self.zero = m.c.new_zeros(n)

    def loss(self,x,mode,refresh=False):
        f = self.v.rows(x)
        if refresh and mode=='E':
            self.b.refresh(f)
        return self.k.loss(self.k.detector(self.b.build(f,mode)))

    def run(self,mode,steps=STEPS,profile=False):
        # Out-of-place Adam keeps the parameter trajectory for offline validation.
        events = [[torch.cuda.Event(enable_timing=True) for _ in range(5)]
                  for i in range(steps)] if profile else None
        x = self.zero.clone().requires_grad_()
        m,v = torch.zeros_like(x),torch.zeros_like(x)
        history = []
        torch.cuda.synchronize()
        start = perf_counter()
        for i in range(steps):
            if profile:
                a,b,c,d,e = events[i]
                a.record()
            f = self.v.rows(x)
            if mode=='E' and i%PERIOD==0:
                self.b.refresh(f)
            table = self.b.build(f,mode)
            if profile:
                b.record()
            loss = self.k.loss(self.k.detector(table))
            if profile:
                c.record()
            g, = torch.autograd.grad(loss,x)
            if profile:
                d.record()
            history.append((x.detach(),loss.detach(),g))
            m = .9*m+.1*g
            v = .999*v+.001*g.square()
            lr = .003*(1+math.cos(math.pi*i/steps))
            x = (x.detach()-lr*(m/(1-.9**(i+1)))/((v/(1-.999**(i+1))).sqrt()+1e-8)).requires_grad_()
            if profile:
                e.record()
        torch.cuda.synchronize()
        ms = 1000*(perf_counter()-start)
        parts = []
        if profile:
            for a,b,c,d,e in events:
                parts.append([a.elapsed_time(b),b.elapsed_time(c),c.elapsed_time(d),
                              d.elapsed_time(e),a.elapsed_time(e)])
        # Do not refresh E at the endpoint. Measure the actual stale surrogate.
        last = self.loss(x,mode)
        history.append((x.detach(),last.detach(),torch.autograd.grad(last,x)[0]))
        if not torch.isfinite(torch.stack([l for _,l,_ in history])).all():
            raise ValueError('Invalid path or loss')
        return ms,parts,history

    def audit(self,hist):
        rows = []
        for x,loss,g in hist:
            v = x.clone().requires_grad_()
            true = self.loss(v,'A')
            ref, = torch.autograd.grad(true,v)
            rows.append(torch.cat([torch.stack([1000*loss.sqrt(),1000*true.detach().sqrt(),
                                               *metrics(g,ref),ref.norm()]),x]))
        rows = torch.stack(rows)
        if not torch.isfinite(rows).all():
            raise ValueError('Invalid native audit')
        return rows.tolist()

    @torch.no_grad()
    def fd(self,mode,history):
        if mode=='E':
            self.b.refresh(self.v.base)
        x,_,g = history[0]
        diffs = []
        for h in (1e-5,5e-6):
            grad = torch.stack([(self.loss(x+d,mode)-self.loss(x-d,mode))/(2*h)
                                for d in torch.eye(len(x),device=x.device,dtype=x.dtype)*h])
            diffs.append(grad)
        ref = (4*diffs[1]-diffs[0])/3
        err = float(metrics(g,ref)[0])
        if not err<1e-6:
            raise ValueError((mode,err))
        return dict(relative=err,gradient=g.tolist(),extrapolated=ref.tolist())


def benchmark(case):
    results = {mode:dict(wall_ms=[],end_um=[]) for mode in MODES}
    for mode in MODES:
        case.run(mode,steps=5,profile=True)
    for i in range(5):
        for mode in MODES[i:]+MODES[:i]:
            ms,_,hist = case.run(mode)
            row = results[mode]
            row['wall_ms'].append(ms)
            row['end_um'].append(float(case.loss(hist[-1][0],'A').sqrt()*1000))
    for mode,row in results.items():
        _,parts,hist = case.run(mode,profile=True)
        row['stages'] = parts
        row['history'] = case.audit(hist)
        row['fd'] = case.fd(mode,hist)
        row['mean_ms'] = list(map(statistics.mean,zip(*parts)))
        row['median_wall_ms'] = statistics.median(row['wall_ms'])
        print(case.v.n,mode,round(row['median_wall_ms'],2),row['history'][-1][:4],flush=True)
    return results


if __name__=='__main__':
    torch.set_num_threads(1)
    system = DeviceSystem('asphere')
    builder = Builder('cuda')
    data = dict(device=torch.cuda.get_device_name(),torch=str(torch.__version__),
                rays=system.rays[0].numel()//3,base=torch.stack(system.faces).tolist(),
                gaps=[float(d[-1]) for d in system.shifts],steps=STEPS,period=PERIOD,
                columns=['surrogate_um','native_um','relative','cosine','native_norm','x...'],
                stages=['build','trace_loss','backward','adam','total'],cases={})
    for n in (1,6,18,36):
        data['cases'][n] = benchmark(Case(system,builder,n))
        Path(__file__).with_name('variable_fit_results.json').write_text(
            json.dumps(data,allow_nan=False),encoding='utf8')
