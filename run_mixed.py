"""Experiment 13. Mixed prescription gradients, throughput and optimization."""
import json
import math
from statistics import median
from time import perf_counter
from pathlib import Path
import torch
from gpu_trace import DeviceSystem
from mixed_lens import Layout, Rigid, GROUPS
from kernel_trace import MultiLens
from run_kernel import Replay, trial, event, COLUMNS
from optics import field_mse


def rel(g,ref):
    return float((g-ref).norm()/ref.norm())


def verify(m,k,p,x):
    x = x.detach().requires_grad_()
    xy = k.detector(p.pack(x))
    ref = p.reference(x)
    g, = torch.autograd.grad(m.loss(xy),x)
    rg, = torch.autograd.grad(m.loss(ref),x)
    torch.testing.assert_close(xy,ref,rtol=0,atol=1e-10)
    torch.testing.assert_close(g,rg,rtol=1e-8,atol=1e-12)
    with torch.no_grad():
        def sample(v):
            return m.loss(k.detector(p.pack(v)))
        def central(h):
            return torch.stack([(sample(x+d)-sample(x-d))/(2*h)
                                for d in torch.eye(len(x),dtype=x.dtype,device=x.device)*h])
        a,b = central(1e-5),central(5e-6)
        fd = (4*b-a)/3
        if not rel(g,fd)<1e-5:
            raise ValueError('Finite difference mismatch')
    return dict(native_relative=rel(g,rg),max_mm=float((xy-ref).detach().norm(dim=-1).max()),
                fd_relative=rel(g,fd),max_abs=(g-fd).abs().max().item(),
                x=x.tolist(),gradient=g.tolist(),reference=rg.tolist(),fd=fd.tolist())


def optimize(m,k,pack,replay,n,steps=100):
    x = m.c.new_zeros(n,requires_grad=replay is None)
    a,b = torch.zeros_like(x),torch.zeros_like(x)
    hist = []
    torch.cuda.synchronize()
    start = perf_counter()
    for i in range(steps):
        if replay is None:
            loss = m.loss(k.detector(pack(x)))
            g, = torch.autograd.grad(loss,x)
        else:
            replay.input.detach().copy_(x)
            replay.train.replay()
            loss,g = replay.loss.detach().clone(),replay.grad
        hist.append((x.detach(),loss.detach()))
        a,b = .9*a+.1*g,.999*b+.001*g.square()
        lr = .003*(1+math.cos(math.pi*i/steps))
        x = (x.detach()-lr*(a/(1-.9**(i+1)))/((b/(1-.999**(i+1))).sqrt()+1e-8))
        x.requires_grad_(replay is None)
    torch.cuda.synchronize()
    ms = 1000*(perf_counter()-start)
    with torch.no_grad():
        hist.append((x.detach(),m.loss(k.detector(pack(x)))))
        h = torch.stack([torch.cat((l.sqrt().view(1)*1000,v)) for v,l in hist])
        if not torch.isfinite(h).all():
            raise ValueError('Invalid path')
    return ms,h


def measure(m,k,pack,n):
    x = m.c.new_zeros(n,requires_grad=True)
    graph = Replay(k,x,pack)
    events = [event() for _ in range(5)]
    eager,played = [],[]
    for i in range(29):
        for j in (i%2,1-i%2):
            row = graph.time() if j else trial(k,x,pack,events)
            if i>=5:
                (played if j else eager).append(row)
    wall = [[],[]]
    endpoints = [[],[]]
    for i in range(4):
        for j in (i%2,1-i%2):
            ms,h = optimize(m,k,pack,graph if j else None,n,5 if i==0 else 100)
            if i:
                wall[j].append(ms)
                endpoints[j].append(h[-1].tolist())
                if not j:
                    baseline = h
                else:
                    replayed = h
    delta = (baseline[:,0]-replayed[:,0]).abs().max().item()
    # Isolate replay correctness from Adam's amplification of roundoff.
    direct_errors = []
    for state in baseline[::10]:
        v = state[1:].detach().clone().requires_grad_()
        loss = m.loss(k.detector(pack(v)))
        g, = torch.autograd.grad(loss,v)
        graph.input.detach().copy_(v.detach())
        graph.train.replay()
        torch.testing.assert_close(graph.loss,loss,atol=1e-13,rtol=0)
        torch.testing.assert_close(graph.grad,g,atol=1e-12,rtol=1e-8)
        direct_errors.append(rel(graph.grad,g))
    return dict(eager=eager,graph=played,wall_ms=wall,history=baseline.tolist(),
                graph_history=replayed.tolist(),max_drift_um=delta,
                medians=[list(map(median,zip(*rows))) for rows in (eager,played)],
                totals=list(map(median,wall)),endpoints=endpoints,replay_error=direct_errors)


@torch.no_grad()
def resample(cases):
    pos = DeviceSystem('asphere',factor=4)
    neg = DeviceSystem('asphere',factor=4)
    neg.rays = tuple(a*a.new_tensor([1.,-1.,1.]) for a in pos.rays)
    layouts = [Layout(m) for m in (pos,neg)]
    for key,row in cases.items():
        x = pos.c.new_tensor(row['history'][-1][1:])
        y,z = [field_mse(p.reference(x)) for p in layouts]
        values = torch.cat((z[1:].flip(0),y))
        row.update(field_um=(values.sqrt()*1000).tolist(),
                   dense_um=float(y.mean().sqrt()*1000),symmetric_um=float(values.mean().sqrt()*1000))


def run():
    torch.set_num_threads(1)
    m = DeviceSystem('asphere')
    p,k = Layout(m),Rigid(m)
    cases = {}
    result = dict(device=torch.cuda.get_device_name(),torch=str(torch.__version__),
                  columns=COLUMNS,rays=k.count,base=p.pack(m.c.new_zeros(57)).tolist(),
                  scale=p.scale.tolist(),cases=cases)
    cases['special'] = measure(m,MultiLens(m,6),lambda x:p.faces+x.view(6,6)*p.scale[:6],36)
    for n in GROUPS:
        row = cases[str(n)] = measure(m,k,p.pack,n)
        print(n,row['totals'],row['history'][-1][0],flush=True)
    torch.testing.assert_close(torch.tensor(cases['special']['history'],dtype=torch.float64),
                               torch.tensor(cases['36']['history'],dtype=torch.float64),atol=1e-8,rtol=0)
    resample(cases)
    for n in GROUPS:
        row = cases[str(n)]
        final = m.c.new_tensor(row['history'][-1][1:])
        row['final_check'] = verify(m,k,p,final)
        row['physical'] = [v.tolist() for v in p.physical(final)]
        print(n,row['dense_um'],row['symmetric_um'],row['final_check']['fd_relative'],flush=True)
    result['initial'] = verify(m,k,p,m.c.new_zeros(57))
    result['skew'] = verify(m,k,p,.05*torch.sin(torch.arange(57,device='cuda',dtype=m.c.dtype)+.3))
    return result


if __name__=='__main__':
    Path(__file__).with_name('mixed_results.json').write_text(json.dumps(run(),allow_nan=False),encoding='utf8')
