"""Reproduce Experiment 06 without overwriting the report snapshot."""
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter
from weakref import WeakValueDictionary

import torch
from mirror import METHODS, TERMS, initial, intersect, launch, loss, surface, dot


def relative(g, ref):
    return float((g-ref).norm()/ref.norm())


@torch.no_grad()
def central(c,rays,h):
    eye = torch.eye(len(c),dtype=c.dtype)
    return torch.stack([(loss(c+h*d,rays,'A')-loss(c-h*d,rays,'A'))/(2*h) for d in eye])


def accuracy(c,rays):
    ref = central(c,rays,1e-5)
    half = central(c,rays,5e-6)
    rows = {}
    for key in METHODS:
        x = c.detach().requires_grad_()
        v = loss(x,rays,key)
        g, = torch.autograd.grad(v,x)
        rows[key] = dict(loss=v.item(), gradient=g.tolist(), relative_l2=relative(g,half),
                         max_abs=float((g-half).abs().max()))
    a = torch.tensor(rows['A']['gradient'],dtype=c.dtype)
    for row in rows.values():
        row['vs_A'] = relative(torch.tensor(row['gradient'],dtype=c.dtype),a)
    h,_ = intersect(c,rays,False)
    f,n = surface(c,h)
    return dict(fd=ref.tolist(), half=half.tolist(), fd_relative=relative(ref,half),
                residual_mm=float(f.abs().max()),min_slope=float(dot(n,rays[1]).min()),methods=rows)


def saved(c,rays,key):
    live = WeakValueDictionary()
    def pack(t):
        v = t.detach()
        live[id(v)] = v
        return v
    with torch.autograd.graph.saved_tensors_hooks(pack,lambda t:t):
        v = loss(c,rays,key)
        stores = [s.untyped_storage() for s in live.values()]
        size = sum({s.data_ptr():s.nbytes() for s in stores}.values())
        torch.autograd.grad(v,c)
    return size


def bench(n):
    rays = launch(n)
    c = initial().requires_grad_()
    rows = {k:dict(saved_bytes=saved(c,rays,k),times=[]) for k in METHODS}
    keys = list(METHODS)
    for i in range(16):
        for k in keys:
            t0 = perf_counter()
            v = loss(c,rays,k)
            t1 = perf_counter()
            torch.autograd.grad(v,c)
            t2 = perf_counter()
            if i>=4:
                rows[k]['times'].append([(t1-t0)*1000,(t2-t1)*1000,(t2-t0)*1000])
        keys = keys[1:]+keys[:1]
    for k,row in rows.items():
        row['median_ms'] = list(map(median,zip(*row['times'])))
        print(n,k,row['median_ms'],row['saved_bytes'],flush=True)
    return rows


def optimize(rays,key):
    c = initial().requires_grad_()
    opt = torch.optim.LBFGS([c],max_iter=30,line_search_fn='strong_wolfe')
    history = []
    def closure():
        opt.zero_grad()
        v = loss(c,rays,key)
        v.backward()
        history.append(v.item())
        return v
    t0 = perf_counter()
    opt.step(closure)
    ms = (perf_counter()-t0)*1000
    with torch.no_grad():
        return dict(ms=ms,history=history,iterations=opt.state[c]['n_iter'],params=c.tolist(),
                    rms_um=1000*math.sqrt(loss(c,rays,key)),
                    check_um=1000*math.sqrt(loss(c,launch(48,.031),key)))


def run():
    torch.set_num_threads(1)
    rays = launch(16)
    c = initial()
    data = dict(torch=str(torch.__version__),threads=1,terms=TERMS,initial=c.tolist(),
                initial_um=1000*math.sqrt(loss(c,rays,'A')),before=accuracy(c,rays),
                bench={n:bench(n) for n in (16,64)},optimization={k:[] for k in METHODS})
    keys = list(METHODS)
    for i in range(5):
        for k in keys:
            row = optimize(rays,k)
            if i:
                data['optimization'][k].append(row)
        keys = keys[1:]+keys[:1]
    final = torch.tensor(data['optimization']['B'][0]['params'],dtype=c.dtype)
    data['after_B'] = accuracy(final,rays)
    for k,rows in data['optimization'].items():
        print(k,median(r['ms'] for r in rows),rows[0]['rms_um'],rows[0]['check_um'],len(rows[0]['history']))
    return data


if __name__ == '__main__':
    Path(__file__).with_name('mirror_results.json').write_text(
        json.dumps(run(),indent=2,allow_nan=False),encoding='utf8')
