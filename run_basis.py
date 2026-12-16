"""Experiment 14. Same six fitted surfaces, two ray counts, four evaluators."""
import json
from pathlib import Path
from statistics import median
import torch
import triplet
from gpu_trace import DeviceSystem
from variable_fit import Builder
from basis_trace import BasisTrace
from run_kernel import Replay, error, event, COLUMNS, summarize, identity


class Reference(DeviceSystem):
    """PyTorch baseline using a 22 mm domain and all six spline tables."""
    def residual_at(self,c,h,spline,check):
        scaled = torch.cat((h[...,:2]*(10.5/11),h[...,2:]),-1)
        f,n = super().residual_at(c,scaled,True,check)
        return f,torch.cat((n[...,:2]*(10.5/11),n[...,2:]),-1)

    def all_splines(self,c):
        p,d = self.rays
        for j in range(6):
            h,n = self.hit(c[j],p,d,True,True)
            a = self.indices_ratio[j]*(d-n*triplet.dot(n,d))
            d = a+n*(1-triplet.dot(a,a)).sqrt()
            if j:
                d = torch.nn.functional.normalize(d,dim=-1)
            p = h-self.shifts[j]
        return p[...,:2]-p[...,2:]*d[...,:2]/d[...,2:]


@torch.no_grad()
def finite(k,f,b):
    # B forward, raw physical coordinates. Curvature steps use inverse mm.
    steps = f.new_tensor([1e-7,1e-5,1e-6,1e-6,1e-6,1e-6]).expand_as(f)
    def sample(v):
        return k.loss(k.detector(k.prepare(b.build(v,'D'))))
    def diff(h):
        values = []
        for i in range(f.numel()):
            delta = torch.zeros_like(f)
            delta.view(-1)[i] = h.flatten()[i]
            values.append((sample(f+delta)-sample(f-delta))/(2*h.flatten()[i]))
        return torch.stack(values).reshape_as(f)
    g1,g2 = diff(steps),diff(steps/2)
    return (4*g2-g1)/3


def prep_time(k,c):
    times = []
    a,b = event(),event()
    for j in range(30):
        a.record()
        for _ in range(20):
            k.prepare(c)
        b.record()
        b.synchronize()
        if j>=5:
            times.append(a.elapsed_time(b)/20)
    return times


def bench(m,b,profile=False):
    f = torch.stack(m.faces)
    c = b.build(f,'D')
    models = {v:BasisTrace(m,v,b.size) for v in 'ABCD'}
    direct = c.clone().requires_grad_()
    xy = m.all_splines(direct)
    ref, = torch.autograd.grad(m.loss(xy),direct)
    xy = xy.detach()
    physical = f.clone().requires_grad_()
    native, = torch.autograd.grad(b.build(physical,'D'),physical,ref)
    fd = finite(models['B'],f,b)
    out = dict(rays=models['A'].count,params=f.tolist(),fd=fd.tolist(),
               reference=native.tolist(),rms_um=float(m.loss(xy).sqrt()*1000),
               prepare_ms=prep_time(models['D'],c),modes={})
    if profile:
        from kernel_trace import MultiLens
        from run_gpu_trace import memory
        exact = MultiLens(m,6).detector(physical)
        analytic, = torch.autograd.grad(m.loss(exact),physical)
        delta = (xy-exact.detach()).norm(dim=-1)
        out.update(size=b.size,samples=b.samples,analytic=analytic.tolist(),
                   condition=float(torch.linalg.cond(b.B.cpu())),
                   analytic_rms_um=float(m.loss(exact.detach()).sqrt()*1000),
                   max_spot_um=float(delta.max()*1000),rms_spot_um=float(delta.square().mean().sqrt()*1000),
                   controls_bytes=c.numel()*8,patch_bytes=6*(b.size-3)**2*16*8,
                   fit_cache_bytes=sum(t.numel()*t.element_size()
                                       for t in vars(b).values() if isinstance(t,torch.Tensor)))
    for mode in ('controls','physical'):
        graphs = {}
        rows = out['modes'][mode] = {}
        for v,k in models.items():
            project = k.prepare if mode=='controls' else lambda x,k=k:k.prepare(b.build(x,'D'))
            x = c if mode=='controls' else f
            reference = ref if mode=='controls' else native
            if profile:
                torch.cuda.synchronize()
                before = torch.cuda.memory_allocated()
            graph = graphs[v] = Replay(k,x,project)
            if profile:
                graph_bytes = torch.cuda.memory_allocated()-before
            g = graph.grad
            delta = (graph.xy-xy).norm(dim=-1)
            row = dict(max_mm=delta.max().item(),rms_mm=delta.square().mean().sqrt().item(),
                       grad_relative=error(g,reference),grad_abs=(g-reference).abs().max().item())
            if profile:
                row.update(memory=memory(k,x.detach().requires_grad_(),project),graph_bytes=graph_bytes)
                if mode=='physical':
                    row.update(analytic_relative=error(g,analytic),
                               analytic_columns=[error(g[:,j],analytic[:,j]) for j in range(6)])
            if mode=='physical':
                row.update(fd_relative=error(g,fd),gradient=g.tolist(),
                           fd_by_column=[error(g[:,j],fd[:,j]) for j in range(6)])
                if not row['fd_relative']<1e-6:
                    raise ValueError(row)
            if not (row['max_mm']<1e-9 and row['grad_relative']<1e-7):
                raise ValueError(row)
            rows[v] = row
        if mode=='controls':
            # For D only, also measure the trace after table generation.
            # Its training columns here differentiate wrt A, not the controls.
            graphs['cached'] = Replay(models['D'],models['D'].prepare(c),identity)
            rows['cached'] = {}
        keys = list(graphs)
        samples = {v:[] for v in keys}
        for i in range(35):
            for v in keys:
                times = graphs[v].time()
                if i>=5:
                    samples[v].append(times)
            keys = keys[1:]+keys[:1]
        for v,r in rows.items():
            r.update(summarize(samples[v]))
            print(out['rays'],mode,v,[round(t,5) for t in r['median_ms'][:4]],
                  r.get('grad_relative'),r.get('fd_relative'),flush=True)
        del graphs,graph,g
    return out


if __name__=='__main__':
    torch.set_num_threads(1)
    builder = Builder('cuda')
    result = dict(device=torch.cuda.get_device_name(),torch=str(torch.__version__),columns=COLUMNS,
                  cases=[bench(Reference('asphere',factor=i),builder) for i in (1,4)])
    Path(__file__).with_name('basis_results.json').write_text(json.dumps(result,allow_nan=False),encoding='utf8')
