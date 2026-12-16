"""Experiment 11. Eager and graph replay timings for both FP64 implementations."""
from time import perf_counter
import json
import torch
from gpu_trace import DeviceSystem, DeviceProjection
from kernel_trace import KernelSystem
from run_gpu_trace import COLUMNS, ROOT, trial, forward, inference, memory, summarize, identity


def event():
    return torch.cuda.Event(enable_timing=True,external=True)


def error(g,ref):
    return float((g-ref).norm()/ref.norm())


class Replay:
    """External event records are nodes inside the graph, including the F/B boundary."""
    def __init__(self,m,x,project):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            # Avoid reusing a leaf whose accumulator was created on the default stream.
            self.input = x = x.detach().clone().requires_grad_()
            for _ in range(4):
                inference(m,x,project)
                torch.autograd.grad(forward(m,x,project),x)
        stream.synchronize()
        self.pure,self.train = torch.cuda.CUDAGraph(),torch.cuda.CUDAGraph()
        a,b,c,d,e = self.events = [event() for _ in range(5)]
        with torch.cuda.graph(self.pure,stream=stream):
            a.record()
            self.xy = inference(m,x,project)
            b.record()
        with torch.cuda.graph(self.train,stream=stream):
            c.record()
            self.loss = forward(m,x,project)
            d.record()
            self.grad, = torch.autograd.grad(self.loss,x)
            e.record()
        self.pure.replay()
        self.train.replay()
        torch.cuda.synchronize()

    def time(self):
        a,b,c,d,e = self.events
        torch.cuda.synchronize()
        t0 = perf_counter()
        self.pure.replay()
        torch.cuda.synchronize()
        t1 = perf_counter()
        self.train.replay()
        torch.cuda.synchronize()
        t2 = perf_counter()
        times = [a.elapsed_time(b),c.elapsed_time(d),d.elapsed_time(e),c.elapsed_time(e),
                 (t1-t0)*1000,(t2-t1)*1000]
        if min(times)<=0:
            raise RuntimeError('Missing graph timing event')
        return times


def check(ref,grad,xy,g):
    delta = (xy-ref).norm(dim=-1)
    row = dict(max_mm=float(delta.max()),rms_mm=float(delta.square().mean().sqrt()),
               grad_relative=error(g,grad),grad_max_abs=float((g-grad).abs().max()))
    if not (row['max_mm']<1e-9 and row['grad_relative']<1e-7):
        raise ValueError(row)
    return row


@torch.no_grad()
def fd(model,x,project,g):
    h = 1e-7 if model.lens and x.ndim==1 else 1e-6
    direction = g/g.norm()
    def sample(step):
        return forward(model,x+step*direction,project)
    approx = [(sample(s)-sample(-s))/(2*s) for s in (h,h/2)]
    errors = [float((v-g.norm()).abs()/g.norm()) for v in approx]
    if not max(errors)<1e-5:
        raise ValueError(errors)
    return dict(h=h,relative=errors)


def case(m,kernel,x,project):
    ref = m.detector(project(x),check=True)
    grad, = torch.autograd.grad(m.loss(ref),x)
    ref = ref.detach()
    data = dict(params=x.numel(),grad_norm=float(grad.norm()),rms_um=1000*m.loss(ref).sqrt().item(),
                methods={})
    if x.ndim==1:
        data['torch_grad'] = grad.tolist()
    models = {'torch':m,'kernel':kernel}
    graphs = {}
    for tag,model in models.items():
        xy = model.detector(project(x))
        g, = torch.autograd.grad(model.loss(xy),x)
        torch.testing.assert_close(inference(model,x,project),xy.detach(),atol=1e-10,rtol=0)
        row = check(ref,grad,xy.detach(),g)
        row.update(fd=fd(model,x,project,g),memory=memory(model,x,project))
        if tag=='kernel' and x.ndim==1:
            data['kernel_grad'] = g.tolist()
        data['methods'][tag] = row
        graph = graphs[tag+'_graph'] = Replay(model,x,project)
        data['methods'][tag+'_graph'] = check(ref,grad,graph.xy,graph.grad)
    events = [event() for _ in range(5)]
    rows = data['methods']
    samples = {key:[] for key in rows}
    keys = list(rows)
    for i in range(28):
        for key in keys:
            if key in graphs:
                times = graphs[key].time()
            else:
                times = trial(models[key],x,project,events)
            if i>=4:
                samples[key].append(times)
        keys = keys[1:]+keys[:1]
    for key,row in rows.items():
        row.update(summarize(samples[key]))
        if key in graphs:
            replay = graphs[key]
            row['grad_relative_last'] = error(replay.grad,grad)
            torch.testing.assert_close(replay.grad,grad,rtol=1e-7,atol=1e-10)
    return data


def run():
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for Experiment 11')
    torch.set_num_threads(1)
    dev = torch.cuda.current_device()
    data = dict(device=torch.cuda.get_device_name(dev),cuda=torch.version.cuda,
                capability=torch.cuda.get_device_capability(dev),torch=str(torch.__version__),
                dtype='float64',columns=COLUMNS,cases={})
    for factor in (1,4):
        for name in ('asphere','mirror','initial'):
            m = DeviceSystem(name,'cuda',factor)
            kernel = KernelSystem(m)
            project = DeviceProjection(64,m.lens,'cuda')
            x = m.c.clone().requires_grad_()
            configs = dict(native=(x,identity),direct64=(project(m.c).requires_grad_(),identity),
                           project64=(x,project))
            suite = data['cases'][f'{name}_{factor}'] = dict(rays=kernel.count,params=x.tolist(),runs={})
            for mode,args in configs.items():
                row = suite['runs'][mode] = case(m,kernel,*args)
                print(name,factor,mode,[(k,round(v['median_ms'][3],4)) for k,v in row['methods'].items()],
                      flush=True)
    return data


if __name__=='__main__':
    (ROOT/'kernel_results.json').write_text(json.dumps(run(),indent=2,allow_nan=False),encoding='utf8')
