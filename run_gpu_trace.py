"""Experiment 10: eager CUDA and optional CUDA Graph replay, always float64."""
import json
from statistics import median, quantiles
from time import perf_counter
import torch
from fit_surface import ROOT, validation, analytic
from trace_compare import Projection, System
from run_trace_compare import identity, trial as cpu_trial
from run_fit import compare, metrics
from gpu_trace import DeviceProjection, DeviceSystem

COLUMNS = ['no_grad','forward_loss','backward','total','wall_no_grad','wall_total']


def validate(m,name,methods,factor):
    ref = m.detector(m.c,check=True)
    cpu = System(name)
    result = {}
    for key,(x,project) in methods.items():
        table = project(x)
        xy = m.detector(table,check=True)
        loss = m.loss(xy)
        g, = torch.autograd.grad(loss,x)
        delta = (xy.detach()-ref).norm(dim=-1)*1000
        if key=='native':
            native = g
        row = dict(variables=x.numel(),rms_um=1000*loss.sqrt().item(),grad_norm=g.norm().item(),
                   detector_um=metrics(delta))
        if x.ndim==1:
            row.update(gradient=g.tolist(),relative_l2=float((g-native).norm()/native.norm()))
        if factor==1:
            source = cpu.c.clone().requires_grad_()
            if key!='native':
                ctrl = Projection(len(table),m.lens)(source)
                if key.startswith('direct'):
                    source = ctrl.detach().requires_grad_()
                    ctrl = source
                torch.testing.assert_close(table.detach().cpu(),ctrl.detach(),rtol=0,atol=1e-10)
            else:
                ctrl = source
            expected = cpu.detector(ctrl)
            expected_g, = torch.autograd.grad(cpu.loss(expected),source)
            row['cpu_max_mm'] = float((xy.detach().cpu()-expected.detach()).abs().max())
            row['cpu_grad_relative'] = float((g.cpu()-expected_g).norm()/expected_g.norm())
            if not (row['cpu_max_mm']<1e-9 and row['cpu_grad_relative']<1e-7):
                raise ValueError(('CPU mismatch',name,key,row['cpu_max_mm'],row['cpu_grad_relative']))
            if key.startswith('direct'):
                points = validation()
                row.update(compare((table.detach().cpu(),None),points,analytic(cpu.c,points)))
                if not (row['height_nm']['rms']<.1 and row['normal_urad']['rms']<1):
                    raise ValueError('Surface tolerance missed')
        if not (row['detector_um']['rms']<.1 and (key.endswith('32') or row['detector_um']['max']<.1)):
            raise ValueError(('Image tolerance missed',name,key,row['detector_um']))
        result[key] = row
    return result


def inference(m,x,project):
    with torch.no_grad():
        return m.detector(project(x))


def forward(m,x,project):
    return m.loss(m.detector(project(x)))


def memory(m,x,project):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    y = inference(m,x,project)
    pure = torch.cuda.max_memory_allocated()-base
    del y
    torch.cuda.reset_peak_memory_stats()
    loss = forward(m,x,project)
    saved = torch.cuda.memory_allocated()-base
    g, = torch.autograd.grad(loss,x)
    torch.cuda.synchronize()
    return dict(inference_peak=pure,live_before_backward=saved,
                training_peak=torch.cuda.max_memory_allocated()-base)


def trial(m,x,project,events):
    a,b,c,d,e = events
    torch.cuda.synchronize()
    t0 = perf_counter()
    a.record()
    y = inference(m,x,project)
    b.record()
    b.synchronize()
    t1 = perf_counter()
    del y
    t2 = perf_counter()
    c.record()
    loss = forward(m,x,project)
    d.record()
    g, = torch.autograd.grad(loss,x)
    e.record()
    e.synchronize()
    t3 = perf_counter()
    return [a.elapsed_time(b),c.elapsed_time(d),d.elapsed_time(e),c.elapsed_time(e),
            (t1-t0)*1000,(t3-t2)*1000]


def summarize(times):
    return dict(times_ms=times,median_ms=list(map(median,zip(*times))),
                quartiles_ms=[quantiles(col,n=4) for col in zip(*times)])


def cpu_baseline(name):
    """Same precomputed data and fixed iterations; comparison to synchronized wall time."""
    m = DeviceSystem(name,'cpu')
    x = m.c.clone().requires_grad_()
    project = DeviceProjection(64,m.lens,'cpu')
    methods = {'native':(x,identity),'direct64':(project(m.c).requires_grad_(),identity),
               'project64':(x,project)}
    times = {k:[] for k in methods}
    keys = list(methods)
    for i in range(12):
        for key in keys:
            t = cpu_trial(m,*methods[key])
            if i>=3:
                times[key].append(t)
        keys = keys[1:]+keys[:1]
    return {key:summarize(values) for key,values in times.items()}


def graph_benchmark(m,x,project):
    # Separate fixed-shape graphs for inference and full training. Never time capture.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(4):
            inference(m,x,project)
            torch.autograd.grad(forward(m,x,project),x)
    stream.synchronize()
    pure,train = torch.cuda.CUDAGraph(),torch.cuda.CUDAGraph()
    with torch.cuda.graph(pure,stream=stream):
        xy = inference(m,x,project)
    with torch.cuda.graph(train,stream=stream):
        v = forward(m,x,project)
        grad, = torch.autograd.grad(v,x)
    pure.replay()
    train.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(xy,inference(m,x,project),atol=1e-10,rtol=1e-10)
    torch.testing.assert_close(grad,torch.autograd.grad(forward(m,x,project),x)[0],atol=1e-10,rtol=1e-8)
    times = []
    a,b,c = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    for i in range(24):
        a.record()
        pure.replay()
        b.record()
        train.replay()
        c.record()
        c.synchronize()
        if i>=4:
            times.append([a.elapsed_time(b),b.elapsed_time(c)])
    return summarize(times)


def benchmark(name,factor,graphs=True):
    m = DeviceSystem(name,'cuda',factor)
    x = m.c.clone().requires_grad_()
    methods = {'native':(x,identity)}
    for k in ((32,64,128) if factor==1 else (64,)):
        project = DeviceProjection(k,m.lens,'cuda')
        methods[f'direct{k}'] = (project(m.c).requires_grad_(),identity)
        methods[f'project{k}'] = (x,project)
    rows = validate(m,name,methods,factor)
    events = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
    keys = list(methods)
    samples = {k:[] for k in keys}
    rounds = 3*len(keys) if factor==1 else 6*len(keys)
    for i in range(rounds+5):
        for k in keys:
            times = trial(m,*methods[k],events)
            if i>=5:
                samples[k].append(times)
        keys = keys[1:]+keys[:1]
    for key,args in methods.items():
        row = rows[key]
        row.update(summarize(samples[key]),memory=memory(m,*args))
        if graphs and (key=='native' or key.endswith('64')):
            row['graph'] = graph_benchmark(m,*args)
        print(name,factor,key,[round(t,4) for t in row['median_ms']],
              row.get('graph',{}).get('median_ms'),flush=True)
    return dict(rays=m.rays[0].numel()//3,params=m.c.tolist(),methods=rows)


def run(graphs=True):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA-enabled PyTorch and an NVIDIA GPU are required")
    torch.set_num_threads(1)
    gpu = torch.cuda.get_device_properties(0)
    data = dict(torch=str(torch.__version__),cuda=torch.version.cuda,device=gpu.name,
                capability=torch.cuda.get_device_capability(),total_bytes=gpu.total_memory,
                dtype='float64',columns=COLUMNS,graph_columns=['no_grad','total'],cases={})
    for factor in (1,4):
        for name in ('asphere','mirror','initial'):
            data['cases'][f'{name}_{factor}'] = benchmark(name,factor,graphs)
    data['cpu_columns'] = COLUMNS[:4]
    data['cpu'] = {name:cpu_baseline(name) for name in ('asphere','mirror','initial')}
    return data


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--no-graphs',action='store_true')
    args = parser.parse_args()
    (ROOT/'gpu_trace_results.json').write_text(json.dumps(run(not args.no_graphs),indent=2,
                                                        allow_nan=False),encoding='utf8')
