"""Experiment 09, CPU float64. Times and optical checks are independent."""
from statistics import median, quantiles
from time import perf_counter
import json
from weakref import WeakValueDictionary
import torch
from fit_surface import ROOT, validation, analytic, detector, fit
from run_fit import compare, metrics
from trace_compare import Projection, System


def trial(sys,x,project):
    start = perf_counter()
    with torch.no_grad():
        out = sys.detector(project(x))
    t1 = perf_counter()
    del out
    v = sys.loss(sys.detector(project(x)))
    t2 = perf_counter()
    torch.autograd.grad(v,x)
    end = perf_counter()
    return [1000*t for t in (t1-start,t2-t1,end-t2,end-t1)]


def saved(sys,x,project):
    live = WeakValueDictionary()
    def pack(t):
        v = t.detach()
        live[id(v)] = v
        return v
    with torch.autograd.graph.saved_tensors_hooks(pack,lambda t:t):
        loss = sys.loss(sys.detector(project(x)))
        blobs = [v.untyped_storage() for v in live.values()]
        size = sum({b.data_ptr():b.nbytes() for b in blobs}.values())
        torch.autograd.grad(loss,x)
    return size


def check(sys,x,project):
    loss = sys.loss(sys.detector(project(x)))
    g, = torch.autograd.grad(loss,x)
    direction = g/g.norm()
    with torch.no_grad():
        def sample(step):
            return sys.loss(sys.detector(project(x+step*direction)))
        h = 1e-7 if sys.lens and x.ndim==1 else 1e-6
        diff = [(sample(t)-sample(-t))/(2*t) for t in (h,h/2)]
        errors = [float((d-g.norm()).abs()/g.norm()) for d in diff]
        if max(errors)>1e-4:
            raise ValueError(('Derivative check failed',errors))
    return g,dict(variables=x.numel(),rms_um=1000*loss.sqrt().item(),
                  fd_step=h,fd_relative=errors,grad_norm=g.norm().item(),
                  saved_bytes=saved(sys,x,project),times_ms=[])


def identity(x):
    return x


def benchmark(name):
    sys = System(name)
    x = sys.c.clone().requires_grad_()
    ref = sys.detector(sys.c)
    torch.testing.assert_close(ref,detector(sys.c),atol=1e-10,rtol=0)
    p = validation()
    truth = analytic(sys.c,p)
    methods = {'native':(x,identity)}
    accuracy = {}
    for k in (32,64,128):
        start = perf_counter()
        project = Projection(k,sys.lens)
        table = project(sys.c)
        setup_ms = (perf_counter()-start)*1000
        torch.testing.assert_close(table,fit(sys.c,k)[0],atol=1e-10,rtol=0)
        xy = sys.detector(table)
        row = compare((table,None),p,truth)
        row.update(detector_um=metrics((xy-ref).norm(dim=-1)*1000),setup_ms=setup_ms)
        row['rms_pass'] = (row['height_nm']['rms']<.1 and row['normal_urad']['rms']<1
                           and row['detector_um']['rms']<.1)
        row['strict_pass'] = row['rms_pass'] and row['detector_um']['max']<.1
        if not row['rms_pass'] or (k>=64 and not row['strict_pass']):
            raise ValueError('Optical tolerance missed')
        accuracy[k] = row
        methods[f'direct{k}'] = (table.clone().requires_grad_(),identity)
        methods[f'project{k}'] = (x,project)
    rows = {}
    for key,(arg,fn) in methods.items():
        g,row = check(sys,arg,fn)
        if key=='native':
            native = g
        if arg is x:
            row.update(gradient=g.tolist(),relative_l2=float((g-native).norm()/native.norm()),
                       cosine=float((g@native)/(g.norm()*native.norm())))
        rows[key] = row
    keys = list(methods)
    for i in range(17):
        for key in keys:
            times = trial(sys,*methods[key])
            if i>=3:
                rows[key]['times_ms'].append(times)
        keys = keys[1:]+keys[:1]
    for key,row in rows.items():
        row['median_ms'] = list(map(median,zip(*row['times_ms'])))
        row['quartiles_ms'] = [quantiles(col,n=4) for col in zip(*row['times_ms'])]
        print(name,key,*[round(t,3) for t in row['median_ms']],round(row['saved_bytes']/1e6,2),
              row.get('relative_l2'),max(row['fd_relative']),flush=True)
    return dict(rays=ref.numel()//2,params=sys.c.tolist(),accuracy=accuracy,methods=rows)


def run():
    torch.set_num_threads(1)
    return dict(torch=str(torch.__version__),threads=1,
                columns=['no_grad','forward_with_loss','backward','train_total'],
                cases={k:benchmark(k) for k in ('asphere','mirror','initial')})


if __name__ == '__main__':
    (ROOT/'trace_compare_results.json').write_text(json.dumps(run(),indent=2,allow_nan=False),
                                                  encoding='utf8')
