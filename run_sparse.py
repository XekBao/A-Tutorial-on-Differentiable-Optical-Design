"""Experiment 17. Uniform and fitted nonuniform grids, clustered and random edits."""
import json
from pathlib import Path
from time import perf_counter
import torch
from sparse_trace import SparseTrace, masks
from run_adaptive import Check, GridTrace, select, heights
from run_kernel import Replay, COLUMNS, summarize, error, identity
from run_gpu_trace import memory

K = 512
COUNTS = (64,256,1024,4096,16384,65536,262144,6*K*K)


def ordering(k,kind):
    if kind=='random':
        return torch.randperm(6*k*k,generator=torch.Generator().manual_seed(1701))
    # Interleave the same off-axis neighborhood across all six surfaces.
    x = torch.arange(k)
    radius = (x[:,None]-3*k//8)**2+(x[None,:]-k//4)**2
    order = radius.flatten().argsort(stable=True)
    return (order[:,None]+torch.arange(6)*k*k).flatten()


def reference(m,controls,meta,strength):
    m.set_knots(K,strength)
    c = controls.detach().requires_grad_()
    xy = m.all_splines(c)
    g, = torch.autograd.grad(m.loss(xy),c)
    with torch.no_grad():
        op = GridTrace(m,K,meta)
        _,path = op.evaluate(op.prepare(c),True)
        ids = []
        for face in range(6):
            ij = torch.searchsorted(m.knots[face],path[face,:,:2].contiguous(),right=True)-4
            ids.append((face*(K-3)+ij[:,0])*(K-3)+ij[:,1])
    return xy.detach(),g.flatten(),torch.cat(ids)


@torch.no_grad()
def directional(op,x,g):
    v = g/g.norm()
    def loss(t):
        return op.loss(op.detector(x+t*v))
    def diff(h):
        return (loss(h)-loss(-h))/(2*h)
    a,b = diff(1e-6),diff(5e-7)
    return float(((4*b-a)/3-g.norm()).abs()/g.norm())


def bench(m,controls,meta,ref,ids,methods='ABCD'):
    xy,g,cells = ref
    x = controls.flatten()[ids]
    expected = g[ids]
    active = masks(K,ids)[1].flatten()
    row = dict(count=len(ids),cells=int(active.sum()),hit_fraction=float(active[cells].double().mean()),
               norm=expected.norm().item(),nonzero=int(torch.count_nonzero(expected)),runs={})
    if row['norm']==0:
        raise ValueError('No active gradients')
    perturb = x+1e-7*torch.sin(ids.double()+.3)
    graphs,ops = {},{}
    for label in methods:
        torch.cuda.synchronize()
        start = perf_counter()
        op = ops[label] = SparseTrace(m,controls,ids,label,meta)
        torch.cuda.synchronize()
        setup = (perf_counter()-start)*1000
        peak = memory(op,x.clone().requires_grad_(),identity)
        graph = graphs[label] = Replay(op,x,identity)
        delta = float((graph.xy-xy).norm(dim=-1).max())
        err = error(graph.grad,expected)
        if not (err<1e-7 and delta<1e-9):
            raise ValueError((label,delta,err))
        row['runs'][label] = dict(max_mm=delta,relative=err,setup_ms=setup,
              max_abs=(graph.grad-expected).abs().max().item(),memory=peak,
              persistent=op.resident()+x.numel()*8)
    row['fd'] = directional(ops['A'],x,expected)
    if not row['fd']<1e-5:
        raise ValueError(('FD',row['fd']))
    if 'F' in methods:
        row['direct_fd'] = directional(ops['F'],x,expected)
        if not row['direct_fd']<1e-5:
            raise ValueError(('Direct FD',row['direct_fd']))
    samples = {label:[] for label in graphs}
    keys = list(graphs)
    warmup = len(methods)
    for i in range(warmup+max(20,4*warmup)):
        for key in keys:
            replay = graphs[key]
            replay.input.detach().copy_(perturb if i%2 else x)
            times = replay.time()
            if i>=warmup:
                samples[key].append(times)
        keys = keys[1:]+keys[:1]
    for key,graph in graphs.items():
        stats = row['runs'][key]
        stats.update(summarize(samples[key]))
        stats.update(edit_relative=error(graph.grad,graphs['A'].grad),
                     edit_mm=(graph.xy-graphs['A'].xy).norm(dim=-1).max().item())
        if not (stats['edit_relative']<1e-7 and stats['edit_mm']<1e-9):
            raise ValueError('Edit mismatch')
    return row


def suite(m,controls,meta,strength,methods='ABCD'):
    ref = reference(m,controls,meta,strength)
    data = dict(rays=m.rays[0].numel()//3,rms_um=float(m.loss(ref[0]).sqrt()*1000),cases={})
    for kind in ('cluster','random'):
        order = ordering(K,kind)
        data['cases'][kind] = []
        for count in COUNTS:
            if count==6*K*K and kind=='random':
                continue
            ids = order[:count].sort().values.cuda()
            row = bench(m,controls,meta,ref,ids,methods)
            data['cases'][kind].append(row)
            print(data['rays'],kind,count,round(row['hit_fraction'],4),
                  [round(v['median_ms'][3],3) for v in row['runs'].values()],flush=True)
    return data


def run(methods='ABCD',filename='sparse_results.json'):
    torch.set_num_threads(1)
    f = torch.stack(Check('asphere','cpu').faces)
    info,p,meta,u,r = select(f,K)
    z = heights(f,r)
    result = dict(device=torch.cuda.get_device_name(),torch=str(torch.__version__),
                  columns=COLUMNS,strength=info['strength'],size=K,grids={})
    for name,proj,knots,strength in [('uniform',u,None,[0.]*6),('adaptive',p,meta,info['strength'])]:
        controls = (proj@z@proj.transpose(-1,-2)).contiguous().cuda()
        rows = result['grids'][name] = []
        for factor in (1,4):
            rows.append(suite(Check('asphere',factor=factor),controls,knots,strength,methods))
            Path(__file__).with_name(filename).write_text(
                json.dumps(result,allow_nan=False),encoding='utf8')


if __name__=='__main__':
    run()
