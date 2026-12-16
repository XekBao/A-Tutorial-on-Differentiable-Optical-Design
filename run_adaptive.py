"""Experiment 16. Knot selection is frozen before differentiation and timing."""
import json
from pathlib import Path
from time import perf_counter
import torch
from adaptive import Axis, GridTrace, heights, select
from basis_trace import BasisTrace
from kernel_trace import MultiLens
from run_basis import Reference
from run_gpu_trace import memory
from run_kernel import Replay, COLUMNS, error, summarize


def weights(x,knots):
    # Direct nonuniform Cox-de Boor evaluation; independent of the CUDA lookup and M.
    j = torch.searchsorted(knots,x.contiguous(),right=True)-1
    w = torch.ones_like(x[:,None])
    for p in (1,2,3):
        indices = j[:,None]+torch.arange(1-p,1,device=x.device)
        den = knots[indices+p]-knots[indices]
        if p==3:
            q = 3*w/den
            dw = torch.nn.functional.pad(q,(1,0))-torch.nn.functional.pad(q,(0,1))
        a = (x[:,None]-knots[indices])/den
        w = torch.nn.functional.pad(a*w,(1,0))+torch.nn.functional.pad((1-a)*w,(0,1))
    return j[:,None]-3+torch.arange(4,device=x.device),w,dw


class Check(Reference):
    def set_knots(self,k,values):
        self.knots = []
        for strength in values:
            e = Axis(k,strength).edges
            g = e.new_tensor([1,2,3])
            self.knots.append(torch.cat((e[0]-g.flip(0)*(e[1]-e[0]),e,
                                         e[-1]+g*(e[-1]-e[-2]))).to(self.c))

    def all_splines(self,c):
        self.face = -1
        return super().all_splines(c)

    def hit(self,*args):
        self.face += 1
        return super().hit(*args)

    def residual_at(self,c,h,spline,check):
        uv = h[...,:2].reshape(-1,2)
        if check and not (uv.abs()<11).all():
            raise ValueError('Outside grid')
        i,a,da = weights(uv[:,0],self.knots[self.face])
        j,b,db = weights(uv[:,1],self.knots[self.face])
        patch = c[i[:,:,None],j[:,None,:]]
        def dot(left,right):
            return ((left[:, :,None]*patch).sum(1)*right).sum(1)
        z = dot(a,b).view_as(h[...,2:])
        n = torch.stack((-dot(da,b),-dot(a,db),torch.ones_like(a[:,0])),1)
        return h[...,2:]-z,n.view_as(h)


def edit(c,sign):
    k = c.shape[1]
    lo = k//2-4
    out = c.clone()
    bump = torch.arange(1,9,device=c.device,dtype=c.dtype).mul(torch.pi/9).sin()
    out[0,lo:lo+8,lo:lo+8] += sign*1e-5*torch.outer(bump,bump)
    return out


def case(m,k,info,p,meta,uniform,r2):
    f = torch.stack(m.faces).requires_grad_()
    exact = MultiLens(m,6).detector(f)
    analytic, = torch.autograd.grad(m.loss(exact),f)
    data = dict(size=k,rays=exact.numel()//2,analytic=analytic.tolist(),
                analytic_um=float(m.loss(exact.detach()).sqrt()*1000),grids={},runs={})
    inputs,graphs = {},{}
    r2 = r2.to(f)
    for name,proj,metadata in [('U',uniform,None),('N',p,meta)]:
        proj = proj.to(f)
        def fit(v):
            return proj@heights(v,r2)@proj.transpose(-1,-2)
        c = fit(f)
        m.set_knots(k,[0.]*6 if name=='U' else info['strength'])
        ref = m.all_splines(c)
        grad, = torch.autograd.grad(m.loss(ref),c)
        g, = torch.autograd.grad(c,f,grad,retain_graph=True)
        diff = (ref.detach()-exact.detach()).norm(dim=-1)*1000
        record = data['grids'][name] = dict(max_um=diff.max().item(),rms_um=diff.square().mean().sqrt().item(),
                 relative=error(g,analytic),columns=[error(g[:,i],analytic[:,i]) for i in range(6)],
                 physical=g.tolist(),controls=c.numel()*8,meta=metadata.numel()*8 if metadata is not None else 0)
        base = c.detach()
        changed = edit(base,1).requires_grad_()
        other = m.all_splines(changed)
        other_g, = torch.autograd.grad(m.loss(other),changed)
        inputs[name] = [base,changed.detach()]
        for label in (['C','full','local'] if name=='U' else ['full','local']):
            op = BasisTrace(m,'C',k) if label=='C' else GridTrace(m,k,metadata)
            cache = 0
            if label=='local':
                op.initialize(base,0,k//2-4,k//2-4,8)
                cache = op.cache.numel()*8+op.ids.numel()*4
            key = name+label
            graph = graphs[key] = Replay(op,base,op.prepare)
            err = error(graph.grad,grad)
            gp, = torch.autograd.grad(c,f,graph.grad,retain_graph=True)
            row = data['runs'][key] = dict(ctrl_relative=err,phys_relative=error(gp,g),
                    max_mm=float((graph.xy-ref.detach()).norm(dim=-1).max()),cache=cache,
                    memory=memory(op,base.clone().requires_grad_(),op.prepare))
            graph.input.detach().copy_(changed.detach())
            graph.time()
            row.update(edit_relative=error(graph.grad,other_g),
                       edit_mm=float((graph.xy-other.detach()).norm(dim=-1).max()))
            if not (max(err,row['edit_relative'],row['phys_relative'])<1e-7 and
                    max(row['max_mm'],row['edit_mm'])<1e-9):
                raise ValueError((key,row))
            if label=='full':
                full = op
        # Finite differences of all 36 physical parameters on the smaller beam.
        if data['rays']==20736:
            with torch.no_grad():
                def loss(v):
                    return m.loss(full.detector(full.prepare(fit(v))))
                def central(h):
                    values = []
                    for i in range(36):
                        delta = torch.zeros_like(f)
                        step = h[i%6]
                        delta.flatten()[i] = step
                        values.append((loss(f+delta)-loss(f-delta))/(2*step))
                    return torch.stack(values).view_as(f)
                h = f.new_tensor([1e-7,1e-5,1e-6,1e-6,1e-6,1e-6])
                fd = (4*central(h/2)-central(h))/3
                record.update(fd=fd.tolist(),fd_relative=error(g,fd))
                if not record['fd_relative']<1e-6:
                    raise ValueError(record['fd_relative'])
    samples = {key:[] for key in graphs}
    keys = list(graphs)
    for i in range(35):
        for key in keys:
            graph = graphs[key]
            graph.input.detach().copy_(inputs[key[0]][i%2])
            row = graph.time()
            if i>=5:
                samples[key].append(row)
        keys = keys[1:]+keys[:1]
    for key,row in data['runs'].items():
        row.update(summarize(samples[key]))
        print(k,data['rays'],key,[round(t,4) for t in row['median_ms'][:4]],flush=True)
    return data


if __name__=='__main__':
    torch.set_num_threads(1)
    m = Check('asphere')
    result = dict(device=torch.cuda.get_device_name(),torch=str(torch.__version__),
                  columns=COLUMNS,params=torch.stack(m.faces).tolist(),selection={},cases=[])
    for k in (16,32,64,128,256,512):
        start = perf_counter()
        info,*tables = select(torch.stack(m.faces).cpu(),k)
        info['cpu_ms'] = 1000*(perf_counter()-start)
        result['selection'][k] = info
        for factor in (1,4):
            entry = case(Check('asphere',factor=factor),k,info,*tables)
            result['cases'].append(entry)
            Path(__file__).with_name('adaptive_results.json').write_text(
                json.dumps(result,allow_nan=False),encoding='utf8')
