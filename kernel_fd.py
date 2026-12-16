"""Full coordinate checks outside benchmark timing, original ray counts only."""
import json
import torch
from gpu_trace import DeviceSystem, DeviceProjection
from kernel_trace import KernelSystem
from run_kernel import ROOT, identity, error, forward, Replay


@torch.no_grad()
def coordinates(model,x,project,h):
    v = x.detach().clone()
    g = torch.empty_like(x)
    for j in range(x.numel()):
        a = v.view(-1)[j]
        b = x.view(-1)[j]
        a.copy_(b+h)
        plus = forward(model,v,project)
        a.copy_(b-h)
        minus = forward(model,v,project)
        g.view(-1)[j] = (plus-minus)/(2*h)
        a.copy_(b)
    return g


def run():
    torch.set_num_threads(1)
    data = {}
    for name in ('asphere','mirror','initial'):
        m = DeviceSystem(name)
        k = KernelSystem(m)
        project = DeviceProjection(64,m.lens,'cuda')
        c = m.c.clone().requires_grad_()
        data[name] = {}
        for mode,x,p in [('native',c,identity),('project64',c,project),
                         ('direct64',project(m.c).requires_grad_(),identity)]:
            h = 1e-7 if m.lens and x.ndim==1 else 1e-6
            gradients = {}
            for label,system in [('torch',m),('kernel',k)]:
                gradients[label] = torch.autograd.grad(forward(system,x,p),x)[0]
                replay = Replay(system,x,p)
                gradients[label+'_graph'] = replay.grad.clone()
            g1 = coordinates(k,x,p,h)
            g2 = coordinates(k,x,p,h/2)
            ref = (4*g2-g1)/3
            errors = {key:error(g,ref) for key,g in gradients.items()}
            data[name][mode] = dict(step=h,step_difference=error(g1,g2),
                                    relative=errors,fd=g1.tolist(),half=g2.tolist())
            print(name,mode,error(g1,g2),errors,flush=True)
            if not max(errors.values()) < 1e-5:
                raise ValueError('Coordinate check failed')
    return data


if __name__=='__main__':
    (ROOT/'kernel_fd_results.json').write_text(json.dumps(run(),allow_nan=False),encoding='utf8')
