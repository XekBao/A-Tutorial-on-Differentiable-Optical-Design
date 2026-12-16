"""Combine timings, complex-step checks, live storage estimates and optimization runs."""
import json
import weakref
import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

from scaling import CASES, METHODS, Mirror
from scaling_reference import oracle
from run_scaling import ROOT, H
from optimize_scaling import optimize


class Live(TorchDispatchMode):
    """Logical peak storage of tensors observed at PyTorch operator boundaries."""
    def __init__(self):
        super().__init__()
        self.stores = weakref.WeakValueDictionary()
        self.peak = 0

    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        kwargs = kwargs or {}
        result = func(*args,**kwargs)
        for x in tree_leaves((args,kwargs,result)):
            if isinstance(x,torch.Tensor):
                s = x.untyped_storage()
                self.stores[s.data_ptr()] = s
        self.peak = max(self.peak,sum(s.nbytes() for s in self.stores.values()))
        return result


def peak(m,k):
    with Live() as counter:
        if k in METHODS[:2]:
            m.finite(m.zero,k=='central',H,limit=3)
        else:
            m.compute(m.zero,k)
    return counter.peak


def summarize():
    torch.set_num_threads(1)
    data = json.loads((ROOT/'scaling_timings.json').read_text())
    opt = json.loads((ROOT/'scaling_optim.json').read_text())
    for key in CASES:
        case = data['cases'][key]
        v,g,active = oracle(key)
        m = Mirror(key)
        case.update(active=active,reference=g.tolist(),value=v)
        print(key,active)
        for k in METHODS:
            r = case['methods'][k]
            diff = g-r['gradient']
            assert abs(r['value']-v)<1e-12
            r.update(relative=float(np.linalg.norm(diff)/np.linalg.norm(g)),
                     max_abs=float(np.max(np.abs(diff))),peak_bytes=peak(m,k),optimization=opt[key][k])
            o = r['optimization']
            print(k,round(r['ms'],3),'%.3g'%r['relative'],round(r['peak_bytes']/1e6,3),
                  round(o['ms'],2),len(o['history']),round(o['train_um'],3),round(o['check_um'],3))
    # Hold out a denser bundle to isolate the effect of the training sample size.
    check = Mirror('bs64',32768,.11)
    data['density'] = {}
    for count in (1024,4096,8192):
        m = Mirror('bs64',count)
        row = optimize(m,'adjoint',40)
        early = optimize(m,'adjoint',2)
        row['step2_train_um'] = early['train_um']
        row['step2_dense_um'] = float(check.trace(m.zero.new_tensor(early['params'])).sqrt()*1000)
        params = m.zero.new_tensor(row['params'])
        row['dense_um'] = float(check.trace(params).sqrt()*1000)
        row['initial_active'] = oracle('bs64',count)[2]
        print(count,row['initial_active'],len(row['history']),row['train_um'],row['dense_um'])
        data['density'][count] = row
    (ROOT/'scaling_results.json').write_text(json.dumps(data,allow_nan=False),encoding='utf8')


if __name__=='__main__':
    summarize()
