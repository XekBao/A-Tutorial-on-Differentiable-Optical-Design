"""Time to a common training target. Use fresh gradients for every step."""
from time import perf_counter
import json
import math

import torch
from run_scaling import H, ROOT
from scaling import CASES, METHODS, Mirror


def optimize(m,k,max_steps=12):
    c = m.zero.clone()
    history = []
    start = perf_counter()
    for _ in range(max_steps):
        v,g = m.compute(c,k,H)
        a = .1
        for _ in range(20):
            trial = c-a*g/g.norm()
            w = m.trace(trial)
            if w < v:
                break
            a *= .5
        else:
            raise RuntimeError("No descent")
        c = trial
        history.append([v.item(),a,w.item()])
        if w <= .4**2:
            break
    ms = (perf_counter()-start)*1000
    check = Mirror(m.case,8192,.04).trace(c)
    return dict(ms=ms,history=history,params=c.tolist(),train_um=1000*math.sqrt(w),
                check_um=1000*math.sqrt(check),met=bool(w<=.4**2))


if __name__ == '__main__':
    torch.set_num_threads(1)
    results = {}
    for k in METHODS:
        optimize(Mirror('xy2'),k)
    for key in CASES:
        m = Mirror(key)
        results[key] = {}
        for k in METHODS:
            row = results[key][k] = optimize(m,k)
            print(key,k,round(row['ms'],2),len(row['history']),round(row['train_um'],3),round(row['check_um'],3),flush=True)
        (ROOT/'scaling_optim.json').write_text(json.dumps(results,allow_nan=False),encoding='utf8')
