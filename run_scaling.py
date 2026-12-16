"""Single-threaded timings. Run from this directory with Python 3.12."""
from pathlib import Path
import json
from statistics import median
from time import perf_counter

import torch
from scaling import CASES, METHODS, Mirror

ROOT = Path(__file__).resolve().parent
H = 1e-6


def trial(m,k):
    t0 = perf_counter()
    v,g = m.compute(m.zero,k,H)
    elapsed = 1000*(perf_counter()-t0)
    return elapsed,v,g


def benchmark(key):
    m = Mirror(key)
    rows = {k:dict(times_ms=[]) for k in METHODS}
    for _ in range(3):
        for k in METHODS[2:]:
            trial(m,k)
        m.trace(m.zero)
    # Warm the scalar finite-difference loop without sweeping the full parameter set.
    tiny = Mirror('xy2')
    for k in METHODS[:2]:
        trial(tiny,k)
    for i in range(15):
        order = METHODS[i%5:]+METHODS[:i%5]
        for k in order:
            if k in METHODS[:2] and i not in (0,7,14):
                continue
            ms,v,g = trial(m,k)
            rows[k]['times_ms'].append(ms)
            rows[k].update(value=v.item(),gradient=g.tolist())
    for row in rows.values():
        row['ms'] = median(row['times_ms'])
    print(key,[round(row['ms'],3) for row in rows.values()],flush=True)
    return dict(size=m.size,methods=rows)


def run():
    torch.set_num_threads(1)
    data = dict(torch=str(torch.__version__),threads=1,rays=1024,h=H,cases={})
    for key in CASES:
        data['cases'][key] = benchmark(key)
        (ROOT/'scaling_timings.json').write_text(json.dumps(data,allow_nan=False),encoding='utf8')


if __name__=='__main__':
    run()
