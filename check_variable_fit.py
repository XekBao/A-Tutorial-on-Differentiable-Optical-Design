"""Experiment 12 controls. Keep all six surfaces live and resample final designs."""
import json
import statistics
from pathlib import Path
import torch
from gpu_trace import DeviceSystem
from kernel_trace import MultiLens
from run_variable_fit import Case, Builder, MODES


class Masked:
    def __init__(self,faces,n):
        self.base = torch.stack(faces)
        self.scale = self.base.new_tensor([.0015,.75,.04,.02,.01,.005])
        self.index = torch.arange(n,device=self.base.device)

    def rows(self,x):
        step = x.new_zeros(36).index_copy(0,self.index,x)
        return self.base+step.view(6,6)*self.scale


def run(source):
    torch.set_num_threads(1)
    m = DeviceSystem('asphere')
    dense = DeviceSystem('asphere',factor=4)
    k = MultiLens(dense,6)
    b = Builder('cuda')
    base = torch.stack(m.faces)
    assert base.tolist()==source['base']
    def rms(f):
        return float(k.loss(k.detector(f)).sqrt()*1000)
    out = dict(dense_rays=k.count,start_um=rms(base),cases={})
    for n,data in source['cases'].items():
        case = Case(m,b,int(n))
        case.v = Masked(m.faces,int(n))
        case.k = MultiLens(m,6)
        rows = {}
        for mode,row in data.items():
            final = base.new_tensor(row['history'][-1][5:])
            rows[mode] = dict(dense_um=rms(case.v.rows(final)),fixed_wall_ms=[])
            case.run(mode,steps=5)
        for i in range(5):
            for mode in MODES[i:]+MODES[:i]:
                ms,_,_ = case.run(mode)
                rows[mode]['fixed_wall_ms'].append(ms)
        for row in rows.values():
            row['median'] = statistics.median(row['fixed_wall_ms'])
        out['cases'][n] = rows
        print(n,[round(r['median'],2) for r in rows.values()],flush=True)
    return out


if __name__=='__main__':
    root = Path(__file__).parent
    source = json.loads((root/'variable_fit_results.json').read_text())
    (root/'variable_control_results.json').write_text(json.dumps(run(source),allow_nan=False))
