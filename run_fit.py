"""Rebuild the B-spline fidelity benchmark without modifying snapshots."""
import json
import torch
from fit_surface import ROOT, reference, analytic, fit, evaluate, detector, normal, validation


def metrics(delta):
    v = delta.flatten().abs()
    return dict(rms=float(v.square().mean().sqrt()),max=float(v.max()),pv=float(delta.max()-delta.min()))


def compare(model,p,truth):
    z,s = evaluate(model,p)
    n,m = normal(s),normal(truth[1])
    # Difference of unit vectors retains precision for tiny rotations.
    angle = 2*torch.asin((n-m).norm(dim=-1)/2)
    return dict(height_nm=metrics((z-truth[0])*1e6),normal_urad=metrics(angle*1e6))


@torch.no_grad()
def run():
    torch.set_num_threads(1)
    disk,rim = validation(),validation(4096,True)
    data = dict(torch=str(torch.__version__),disk=len(disk),rim=len(rim),cases={})
    for name in ('asphere','mirror','initial'):
        c = reference(name)
        truth,edge = analytic(c,disk),analytic(c,rim)
        xy = detector(c)
        result = data['cases'][name] = dict(params=c.tolist(),rays=xy.numel()//2,rows=[])
        for k in (4,8,16,32,64,128):
            for n,hybrid in [(512,False),(512,True)]+([(1024,False)] if k in (32,128) else []):
                model = fit(c,k,n,hybrid)
                row = compare(model,disk,truth)
                row.update(k=k,n=n,hybrid=hybrid,rim=compare(model,rim,edge),
                           detector_um=metrics((detector(c,model)-xy).norm(dim=-1)*1000))
                result['rows'].append(row)
                print(name,k,n,hybrid,*['%.5g'%v for v in (
                    row['height_nm']['rms'],row['height_nm']['max'],row['normal_urad']['rms'],
                    row['normal_urad']['max'],row['rim']['height_nm']['max'],
                    row['detector_um']['rms'],row['detector_um']['max'])],flush=True)
    return data


if __name__ == '__main__':
    (ROOT/'fit_results.json').write_text(json.dumps(run(),indent=2,allow_nan=False),encoding='utf8')
