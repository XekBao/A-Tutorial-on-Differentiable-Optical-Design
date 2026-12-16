"""Experiment 19. Disk-only least squares for radial aspheres (CPU FP64)."""
import json
import torch
from fit_surface import ROOT, DT, reference, analytic, basis, evaluate, normal, validation

ORDERS = (4,6,8,10,12,16,20,30,40,50,60,80,100)
SIZES = (16,32,64,128,256)
AMPS = (1,10,100,1000)


def profiles(v):
    """Unit edge sag and d(sag)/dv where v=(radius/10 mm)^2."""
    total = deriv = 0.
    power = v
    for p in range(2,51):
        d = p*power
        power = power*v
        total = total+power
        deriv = deriv+d
        if 2*p in ORDERS:
            yield 2*p,'single',power,d
            yield 2*p,'mixed',total/(p-1),deriv/(p-1)


def solve_disk(b,mask,rhs,prior):
    """Solve masked tensor-product normal equations for many right sides.
    Group unknowns by x. Only three off-diagonal block bands overlap.
    """
    m = b.shape[1]
    i,j = torch.triu_indices(m,m)
    i,j = i[j-i<=3],j[j-i<=3]
    pairs = b[:,i]*b[:,j]
    gram = pairs.T@mask@pairs
    blocks = {}
    for t,(a,c) in enumerate(zip(i.tolist(),j.tolist())):
        block = b.new_zeros(m,m)
        block[i,j] = block[j,i] = gram[t]
        blocks[a,c] = block
    diag = torch.stack([blocks[a,a].diagonal() for a in range(m)])
    # Remove unsupported columns, including vanishing slivers at the rim.
    keep = diag > diag.max()*1e-14
    # A zero height outside the sampled support creates artificial rim steps.
    # Fix only the discarded columns to an edge extension of the target.
    fixed = prior*(~keep)[:,:,None]
    for (a,c),block in blocks.items():
        rhs[a] -= block@fixed[c]
        if a!=c:
            rhs[c] -= block.T@fixed[a]
    scale = torch.where(keep,diag.rsqrt(),0.)
    for (a,c),block in blocks.items():
        block *= scale[a,:,None]*scale[c,None,:]
        if a==c:
            block.diagonal()[~keep[a]] = 1.
    y = rhs*scale[:,:,None]
    for a in range(m):
        end = min(a+4,m)
        L = torch.linalg.cholesky(blocks[a,a])
        blocks[a,a] = L
        y[a] = torch.linalg.solve_triangular(L,y[a],upper=False)
        for c in range(a+1,end):
            U = torch.linalg.solve_triangular(L,blocks[a,c],upper=False)
            blocks[a,c] = U
            y[c] -= U.T@y[a]
        for c in range(a+1,end):
            for e in range(c,end):
                blocks[c,e] -= blocks[a,c].T@blocks[a,e]
    for a in reversed(range(m)):
        for c in range(a+1,min(a+4,m)):
            y[a] -= blocks[a,c]@y[c]
        y[a] = torch.linalg.solve_triangular(blocks[a,a].T,y[a],upper=True)
    return fixed+y*scale[:,:,None],int(keep.sum())


def tables(k,n,base,zero=False):
    # Even in both axes. Fold the negative half into positive control indices.
    x = (torch.arange(n,dtype=DT)+.5)*(10/n)
    full = basis(x,k)
    b = full[:,k//2:]+full[:,:k//2].flip(1)
    v = (x[:,None]**2+x[None,:]**2)/100
    mask = (v<=1).double()
    v = v*mask
    c,K = base[:2]
    z = 100*c*v/(1+(1-(1+K)*100*c*c*v).sqrt())
    rhs = [b.T@z@b]
    for _,_,h,_ in profiles(v):
        rhs.append(b.T@h@b)
    gx = (torch.arange(k//2,dtype=DT)+.5)*21/(k-3)
    gv = ((gx[:,None]**2+gx[None,:]**2)/100).clamp_max(1.)
    prior = [100*c*gv/(1+(1-(1+K)*100*c*c*gv).sqrt())]
    prior.extend(h for _,_,h,_ in profiles(gv))
    fixed = torch.stack(prior,-1)
    co,num = solve_disk(b,mask,torch.stack(rhs,-1),torch.zeros_like(fixed) if zero else fixed)
    half = torch.cat([co.flip(0),co],0)
    return torch.cat([half.flip(1),half],1).permute(2,0,1).contiguous(),num


def detector(p,z,s):
    # Axial parallel rays, air into n=1.5. Unit normal points toward +z.
    n = normal(s)
    tangent = (s.new_tensor([0.,0.,1.])-n*n[:,2:])/1.5
    out = tangent+n*(1-tangent.square().sum(1,True)).sqrt()
    return p+(30-z[:,None])*out[:,:2]/out[:,2:]


def stats(p,truth,fit,nd):
    z,s = truth
    h,g = fit
    dz = (h-z)*1e6
    angle = 2*torch.asin((normal(s)-normal(g)).norm(dim=1)/2)*1e6
    shift = (detector(p,z,s)-detector(p,h,g)).norm(dim=1)*1000
    def rms(a):
        return float(a[:nd].square().mean().sqrt())
    return dict(rms_nm=rms(dz),pv_nm=float(dz.max()-dz.min()),
                max_nm=float(dz.abs().max()),rim_nm=float(dz[nd:].abs().max()),
                slope_max=float((s-g).norm(dim=1).max()),
                angle_max_urad=float(angle.max()),angle_rms_urad=rms(angle),
                hit_rms_um=rms(shift),hit_max_um=float(shift.max()))


def sweep(k,n,base,nd,nr,zero=False):
    co,num = tables(k,n,base,zero)
    p = torch.cat([validation(nd),validation(nr,True)])
    z,s = analytic(base,p)
    h,g = evaluate((co[0],None),p)
    rows = []
    for table,(order,family,u,d) in zip(co[1:],profiles(p.square().sum(1)/100),strict=True):
        a,b = evaluate((table,None),p)
        for amp in AMPS:
            w = amp/1000
            truth = z+w*u,s+(2*w/100)*d[:,None]*p
            for mode,(bz,bs) in [('direct',(h,g)),('hybrid',(z,s))]:
                metrics = stats(p,truth,(bz+w*a,bs+w*b),nd)
                rows.append(dict(k=k,order=order,family=family,amp_um=amp,mode=mode,**metrics))
    print(k,n,num,len(rows),flush=True)
    return rows


@torch.no_grad()
def run(zero=False):
    torch.set_num_threads(4)
    base = reference('asphere').clone()
    base[2:] = 0
    data = dict(torch=str(torch.__version__),base=base.tolist(),disk=65536,rim=4096,
                samples_per_half=512,check_samples_per_half=1024,
                check_disk=131072,check_rim=8192,rows=[],check=[])
    for k in SIZES:
        data['rows'].extend(sweep(k,512,base,65536,4096,zero))
    for k in (64,256):
        data['check'].extend(sweep(k,1024,base,131072,8192,zero))
    path = ROOT/('order_zero_results.json' if zero else 'order_results.json')
    path.write_text(json.dumps(data,allow_nan=False),encoding='utf8')


if __name__=='__main__':
    run()
