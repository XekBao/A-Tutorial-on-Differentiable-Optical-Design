"""Experiment 07: one off-axis mirror, five ways to differentiate a scalar loss."""
import math
import torch
from mirror import DT, dot, reflect, TERMS

CASES = ('xy2','xy4','xy6','xy10','bs8','bs16','bs32','bs64')
METHODS = ('forward','central','unrolled','implicit','adjoint')


def bundle(count=1024, phase=.013):
    i = torch.arange(count,dtype=DT)
    a = i*(math.pi*(3-math.sqrt(5)))+phase
    r = 10*((i+.5)/count).sqrt()
    d = i.new_tensor([2.,1.,10.])/math.sqrt(105)
    p = torch.stack((r*a.cos()-8,r*a.sin()-4,0*i),1)
    return p,d.expand_as(p)


def cubic(x,scale,second):
    u = (x+10.5)*scale
    j = u.floor().long()
    t = u-j
    s = 1-t
    b = torch.stack((s**3,4-6*t*t+3*t**3,4-6*s*s+3*s**3,t**3),1)/6
    db = torch.stack((-s*s,3*t*t-4*t,4*s-3*s*s,t*t),1)*(scale/2)
    ddb = torch.stack((s,3*t-2,3*s-2,t),1)*scale**2 if second else None
    return j,b,db,ddb


def monomials(x,k,second):
    a = [torch.ones_like(x), x/10]
    for _ in range(2,k+1):
        a.append(a[-1]*a[1])
    zero = torch.zeros_like(x)
    da = [zero]+[a[i-1]*(i/10) for i in range(1,k+1)]
    dda = torch.stack([zero]+[da[i-1]*(i/10) for i in range(1,k+1)],1) if second else None
    return torch.stack(a,1),torch.stack(da,1),dda


class Mirror:
    def __init__(self,case,count=1024,phase=.013):
        self.case = case
        self.p,self.d = bundle(count,phase)
        self.spline = case.startswith('bs')
        self.k = k = int(case[2:])
        self.size = k*k if self.spline else (k+1)*(k+2)//2
        self.zero = torch.zeros(self.size,dtype=DT)
        if self.spline:
            self.scale = (k-3)/21
            r = torch.arange(4)
            self.offset = r[:,None]*k+r
        else:
            self.ix,self.iy = torch.tensor(TERMS[:self.size]).T

    def eval_surface(self,c,h,second=False):
        x,y,z = h.unbind(1)
        if self.spline:
            i,a,da,dda = cubic(x,self.scale,second)
            j,b,db,ddb = cubic(y,self.scale,second)
            if not ((i>=0)&(j>=0)&(i<self.k-3)&(j<self.k-3)).all():
                raise ValueError("Outside spline domain")
            idx = (i*self.k+j)[:,None,None]+self.offset
            table = c[idx]
        else:
            a,da,dda = monomials(x,self.k,second)
            b,db,ddb = monomials(y,self.k,second)
            idx = None
            table = c.new_zeros(self.k+1,self.k+1).index_put((self.ix,self.iy),c)
        def left(v):
            return torch.bmm(v[:,None,:],table).squeeze(1) if self.spline else v@table
        ab,ax = left(a),left(da)
        base = 40+.0012*x-.0009*y-.0046*x*x+.00015*x*y-.0054*y*y
        f = z-base-(ab*b).sum(1)
        fx = -.0012+.0092*x-.00015*y-(ax*b).sum(1)
        fy = .0009-.00015*x+.0108*y-(ab*db).sum(1)
        raw = torch.stack((fx,fy,torch.ones_like(z)),1)
        if not second:
            return f,raw
        xx = .0092-(left(dda)*b).sum(1)
        xy = -.00015-(ax*db).sum(1)
        yy = .0108-(ab*ddb).sum(1)
        return f,raw,(xx,xy,yy),(idx,a,b,da,db)

    def trace(self,c,implicit=False,second=False):
        p,d = self.p,self.d
        with torch.set_grad_enabled(torch.is_grad_enabled() and not implicit):
            t = (40-p[:,2:])/d[:,2:]
            for _ in range(4):
                f,n = self.eval_surface(c,p+t*d)
                t = t-f[:,None]/dot(n,d)
        if implicit and torch.is_grad_enabled():
            f,n = self.eval_surface(c,p+t*d)
            t = t-(f-f.detach())[:,None]/dot(n,d).detach()
        h = p+t*d
        f,raw,*extras = self.eval_surface(c,h,second)
        n = torch.nn.functional.normalize(raw,dim=1)
        o = reflect(d,n,False)
        if not ((f.abs()<1e-11)&(t[:,0]>0)&(dot(raw,d)[:,0]>.5)&(o[:,2]<0)&(h[:,2]>-10)).all():
            raise ValueError("Unusable path")
        length = (-10-h[:,2:])/o[:,2:]
        e = h[:,:2]+length*o[:,:2]-h.new_tensor([10.,5.])
        value = (e*e).sum(1).mean()
        if second:
            return value,(h,raw,n,o,length,e,*extras)
        return value

    @torch.no_grad()
    def adjoint(self,c):
        value,(_,raw,n,o,length,e,(xx,xy,yy),(idx,a,b,da,db)) = self.trace(c,second=True)
        d = self.d
        # Projection to the detector, reflection, then normalization.
        w = 2*e/len(e)
        gh = torch.cat((w,-dot(w,o[:,:2])/o[:,2:]),1)
        go = length*gh
        gn = -2*(dot(go,n)*d+dot(d,n)*go)
        gr = (gn-n*dot(n,gn))/raw.norm(dim=1,keepdim=True)
        gx,gy = gr[:,0],gr[:,1]
        # Hessian of F accounts for normal change as the hit moves.
        gt = dot(gh,d)[:,0]+(xx*gx+xy*gy)*d[:,0]+(xy*gx+yy*gy)*d[:,1]
        weight = gt/dot(raw,d)[:,0]
        left = weight[:,None]*a-gx[:,None]*da
        right = gy[:,None]*a
        if self.spline:
            local = left[:,:,None]*b[:,None,:]-right[:,:,None]*db[:,None,:]
            grad = torch.zeros_like(c).scatter_add_(0,idx.flatten(),local.flatten())
        else:
            grad = (left.T@b-right.T@db)[self.ix,self.iy]
        return value,grad

    @torch.no_grad()
    def finite(self,c,central,h,limit=None):
        v = self.trace(c)
        g = torch.empty_like(c)
        work = c.clone()
        # A bounded prefix is used only to measure the serial loop's live storage.
        for i in range(len(c) if limit is None else min(limit,len(c))):
            work[i] = c[i]+h
            plus = self.trace(work)
            if central:
                work[i] = c[i]-h
                g[i] = (plus-self.trace(work))/(2*h)
            else:
                g[i] = (plus-v)/h
            work[i] = c[i]
        return v,g

    def compute(self,c,method,h=1e-6):
        if method in ('forward','central'):
            return self.finite(c,method=='central',h)
        if method=='adjoint':
            return self.adjoint(c)
        if method not in ('unrolled','implicit'):
            raise ValueError(method)
        x = c.detach().requires_grad_()
        v = self.trace(x,implicit=method=='implicit')
        return v.detach(),torch.autograd.grad(v,x)[0]
