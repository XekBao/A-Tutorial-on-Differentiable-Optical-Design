"""Experiment 16. Fit a symmetric nonuniform cubic knot vector per face."""
import torch
import triplet
from torch.autograd.function import once_differentiable
from kernel_trace import KernelSystem


class Axis:
    def __init__(self,k,strength):
        if not 8<=k<=512 or not 0<=strength<=.34:
            raise ValueError('Grid or knot strength outside lookup limits')
        n = k-3
        w = torch.linspace(-1,1,n+1,dtype=torch.float64)
        e = self.edges = 11*w*(1+strength*(1-w*w))
        h = self.width = e.diff()
        knots = torch.cat((e[0]-h[0]*w.new_tensor([3,2,1]),e,
                           e[-1]+h[-1]*w.new_tensor([1,2,3])))
        # Each column is one local polynomial in ascending powers of t.
        j = torch.arange(n)+3
        poly = {0:w.new_tensor([1.,0,0,0]).expand(n,4)}
        for degree in range(1,4):
            out = {}
            for offset in range(-degree,1):
                i = j+offset
                val = w.new_zeros(n,4)
                for side in (0,1):
                    if offset+side not in poly:
                        continue
                    den = knots[i+side+degree]-knots[i+side]
                    sign = 1-2*side
                    a = sign*(e[:-1]-knots[i+side*(degree+1)])/den
                    b = sign*h/den
                    q = poly[offset+side]
                    val += a[:,None]*q
                    val[:,1:] += b[:,None]*q[:,:3]
                out[offset] = val
            poly = out
        self.M = torch.stack(list(poly.values()),2)
        bins = e[0]+torch.arange(4*n,dtype=e.dtype)*(22/(4*n))
        index = torch.searchsorted(e,bins-1e-11,right=True).sub(1).clamp(0,n-1)
        self.meta = torch.cat((index.double(),torch.cat((e[:-1,None],1/h[:,None],
                                                        self.M.flatten(1)),1).flatten()))

    def weights(self,x):
        i = torch.searchsorted(self.edges,x.contiguous(),right=True).sub(1).clamp(0,len(self.width)-1)
        t = (x-self.edges[i])/self.width[i]
        v = torch.stack((torch.ones_like(t),t,t*t,t**3),1)
        d = torch.stack((torch.zeros_like(t),torch.ones_like(t),2*t,3*t*t),1)
        m = self.M[i]
        return (i[:,None]+torch.arange(4),torch.einsum('ni,nij->nj',v,m),
                torch.einsum('ni,nij->nj',d,m)/self.width[i,None])

    def projection(self,samples):
        x = 22*((torch.arange(samples,dtype=torch.float64)+.5)/samples-.5)
        i,w,_ = self.weights(x)
        b = x.new_zeros(samples,len(self.width)+3).scatter_(1,i,w)
        q,r = torch.linalg.qr(b,mode='reduced')
        return torch.linalg.solve_triangular(r,q.T,upper=True),x

    def scores(self,table,xy,truth):
        i,a,da = self.weights(xy[:,0])
        j,b,db = self.weights(xy[:,1])
        patch = table[:,i[:,:,None],j[:,None,:]]
        def dot(u,v):
            return (patch*u[None,:,:,None]*v[None,:,None,:]).sum((2,3))
        err = torch.stack((dot(da,b),dot(a,db)),2)-truth
        return err.square().sum(2).mean(1).sqrt()


def heights(f,r):
    c,k,a,b,d,e = f.T[:,:,None,None]
    u = r/100
    return c*r/(1+(1-(1+k)*c.square()*r).sqrt())+u**2*(a+u*(b+u*(d+u*e)))


def select(f,k):
    f = f.detach().cpu()
    idx = torch.arange(8192,dtype=f.dtype)+.5
    phi = idx*2.399963229728653
    xy = 10.5*(idx/8192).sqrt()[:,None]*torch.stack((phi.cos(),phi.sin()),1)
    r = xy.square().sum(1)
    truth = torch.stack([xy*triplet.sag(r,v)[1][:,None] for v in f])
    candidates = (0.,.06,.12,.18,.24,.30,.34)
    samples = max(512,4*k)
    scores,metadata,ps = [],[],[]
    for strength in candidates:
        axis = Axis(k,strength)
        p,x = axis.projection(samples)
        if not ps:
            r2 = x[:,None].square()+x[None,:].square()
            z = heights(f,r2)
        scores.append(axis.scores(p@z@p.T,xy,truth))
        metadata.append(axis.meta)
        ps.append(p)
    errors = torch.stack(scores)
    choice = errors.argmin(0)
    info = dict(candidates=candidates,samples=samples,scores=errors.tolist(),
                strength=[candidates[i] for i in choice])
    return info,torch.stack(ps)[choice],torch.stack(metadata)[choice],ps[0],r2


def region(k,face,row,col,side):
    """IDs of all cells touching a known square edit, clipped to the aperture grid."""
    if not (0<=face<6 and side>0 and 0<=row<=k-side and 0<=col<=k-side):
        raise ValueError('Invalid control rectangle')
    n = k-3
    def axis(i):
        return torch.arange(max(0,i-3),min(n,i+side),dtype=torch.int32)
    return ((face*n+axis(row)[:,None])*n+axis(col)[None,:]).flatten()


class Refresh(torch.autograd.Function):
    @staticmethod
    def forward(ctx,c,m):
        ctx.m = m
        n = m.size-3
        table = m.cache
        if table is None:
            table = c.new_empty(6,n,n,4,4)
        else:
            torch.autograd.graph.increment_version(table)
        m.module.launch('f_refresh',6*n*n if m.ids is None else len(m.ids),c,table,m.cfg,m.ids)
        return table.detach()

    @staticmethod
    @once_differentiable
    def backward(ctx,grad):
        m = ctx.m
        g = grad.new_zeros(6,m.size,m.size)
        m.module.launch('b_refresh',6*(m.size-3)**2,grad.contiguous(),g,m.cfg)
        return g,None


class GridTrace(KernelSystem):
    """Serial fixed-region replay. Reinitialize the cache if any other control changes."""
    def __init__(self,m,k,meta=None,*,direct=False):
        if not m.lens:
            raise ValueError('Six surfaces required')
        self.direct = direct
        basis = ('C' if direct else 'D') if meta is None else ('nonuniform_direct' if direct else 'nonuniform')
        super().__init__(m,basis=basis,grid_size=k)
        self.size = k
        self.cfg = torch.cat((self.cfg,self.cfg.new_tensor([6])))
        if meta is not None:
            if meta.shape!=(6,22*(k-3)):
                raise ValueError('Expected six knot tables')
            self.cfg = torch.cat((self.cfg,meta.flatten().to(self.cfg)))
        self.ids = self.cache = None

    def tag(self,c):
        return 'multi_bs'

    def shapes(self):
        if self.direct:
            return ((6,self.size,self.size),)
        n = self.size-3
        return ((6,n,n,4,4),)

    @torch.no_grad()
    def initialize(self,c,face,row,col,side):
        if self.direct:
            raise ValueError('Direct evaluation does not use a patch cache')
        self.ids = self.cache = None
        self.cache = self.prepare(c)
        self.ids = region(self.size,face,row,col,side).to(c.device)

    def prepare(self,c):
        if (c.shape!=(6,self.size,self.size) or c.device!=self.p.device or c.dtype!=torch.float64
                or torch.cuda.current_device()!=c.device.index):
            raise ValueError('Expected six CUDA control tables')
        return c.contiguous() if self.direct else Refresh.apply(c.contiguous(),self)
