"""Experiment 12. All builders take the same physical prescription rows."""
import torch
from fit_surface import basis, grid


class Builder:
    def __init__(self,device,size=64,samples=None):
        self.size = size
        self.samples = max(512,2*size) if samples is None else samples
        if self.samples<2*size:
            raise ValueError('Use at least two samples per control in this benchmark')
        x = grid(self.samples)
        self.B = basis(x,size).to(device)
        x = x*(11/10.5)  # cover sixth-surface Newton probes
        self.r = (x[:,None]**2+x[None,:]**2).to(device)
        self.P = self.solve()
        self.powers = torch.stack([(self.r/100)**i for i in range(2,6)])
        self.high = self.project(self.powers,self.P).flatten(1)

    def solve(self):
        q,r = torch.linalg.qr(self.B,mode='reduced')
        return torch.linalg.solve_triangular(r,q.T,upper=True)

    @staticmethod
    def project(z,p):
        return p@z@p.T

    def conic(self,f):
        c,k = f[:,:2].T[:,:,None,None]
        s = (1-(1+k)*c.square()*self.r).sqrt()
        return c*self.r/(1+s),s

    @torch.no_grad()
    def refresh(self,f):
        z,s = self.conic(f)
        dc = self.r/(s*(1+s))
        dk = .5*f[:,0,None,None]*z.square()/s
        self.anchor = f.detach().clone()
        self.local = self.project(torch.stack((z,dc,dk)),self.P)

    def build(self,f,mode):
        if mode=='A':
            return f
        if mode in ('B','C'):
            p = self.solve() if mode=='B' else self.P
            high = (f[:,2:]@self.powers.flatten(1)).view(-1,self.samples,self.samples)
            return self.project(self.conic(f)[0]+high,p)
        if mode=='D':
            out = self.project(self.conic(f)[0],self.P)
        elif mode=='E':
            delta = (f-self.anchor).T[:,:,None,None]
            z,dc,dk = self.local
            out = z+dc*delta[0]+dk*delta[1]
        else:
            raise ValueError(mode)
        return out+(f[:,2:]@self.high).view(-1,self.size,self.size)


class Variables:
    def __init__(self,faces,n):
        if n not in (1,6,18,36):
            raise ValueError(n)
        self.base = torch.stack(faces[:max(n//6,1)])
        self.n = n
        self.scale = self.base.new_tensor([.0015,.75,.04,.02,.01,.005])

    def rows(self,x):
        # x is dimensionless. Keep unselected physical coefficients identical.
        if self.n==1:
            return torch.cat((self.base[:,:1]+x*self.scale[0],self.base[:,1:]),1)
        return self.base+x.view(-1,6)*self.scale
