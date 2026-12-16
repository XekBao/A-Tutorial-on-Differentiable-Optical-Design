"""Chapter 18. One actual launch ray, one fitted asphere, one local hit."""
import torch
from fit_surface import axis


def patch(c,xy):
    # Map the 22 mm domain of Experiment 12 to the original 21 mm basis.
    u = xy*(10.5/11)
    i,a,da = axis(u[:1],len(c))
    j,b,db = axis(u[1:],len(c))
    block = c[i[0,:,None],j[0,None,:]]
    z = a[0]@block@b[0]
    slope = torch.stack((da[0]@block@b[0],a[0]@block@db[0]))*(10.5/11)
    return z,slope,i[0],j[0],a[0],b[0],block


def hit(m,c,shift):
    # Field +8 degrees, d line, sample 1700 (zero based).
    p,d = [v[2,1,1700] for v in m.rays]
    p = p-torch.stack((shift,shift*0,shift*0))
    t = -p[2]/d[2]
    for _ in range(4):
        h = p+t*d
        z,slope,*_ = patch(c,h[:2])
        t = t-(h[2]-z)/(d[2]-slope@d[:2])
    return p+t*d
