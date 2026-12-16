"""Independent NumPy complex-step oracle at the shared quadratic starting surface."""
import numpy as np


def cardinal(x,cell,offset,k):
    t = (x+10.5)*((k-3)/21)-cell
    # Coefficients of 1, t, t^2, t^3 for the chosen cubic piece.
    a,b,c,d = np.array([[1,-3,3,-1],[4,0,-6,3],[1,3,3,-3],[0,0,0,1]])[offset].T
    return ((a+t*(b+t*(c+t*d)))/6, (b+t*(2*c+3*t*d))*(k-3)/126)


def oracle(key,count=1024,phase=.013,step=1e-22):
    k = int(key[2:])
    i = np.arange(count)
    a = phase+i*(np.pi*(3-np.sqrt(5)))
    r = 10*np.sqrt((i+.5)/count)
    px,py = r*np.cos(a)-8,r*np.sin(a)-4

    # Parameterize by global z, so x=px+0.2z and y=py+0.1z.
    def base(x,y):
        return (40+.0012*x-.0009*y-.0046*x*x+.00015*x*y-.0054*y*y,
                .0012-.0092*x+.00015*y,-.0009+.00015*x-.0108*y)

    z = np.full(count,40.)
    for _ in range(6):
        z = base(px+.2*z,py+.1*z)[0]
    if key.startswith('bs'):
        ix = np.floor((px+.2*z+10.5)*(k-3)/21).astype(int)
        iy = np.floor((py+.1*z+10.5)*(k-3)/21).astype(int)
        rx,ry = np.repeat(np.arange(4),4),np.tile(np.arange(4),4)
        index = (ix[:,None]+rx)*k+iy[:,None]+ry
        size = k*k

        def basis(x,y):
            u,du = cardinal(x,ix[:,None],rx,k)
            v,dv = cardinal(y,iy[:,None],ry,k)
            return u*v,du*v,u*dv
    else:
        size = (k+1)*(k+2)//2
        index = np.broadcast_to(np.arange(size),(count,size))
        ix,iy = np.array([(i-j,j) for i in range(k+1) for j in range(i+1)]).T

        def basis(x,y):
            u,v = x/10,y/10
            return (u**ix*v**iy,ix/10*u**np.maximum(ix-1,0)*v**iy,
                    iy/10*u**ix*v**np.maximum(iy-1,0))

    # One ray per row, one complex-valued coefficient perturbation per column.
    z = z[:,None].astype(complex)
    for _ in range(4):
        x,y = px[:,None]+.2*z,py[:,None]+.1*z
        sag,sx,sy = base(x,y)
        b,bx,by = basis(x,y)
        sx,sy = sx+1j*step*bx,sy+1j*step*by
        z = z-(z-sag-1j*step*b)/(1-.2*sx-.1*sy)
    x,y = px[:,None]+.2*z,py[:,None]+.1*z
    _,sx,sy = base(x,y)
    b,bx,by = basis(x,y)
    sx,sy = sx+1j*step*bx,sy+1j*step*by
    scale = 2*(1-.2*sx-.1*sy)/(1+sx**2+sy**2)
    t = (-10-z)/(1-scale)
    cost = (x+t*(.2+scale*sx)-10)**2+(y+t*(.1+scale*sy)-5)**2
    g = np.bincount(index.ravel(),weights=cost.imag.ravel()/step,minlength=size)/count
    active = np.unique(index[np.abs(b.real)>0]).size
    return float(cost.real[:,0].mean()),g,int(active)
