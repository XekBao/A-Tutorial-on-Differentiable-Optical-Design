// Experiment 11. One FP64 thread per ray, CUDA C++ compiled with NVRTC.
// The prescription, bounds and path order are prevalidated before timing.
struct V { double x,y,z; };
__device__ V operator+(V a,V b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
__device__ V operator-(V a,V b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
__device__ V operator*(V a,double s){return {a.x*s,a.y*s,a.z*s};}
__device__ double dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
__device__ V unit(V a){return a*(1./sqrt(dot(a,a)));}
__device__ V norm_vjp(V a,V g){
    V n=unit(a);
    return (g-n*dot(n,g))*(1./sqrt(dot(a,a)));
}
struct Surface { double z,x,y,xx,xy,yy; }; // sag, slope and Hessian
struct Record { V h,d; double t; };

__device__ Surface asphere(const double* c,double x,double y){
    double r=x*x+y*y,u=r*.01,k=1+c[1],a=c[0];
    double b=sqrt(1-k*a*a*r);
    double z=a*r/(1+b)+u*u*(c[2]+u*(c[3]+u*(c[4]+u*c[5])));
    double s=a/b+.02*u*(2*c[2]+u*(3*c[3]+u*(4*c[4]+u*5*c[5])));
    double h=k*a*a*a/(b*b*b)+.0004*(2*c[2]+u*(6*c[3]+u*(12*c[4]+u*20*c[5])));
    return {z,x*s,y*s,s+h*x*x,h*x*y,s+h*y*y};
}
// Experiment 14 specializes the same ray path at compile time.
#ifndef GRID_SIZE
#define GRID_SIZE 64
#endif
constexpr int CELLS=GRID_SIZE-3;
#ifndef BASIS
#define BASIS 2
#endif
#if BASIS >= 3
__device__ constexpr double basis_m(int r,int j){
    const double m[16]={1,4,1,0,-3,0,3,0,3,-6,3,0,-1,3,-3,1};
    return m[4*r+j]/6.;
}
#endif
__device__ int surface_size(){
    return BASIS==4 ? CELLS*CELLS*16 : GRID_SIZE*GRID_SIZE;
}
__device__ int entry(int x,int y,int i,int j){
    return BASIS==4 ? (CELLS*x+y)*16+4*i+j : GRID_SIZE*(x+i)+y+j;
}
// Experiment 16. Per face: 4*CELLS bin indices followed by rows
// [left edge, reciprocal width, 16 polynomial coefficients] for each cell.
constexpr int META=22*CELLS;
struct Cubic {
    int i;
    double a[4],b[4],c[4];
    __device__ Cubic(double x,double half,const double* axis){
#ifdef NONUNIFORM
        int bin=max(0,min(4*CELLS-1,(int)floor((x+11.)*(4*CELLS/22.))));
        i=(int)axis[bin];
        const double* row=axis+4*CELLS;
        if(i+1<CELLS && x>=row[18*(i+1)]) i++;
        double k=row[18*i+1],t=(x-row[18*i])*k;
#else
        double k=(0.5*CELLS)/half,u=(x+half)*k;
        // Guard out-of-domain probes against out-of-bounds memory access.
        i=max(0,min(CELLS-1,(int)floor(u)));
        double t=u-i,s=1-t;
#endif
#if BASIS == 1
        // Triangular Cox-de Boor recurrence, including both spatial derivatives.
        #pragma unroll
        for(int j=0;j<4;j++){ a[j]=(j==3); b[j]=c[j]=0; }
        #pragma unroll
        for(int p=1;p<=3;p++){
            #pragma unroll
            for(int j=3-p;j<4;j++){
                double aa=j<3?a[j+1]:0,bb=j<3?b[j+1]:0,cc=j<3?c[j+1]:0;
                double l=t+3-j,r=p+1-l;
                c[j]=(l*c[j]+r*cc+2*k*(b[j]-bb))/p;
                b[j]=(l*b[j]+r*bb+k*(a[j]-aa))/p;
                a[j]=(l*a[j]+r*aa)/p;
            }
        }
#elif BASIS == 2
        a[0]=s*s*s/6; a[1]=(4-6*t*t+3*t*t*t)/6;
        a[2]=(4-6*s*s+3*s*s*s)/6; a[3]=t*t*t/6;
        b[0]=-s*s*k/2; b[1]=(3*t*t-4*t)*k/2;
        b[2]=(4*s-3*s*s)*k/2; b[3]=t*t*k/2;
        c[0]=s*k*k; c[1]=(3*t-2)*k*k; c[2]=(3*s-2)*k*k; c[3]=t*k*k;
#else
        double v[4]={1,t,t*t,t*t*t},dv[4]={0,k,2*k*t,3*k*t*t},dd[4]={0,0,2*k*k,6*k*k*t};
        #pragma unroll
        for(int j=0;j<4;j++){
#if BASIS == 3
            a[j]=b[j]=c[j]=0;
            #pragma unroll
            for(int q=0;q<4;q++){
#ifdef NONUNIFORM
                double w=axis[4*CELLS+18*i+2+4*q+j];
#else
                double w=basis_m(q,j);
#endif
                a[j]+=v[q]*w; b[j]+=dv[q]*w; c[j]+=dd[q]*w;
            }
#else
            a[j]=v[j]; b[j]=dv[j]; c[j]=dd[j];
#endif
        }
#endif
    }
};
__device__ Surface spline(const double* c,double x,double y,double half,const double* axis){
    Cubic u(x,half,axis),v(y,half,axis);
    Surface f={};
    #pragma unroll
    for(int i=0;i<4;i++){
        double z=0,dy=0,ddy=0;
        #pragma unroll
        for(int j=0;j<4;j++){
            double a=c[entry(u.i,v.i,i,j)];
            z+=a*v.a[j]; dy+=a*v.b[j]; ddy+=a*v.c[j];
        }
        f.z+=u.a[i]*z; f.x+=u.b[i]*z; f.y+=u.a[i]*dy;
        f.xx+=u.c[i]*z; f.xy+=u.b[i]*dy; f.yy+=u.a[i]*ddy;
    }
    return f;
}
__device__ Surface polynomial(const double* c,double x,double y){
    // Nested Horner evaluation, triangular ordering by total degree.
    double u=x*.1,v=y*.1;
    Surface f={};
    #pragma unroll
    for(int i=10;i>=0;--i){
        double z=0,dy=0,ddy=0;
        #pragma unroll
        for(int j=10-i;j>=0;--j){
            int k=(i+j)*(i+j+1)/2+j;
            ddy=ddy*v+2*dy; dy=dy*v+z; z=z*v+c[k];
        }
        f.xx=f.xx*u+2*f.x; f.xy=f.xy*u+f.y; f.yy=f.yy*u+ddy;
        f.x=f.x*u+f.z; f.y=f.y*u+dy; f.z=f.z*u+z;
    }
    f.x*=.1; f.y*=.1; f.xx*=.01; f.xy*=.01; f.yy*=.01;
    return f;
}

// Experiment 12 appends the number of trainable surfaces to cfg.
template<bool lens,bool bs,bool multi>
__device__ Surface eval(const double* c,const double* cfg,int j,V h){
    if(multi && j<cfg[60]) c+=j*(bs?surface_size():6);
    else if(j) return asphere(cfg+6*j,h.x,h.y);
    if(bs) return spline(c,h.x,h.y,multi?11.:10.5,
#ifdef NONUNIFORM
                         cfg+61+j*META
#else
                         nullptr
#endif
                         );
    if(lens) return asphere(c,h.x,h.y);
    return polynomial(c,h.x,h.y);
}
__device__ V raw(Surface s){return {-s.x,-s.y,1};}
__device__ V interact(V d,V n,double eta,bool lens,int j){
    if(!lens) return d-n*(2*dot(d,n));
    V a=(d-n*dot(d,n))*eta;
    V o=a+n*sqrt(1-dot(a,a));
    return j ? unit(o) : o;
}
__device__ void accumulate(double* g,double val){
    // Launch full warps. All lanes use the same analytic coefficient.
    #pragma unroll
    for(int s=16;s;s/=2) val+=__shfl_down_sync(0xffffffff,val,s);
    if(!(threadIdx.x&31)) atomicAdd(g,val);
}
template<bool lens,bool bs>
__device__ void scatter(double* g,const double* c,double x,double y,double w,double gx,double gy,double half,const double* axis=nullptr){
    if(bs){
        Cubic u(x,half,axis),v(y,half,axis);
        #pragma unroll
        for(int i=0;i<4;i++){
            #pragma unroll
            for(int j=0;j<4;j++){
                double val=(w*u.a[i]+gx*u.b[i])*v.a[j]+gy*u.a[i]*v.b[j];
                atomicAdd(g+entry(u.i,v.i,i,j),val);
            }
        }
    }else if(lens){
        double r=x*x+y*y,a=c[0],b=sqrt(1-(1+c[1])*a*a*r),s=x*gx+y*gy;
        double z=a*r/(1+b);
        accumulate(g,w*r/(b*(1+b))+s/(b*b*b));
        accumulate(g+1,.5*w*a*z*z/b+.5*s*a*a*a*r/(b*b*b));
        double u=.01*r,p=u;
        #pragma unroll
        for(int j=2;j<=5;j++){ accumulate(g+j,p*(w*u+s*.02*j)); p*=u; }
    }else{
        double u=x*.1,v=y*.1,px=1,dx=0;
        #pragma unroll
        for(int i=0;i<=10;i++){
            double py=1,dy=0;
            #pragma unroll
            for(int j=0;j<=10-i;j++){
                accumulate(g+(i+j)*(i+j+1)/2+j,(w*px+gx*dx)*py+gy*px*dy);
                dy=dy*v+.1*py; py*=v;
            }
            dx=dx*u+.1*px; px*=u;
        }
    }
}
#if BASIS >= 3
// Experiment 17. Apply the adjoint of the local basis change before scatter.
// The geometric adjoint always traverses the entire optical path.
__device__ void weights4(const Cubic& u,const double* axis,double* a,double* b){
    #pragma unroll
    for(int i=0;i<4;i++){
#if BASIS == 3
        // Direct evaluation already applied M to both the powers and derivatives.
        a[i]=u.a[i]; b[i]=u.b[i];
#else
        a[i]=b[i]=0;
        #pragma unroll
        for(int j=0;j<4;j++){
#ifdef NONUNIFORM
            double m=axis[4*CELLS+18*u.i+2+4*j+i];
#else
            double m=basis_m(j,i);
#endif
            a[i]+=m*u.a[j]; b[i]+=m*u.b[j];
        }
#endif
    }
}
template<bool filter>
__device__ void selected(double* grad,const int* slots,const unsigned char* active,
                         const double* cfg,int face,V hit,double w,double gx,double gy){
#ifdef NONUNIFORM
    const double* axis=cfg+61+face*META;
#else
    const double* axis=nullptr;
#endif
    Cubic u(hit.x,11.,axis),v(hit.y,11.,axis);
    if(filter && !active[(face*CELLS+u.i)*CELLS+v.i]) return;
    double a[4],b[4],p[4],q[4];
    weights4(u,axis,a,b); weights4(v,axis,p,q);
    #pragma unroll
    for(int i=0;i<4;i++){
        #pragma unroll
        for(int j=0;j<4;j++){
            int id=slots[(face*GRID_SIZE+u.i+i)*GRID_SIZE+v.i+j];
            if(id>=0) atomicAdd(grad+id,(w*a[i]+gx*b[i])*p[j]+gy*a[i]*q[j]);
        }
    }
}
#endif
template<bool lens,bool bs,bool multi=false>
__device__ void forward(const V* src,const V* dir,const double* c,const double* cfg,
                        double* xy,Record* path,int count){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count) return;
    V p=src[i],d=dir[i];
    bool valid=true;
    int color=lens ? (i/(count/9))%3 : 0;
    const int faces=lens?6:1;
    const double z0=lens?0.:40.;
    #pragma unroll 1
    for(int j=0;j<faces;j++){
        double t=(z0-p.z)/d.z;
        #pragma unroll 1
        for(int step=0;step<4;step++){
            V h=p+d*t;
            if(multi && bs && j<cfg[60]) valid &= fabs(h.x)<11. && fabs(h.y)<11.;
            Surface s=eval<lens,bs,multi>(c,cfg,j,h);
            t-=(h.z-z0-s.z)/dot(raw(s),d);
        }
        V h=p+d*t;
        Surface f=eval<lens,bs,multi>(c,cfg,j,h);
        if(multi){
            valid &= t>0 && dot(raw(f),d)>1e-6 && fabs(h.z-f.z)<1e-11 && h.x*h.x+h.y*h.y<=196;
            if(bs && j<cfg[60]) valid &= fabs(h.x)<11. && fabs(h.y)<11.;
        }
        V n=unit(raw(f));
        if(path) path[j*count+i]={h,d,t};
        d=interact(d,n,lens?cfg[36+3*j+color]:0,lens,j);
        p=h;
        if(lens) p.z-=cfg[54+j];
    }
    double t=((lens?0.:-10.)-p.z)/d.z;
    xy[2*i]=p.x+t*d.x; xy[2*i+1]=p.y+t*d.y;
    if(multi && !(valid && t>0 && d.z>0)) xy[2*i]=__longlong_as_double(0x7ff8000000000000LL);
}

template<bool lens,bool bs,bool multi=false,int sparse=0>
__device__ void backward(const double* c,const double* cfg,const Record* path,
                         const double* upstream,double* grad,int count,
                         const int* slots=nullptr,const unsigned char* active=nullptr){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count) return;
    int color=lens ? (i/(count/9))%3 : 0;
    const int faces=lens?6:1;
    V gh={},go={};
    #pragma unroll 1
    for(int j=faces-1;j>=0;j--){
        Record ray=path[j*count+i];
        V h=ray.h,d=ray.d;
        Surface s=eval<lens,bs,multi>(c,cfg,j,h);
        V r=raw(s),n=unit(r);
        double eta=lens?cfg[36+3*j+color]:0;
        if(j==faces-1){
            V out=interact(d,n,eta,lens,j);
            double t=((lens?cfg[54+j]:-10.)-h.z)/out.z;
            double x=upstream[2*i],y=upstream[2*i+1];
            gh={x,y,-(x*out.x+y*out.y)/out.z};
            go=gh*t;
        }
        V gd,gn;
        if(lens){
            V a=(d-n*dot(n,d))*eta;
            double b=sqrt(1-dot(a,a));
            if(j) go=norm_vjp(a+n*b,go);
            V gt=(go-a*(dot(go,n)/b))*eta;
            gd=gt-n*dot(gt,n);
            gn=go*b-gt*dot(n,d)-d*dot(gt,n);
        }else{
            gd=go-n*(2*dot(n,go));
            gn=(d*dot(go,n)+go*dot(n,d))*(-2);
        }
        V gr=norm_vjp(r,gn);
        double gx=-gr.x,gy=-gr.y;
        gh.x+=s.xx*gx+s.xy*gy;
        gh.y+=s.xy*gx+s.yy*gy;
        double w=dot(gh,d)/dot(r,d);
#if BASIS >= 3
        if(sparse) selected<sparse==2>(grad,slots,active,cfg,j,h,w,gx,gy);
        else
#endif
        if(multi && j<cfg[60]){
            int offset=j*(bs?surface_size():6);
            scatter<lens,bs>(grad+offset,c+offset,h.x,h.y,w,gx,gy,11.
#ifdef NONUNIFORM
                             ,cfg+61+j*META
#endif
                             );
        }else if(j==0) scatter<lens,bs>(grad,c,h.x,h.y,w,gx,gy,10.5);
        gh=gh-r*w;
        go=gd+gh*ray.t;
    }
}

#define PAIR(tag,L,B,M) \
extern "C" __global__ void f_##tag(const V* p,const V* d,const double* c,const double* cfg,double* xy,Record* path,int n){forward<L,B,M>(p,d,c,cfg,xy,path,n);} \
extern "C" __global__ void b_##tag(const double* c,const double* cfg,const Record* path,const double* upstream,double* g,int n){backward<L,B,M>(c,cfg,path,upstream,g,n);}
PAIR(lens,true,false,false)
PAIR(lens_bs,true,true,false)
PAIR(xy,false,false,false)
PAIR(xy_bs,false,true,false)
PAIR(multi,true,false,true)
PAIR(multi_bs,true,true,true)
#if BASIS >= 3
extern "C" __global__ void b_selected(const double* c,const double* cfg,const Record* path,
        const double* upstream,double* g,const int* slots,const unsigned char* active,int count){
    backward<true,true,true,1>(c,cfg,path,upstream,g,count,slots,active);
}
extern "C" __global__ void b_filtered(const double* c,const double* cfg,const Record* path,
        const double* upstream,double* g,const int* slots,const unsigned char* active,int count){
    backward<true,true,true,2>(c,cfg,path,upstream,g,count,slots,active);
}
#endif
