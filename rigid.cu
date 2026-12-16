// Experiment 13. Appended to trace_kernel.cu at compilation.
// 36 physical coefficients, 18 index ratios, seven row-major 3x4 maps.
__device__ V turn(const double* a,V v){
    return {a[0]*v.x+a[1]*v.y+a[2]*v.z,
            a[4]*v.x+a[5]*v.y+a[6]*v.z,
            a[8]*v.x+a[9]*v.y+a[10]*v.z};
}
__device__ V move_point(const double* a,V v){
    return turn(a,v)+V{a[3],a[7],a[11]};
}
__device__ V pull(const double* a,V g){
    return {a[0]*g.x+a[4]*g.y+a[8]*g.z,
            a[1]*g.x+a[5]*g.y+a[9]*g.z,
            a[2]*g.x+a[6]*g.y+a[10]*g.z};
}
__device__ void row_grad(double* g,V p,V d,double u,double v){
    V a=p*u+d*v;
    accumulate(g,a.x); accumulate(g+1,a.y); accumulate(g+2,a.z); accumulate(g+3,u);
}
__device__ void map_grad(double* g,V p,V d,V u,V v){
    row_grad(g,p,d,u.x,v.x);
    row_grad(g+4,p,d,u.y,v.y);
    row_grad(g+8,p,d,u.z,v.z);
}
extern "C" __global__ void f_rigid(const V* src,const V* dir,const double* c,const double* cfg,
                                    double* xy,Record* path,int count){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count) return;
    int color=(i/(count/9))%3;
    V p=move_point(c+54,src[i]),d=turn(c+54,dir[i]);
    bool valid=true;
    #pragma unroll 1
    for(int j=0;j<6;j++){
        const double* face=c+6*j;
        double t=-p.z/d.z;
        #pragma unroll 1
        for(int k=0;k<4;k++){
            V h=p+d*t;
            Surface f=asphere(face,h.x,h.y);
            t-=(h.z-f.z)/dot(raw(f),d);
        }
        V h=p+d*t;
        Surface f=asphere(face,h.x,h.y);
        valid &= t>0 && dot(raw(f),d)>1e-6 && fabs(h.z-f.z)<1e-11 && h.x*h.x+h.y*h.y<=196;
        if(path) path[j*count+i]={h,d,t};
        V out=interact(d,unit(raw(f)),c[36+3*j+color],true,j);
        const double* a=c+66+12*j;
        p=move_point(a,h); d=turn(a,out);
    }
    double t=-p.z/d.z;
    xy[2*i]=p.x+t*d.x; xy[2*i+1]=p.y+t*d.y;
    if(!(valid && t>0 && d.z>0)) xy[2*i]=__longlong_as_double(0x7ff8000000000000LL);
}
extern "C" __global__ void b_rigid(const double* c,const double* cfg,const Record* path,
                                   const double* upstream,double* grad,int count){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count) return;
    int color=(i/(count/9))%3;
    V u={},v={};
    #pragma unroll 1
    for(int j=5;j>=0;--j){
        Record ray=path[j*count+i];
        V h=ray.h,d=ray.d;
        Surface f=asphere(c+6*j,h.x,h.y);
        V r=raw(f),n=unit(r);
        int idx=36+3*j+color;
        double eta=c[idx];
        V tangent=d-n*dot(n,d),a=tangent*eta;
        double b=sqrt(1-dot(a,a));
        V out=j?unit(a+n*b):a+n*b;
        int offset=66+12*j;
        const double* map=c+offset;
        if(j==5){
            V p=move_point(map,h),q=turn(map,out);
            double x=upstream[2*i],y=upstream[2*i+1];
            u={x,y,-(x*q.x+y*q.y)/q.z};
            v=u*(-p.z/q.z);
        }
        map_grad(grad+offset,h,out,u,v);
        V gh=pull(map,u),go=pull(map,v);
        if(j) go=norm_vjp(a+n*b,go);
        V ga=go-a*(dot(go,n)/b);
        accumulate(grad+idx,dot(ga,tangent)); // one wavelength per warp
        V gt=ga*eta;
        V gd=gt-n*dot(gt,n);
        V gn=go*b-gt*dot(n,d)-d*dot(gt,n);
        V gr=norm_vjp(r,gn);
        double gx=-gr.x,gy=-gr.y;
        gh.x+=f.xx*gx+f.xy*gy;
        gh.y+=f.xy*gx+f.yy*gy;
        double w=dot(gh,d)/dot(r,d);
        scatter<true,false>(grad+6*j,c+6*j,h.x,h.y,w,gx,gy,11.);
        u=gh-r*w;
        v=gd+u*ray.t;
        if(!j){
            // Recover source in global coordinates via the orthogonal inverse.
            V p=h-d*ray.t;
            V src=pull(c+54,p-V{c[57],c[61],c[65]});
            map_grad(grad+54,src,pull(c+54,d),u,v);
        }
    }
}
