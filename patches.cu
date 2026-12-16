// One thread per local cell. Reuse the matrix from trace_kernel.cu.
template<bool reverse>
__device__ void change_basis(const double* src,double* dst,int count,
                             const double* cfg=nullptr,const int* ids=nullptr){
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=count) return;
    if(ids) id=ids[id];
#ifdef NONUNIFORM
    const double* axis=cfg+61+(id/(CELLS*CELLS))*META+4*CELLS;
    const double* mx=axis+18*((id/CELLS)%CELLS)+2;
    const double* my=axis+18*(id%CELLS)+2;
#endif
    int start=(id/(CELLS*CELLS))*GRID_SIZE*GRID_SIZE+((id/CELLS)%CELLS)*GRID_SIZE+id%CELLS;
    double tmp[4][4]={};
    #pragma unroll
    for(int i=0;i<4;i++){
        #pragma unroll
        for(int j=0;j<4;j++){
            double v=reverse?src[16*id+4*i+j]:src[start+GRID_SIZE*i+j];
            #pragma unroll
            for(int r=0;r<4;r++)
#ifdef NONUNIFORM
                tmp[r][j]+=mx[reverse?4*i+r:4*r+i]*v;
#else
                tmp[r][j]+=(reverse?basis_m(i,r):basis_m(r,i))*v;
#endif
        }
    }
    #pragma unroll
    for(int r=0;r<4;r++){
        #pragma unroll
        for(int s=0;s<4;s++){
            double v=0;
            #pragma unroll
            for(int j=0;j<4;j++)
#ifdef NONUNIFORM
                v+=tmp[r][j]*my[reverse?4*j+s:4*s+j];
#else
                v+=tmp[r][j]*(reverse?basis_m(j,s):basis_m(s,j));
#endif
            if(reverse) atomicAdd(dst+start+GRID_SIZE*r+s,v);
            else dst[16*id+4*r+s]=v;
        }
    }
}
#ifndef NONUNIFORM
extern "C" __global__ void f_patches(const double* src,double* dst,int n){
    change_basis<false>(src,dst,n);
}
extern "C" __global__ void b_patches(const double* src,double* dst,int n){
    change_basis<true>(src,dst,n);
}
#endif
extern "C" __global__ void f_refresh(const double* src,double* dst,const double* cfg,const int* ids,int n){
    change_basis<false>(src,dst,n,cfg,ids);
}
extern "C" __global__ void b_refresh(const double* src,double* dst,const double* cfg,int n){
    change_basis<true>(src,dst,n,cfg);
}
