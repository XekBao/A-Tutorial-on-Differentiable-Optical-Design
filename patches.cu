// One thread per local cell. Reuse the matrix from trace_kernel.cu.
template<bool reverse>
__device__ void change_basis(const double* src,double* dst,int count){
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=count) return;
    int start=(id/3721)*4096+((id/61)%61)*64+id%61;
    double tmp[4][4]={};
    #pragma unroll
    for(int i=0;i<4;i++){
        #pragma unroll
        for(int j=0;j<4;j++){
            double v=reverse?src[16*id+4*i+j]:src[start+64*i+j];
            #pragma unroll
            for(int r=0;r<4;r++)
                tmp[r][j]+=(reverse?basis_m(i,r):basis_m(r,i))*v;
        }
    }
    #pragma unroll
    for(int r=0;r<4;r++){
        #pragma unroll
        for(int s=0;s<4;s++){
            double v=0;
            #pragma unroll
            for(int j=0;j<4;j++)
                v+=tmp[r][j]*(reverse?basis_m(j,s):basis_m(s,j));
            if(reverse) atomicAdd(dst+start+64*r+s,v);
            else dst[16*id+4*r+s]=v;
        }
    }
}
extern "C" __global__ void f_patches(const double* src,double* dst,int n){
    change_basis<false>(src,dst,n);
}
extern "C" __global__ void b_patches(const double* src,double* dst,int n){
    change_basis<true>(src,dst,n);
}
