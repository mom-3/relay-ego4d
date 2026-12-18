#include <cuda_runtime.h>
#include <cuda_bf16.h>
using bf=__nv_bfloat16;
struct alignas(16) Vec { bf v[8]; };
__global__ void gate(const Vec * __restrict__ x, const Vec * __restrict__ y,Vec * __restrict__ z,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    Vec a=x[i],b=y[i],c;
    #pragma unroll
    for(int j=0;j<8;++j){
        float f=float(a.v[j]);
        c.v[j]=bf(f/(1.f+expf(-f)))*b.v[j];
    }
    z[i]=c;
}
extern "C" int swiglu(const Vec* x,const Vec* y,Vec* z,int n,cudaStream_t stream){
 gate<<<(n+255)/256,256,0,stream>>>(x,y,z,n);
 return cudaPeekAtLastError();
}
