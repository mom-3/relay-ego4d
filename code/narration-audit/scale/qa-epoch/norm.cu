#include <cuda_runtime.h>
#include <cuda_bf16.h>
using bf=__nv_bfloat16;
struct alignas(8) Vec { bf x[4]; };
template<int D>
__global__ void rms_warp(const bf* __restrict__ X,const bf* __restrict__ W,bf* __restrict__ Y, int rows, float eps){
 int r=blockIdx.x*blockDim.y+threadIdx.y;
 if (r>=rows) return;
 const int lane=threadIdx.x;
 const bf* x=X+r*D;
 bf* y=Y+r*D;
 float sums[4]={}; float a[D/32];
 #pragma unroll
 for(int i=0;i<D/128;i++){
   if constexpr(D==128){
     #pragma unroll
     for(int j=0;j<4;j++) a[j]=float(x[lane+32*j]);
   }else{
     Vec v=reinterpret_cast<const Vec*>(x)[lane+i*32];
     #pragma unroll
     for(int j=0;j<4;j++) a[4*i+j]=float(v.x[j]);
   }
   #pragma unroll
   for(int j=0;j<4;j++) sums[j]+=a[4*i+j]*a[4*i+j];
 }
 float sum=((sums[0]+sums[1])+sums[2])+sums[3];
 #pragma unroll
 for(int i=1;i<32;i*=2) sum+=__shfl_down_sync(0xffffffff,sum,i);
 float inv=rsqrtf(__shfl_sync(0xffffffff,sum,0)*(1.f/D)+eps);
 #pragma unroll
 for(int i=0;i<D/128;i++){
   if constexpr(D==128){
     #pragma unroll
     for(int j=0;j<4;j++) y[lane+32*j]=bf(a[j]*inv)*W[lane+32*j];
   }else{
     Vec v,w=reinterpret_cast<const Vec*>(W)[lane+i*32];
     #pragma unroll
     for(int j=0;j<4;j++) v.x[j]=bf(a[4*i+j]*inv)*w.x[j];
     reinterpret_cast<Vec*>(y)[lane+i*32]=v;
   }
 }
}
extern "C" int apply(const bf* x,const bf* w,bf* y,int rows,int d,float eps,cudaStream_t stream){
 if(d==128)rms_warp<128><<<(rows+7)/8,dim3(32,8),0,stream>>>(x,w,y,rows,eps);
 else if(d==2048)rms_warp<2048><<<(rows+3)/4,dim3(32,4),0,stream>>>(x,w,y,rows,eps);
 else return -1;
 return cudaPeekAtLastError();
}
