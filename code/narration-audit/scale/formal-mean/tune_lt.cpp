#include <cublasLt.h>
#include <cstdio>
struct Plan {
 cublasLtHandle_t h{};
 cublasLtMatmulDesc_t op{};
 cublasLtMatrixLayout_t a{},b{},d{};
 cublasLtMatmulHeuristicResult_t alg[32]{};
 int count=0;
};
#define OK(x) if(auto err=(x)){fprintf(stderr,"lt error %d at %d\n",err,__LINE__);return -1;}
extern "C" int init(Plan** res,int m,int k,int n,void *bias,int gelu,size_t size){
 auto p=*res=new Plan;
 OK(cublasLtCreate(&p->h))
 OK(cublasLtMatmulDescCreate(&p->op,CUBLAS_COMPUTE_32F,CUDA_R_32F))
 auto tr=CUBLAS_OP_T;
 OK(cublasLtMatmulDescSetAttribute(p->op,CUBLASLT_MATMUL_DESC_TRANSA,&tr,sizeof(tr)))
 if(bias){
 auto ep=gelu?CUBLASLT_EPILOGUE_GELU_BIAS:CUBLASLT_EPILOGUE_BIAS;
 OK(cublasLtMatmulDescSetAttribute(p->op,CUBLASLT_MATMUL_DESC_EPILOGUE,&ep,sizeof(ep)))
 OK(cublasLtMatmulDescSetAttribute(p->op,CUBLASLT_MATMUL_DESC_BIAS_POINTER,&bias,sizeof(bias)))
 }
 OK(cublasLtMatrixLayoutCreate(&p->a,CUDA_R_16BF,k,n,k))
 OK(cublasLtMatrixLayoutCreate(&p->b,CUDA_R_16BF,k,m,k))
 OK(cublasLtMatrixLayoutCreate(&p->d,CUDA_R_16BF,n,m,n))
 cublasLtMatmulPreference_t pref;
 OK(cublasLtMatmulPreferenceCreate(&pref))
 OK(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&size,sizeof(size)))
 OK(cublasLtMatmulAlgoGetHeuristic(p->h,p->op,p->a,p->b,p->d,p->d,pref,32,p->alg,&p->count))
 cublasLtMatmulPreferenceDestroy(pref);
 return p->count;
}
extern "C" int run(Plan*p,int i,void*x,void*w,void*y,void*ws,size_t size,cudaStream_t st){
 float one=1,zero=0;
 if(i<0||i>=p->count)return -1;
 return cublasLtMatmul(p->h,p->op,&one,w,p->a,x,p->b,&zero,y,p->d,y,p->d,&p->alg[i].algo,ws,size,st);
}
