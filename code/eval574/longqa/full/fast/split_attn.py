import torch,triton
import triton.language as tl
@triton.jit
def seg(Q,K,V,M,Z,N:tl.constexpr,S:tl.constexpr,D:tl.constexpr,T:tl.constexpr,G:tl.constexpr):
 i=tl.program_id(0)
 part=tl.program_id(1)
 j=tl.arange(0,D)
 q0=tl.load(Q+i*D*2+j).to(tl.float32)
 q1=tl.load(Q+i*D*2+D+j).to(tl.float32)
 m0=tl.full((),-float('inf'),tl.float32)
 m1=tl.full((),-float('inf'),tl.float32)
 l0=tl.full((),0.,tl.float32)
 l1=tl.full((),0.,tl.float32)
 a0=tl.full((D,),0.,tl.float32)
 a1=tl.full((D,),0.,tl.float32)
 for it in range(G):
  t=part*T*G+it*T+tl.arange(0,T)
  mk=tl.load(M+(i//8)*N+t,mask=t<N,other=-1e30).to(tl.float32)
  offs=i*N*D+t[:,None]*D+j[None,:]
  k=tl.load(K+offs,mask=t[:,None]<N,other=0.).to(tl.float32)
  v=tl.load(V+offs,mask=t[:,None]<N,other=0.).to(tl.float32)
  x0=tl.where(mk==0,tl.sum(k*q0[None,:],1)*0.12751743082459868,-1.e20)
  x1=tl.where(mk==0,tl.sum(k*q1[None,:],1)*0.12751743082459868,-1.e20)
  t0=tl.maximum(m0,tl.max(x0,0))
  t1=tl.maximum(m1,tl.max(x1,0))
  p0=tl.exp2(x0-t0)
  p1=tl.exp2(x1-t1)
  r0=tl.exp2(m0-t0)
  r1=tl.exp2(m1-t1)
  a0=a0*r0+tl.sum(p0[:,None]*v,0)
  a1=a1*r1+tl.sum(p1[:,None]*v,0)
  l0=l0*r0+tl.sum(p0,0)
  l1=l1*r1+tl.sum(p1,0)
  m0=t0
  m1=t1
 off=((2*i)*S+part)*(D+2)
 off1=off+S*(D+2)
 tl.store(Z+off+j,a0)
 tl.store(Z+off1+j,a1)
 tl.store(Z+off+D,m0)
 tl.store(Z+off1+D,m1)
 tl.store(Z+off+D+1,l0)
 tl.store(Z+off1+D+1,l1)
@triton.jit
def merge(Z,Y,S:tl.constexpr,D:tl.constexpr,P:tl.constexpr):
 i=tl.program_id(0)
 p=tl.arange(0,P)
 offs=(i*S+p)*(D+2)
 x=tl.load(Z+offs+D,mask=p<S,other=-float('inf'))
 weights=tl.exp2(x-tl.max(x,0))
 sums=tl.load(Z+offs+D+1,mask=p<S,other=0.)
 d=tl.arange(0,D)
 a=tl.load(Z+offs[:,None]+d[None,:],mask=p[:,None]<S,other=0.)
 tl.store(Y+i*D+d,tl.sum(a*weights[:,None],0)/tl.sum(weights*sums,0))
def split_decode(q,k,v,mask):
 b,h,n,d=k.shape
 assert q.shape==(b,16,1,128) and h==8 and d==128 and mask.shape==(b,1,1,n)
 parts=triton.cdiv(n,512)
 z=torch.empty((b*16,parts,130),device=q.device,dtype=torch.float32)
 y=torch.empty((b,16,1,128),device=q.device,dtype=q.dtype)
 seg[(b*8,parts)](q.contiguous(),k,v,mask,z,n,parts,128,32,16,num_warps=4)
 merge[(b*16,)](z,y,parts,128,triton.next_power_of_2(parts),num_warps=4)
 return y
if __name__=='__main__':
 torch.manual_seed(4)
 for b,n in [(5,48256),(23,8704)]:
  q,k,v=[torch.randn(s,device='cuda',dtype=torch.bfloat16) for s in [(b,16,1,128),(b,8,n,128),(b,8,n,128)]]
  m=torch.zeros((b,1,1,n),device=q.device,dtype=q.dtype);m[:,:,:,:351]=-3e38;m[:,:,:,n-954:]=-3e38
  y=split_decode(q,k,v,m)
  def ref():return torch.nn.functional.scaled_dot_product_attention(q.view(b,8,2,128),k,v,attn_mask=m).reshape_as(y)
  r=ref()
  print(b,n,(y-r).abs().max().item(),torch.nn.functional.cosine_similarity(r.float(),y.float(),dim=-1).min().item())
  for name,fn in [('stock',ref),('split',lambda:split_decode(q,k,v,m))]:
   fn();a=torch.cuda.Event(enable_timing=True);e=torch.cuda.Event(enable_timing=True);a.record()
   for _ in range(60):fn()
   e.record();e.synchronize();print(name,a.elapsed_time(e)/60)
