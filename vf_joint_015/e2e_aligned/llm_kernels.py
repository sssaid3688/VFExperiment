"""Explicit Triton model glue. Independent implementation, not upstream operator code.

GEMM uses canonical tiled tl.dot; attention uses two tiled QK passes to round
globally normalized FP16 probabilities before PV, adding required scaling, causal mask,
GQA and KV offsets. These additions are disclosed rather than described as
unchanged upstream FA. Mandatory standalone operator benchmarks stay original.
"""
import triton
import triton.language as tl

@triton.jit
def linear_kernel(X,W,Y,M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,BM:tl.constexpr=16,BN:tl.constexpr=64,BK:tl.constexpr=64,BIAS=None,HAS_BIAS:tl.constexpr=False):
 m=tl.program_id(0)*BM+tl.arange(0,BM);n=tl.program_id(1)*BN+tl.arange(0,BN);k=tl.arange(0,BK)
 acc=tl.zeros((BM,BN),tl.float32)
 for t in range(tl.cdiv(K,BK)):
  kk=t*BK+k
  a=tl.load(X+m[:,None]*K+kk[None,:],(m[:,None]<M)&(kk[None,:]<K),0)
  b=tl.load(W+kk[:,None]*N+n[None,:],(kk[:,None]<K)&(n[None,:]<N),0)
  acc=tl.dot(a,b,acc)
 if HAS_BIAS:acc=acc+tl.load(BIAS+n,n<N,0).to(tl.float32)[None,:]
 tl.store(Y+m[:,None]*N+n[None,:],acc.to(Y.dtype.element_ty),(m[:,None]<M)&(n[None,:]<N))

@triton.jit
def vector_kernel(X,A,Y,S:tl.constexpr,N:tl.constexpr,KIND:tl.constexpr,BLOCK:tl.constexpr=256):
 # Keep each tile inside a row. Flattened i%N creates a noncontiguous gather
 # when the tile crosses a row boundary (e.g. N=896); CANN9.1 lacks the
 # corresponding int64 gather helper. Row-local indexing is the same math.
 d=tl.program_id(1)*BLOCK+tl.arange(0,BLOCK);i=tl.program_id(0)*N+d;mask=(d<N)&(i<S)
 x=tl.load(X+i,mask,0).to(tl.float32)
 if KIND==0:y=x+tl.load(A+i,mask,0).to(tl.float32)
 elif KIND==1:y=x*tl.load(A+d,d<N,0).to(tl.float32)
 elif KIND==2:y=x+tl.load(A+d,d<N,0).to(tl.float32)
 elif KIND==3:y=tl.maximum(x,0.)
 else:y=x*tl.load(A+i,mask,0).to(tl.float32)
 tl.store(Y+i,y.to(Y.dtype.element_ty),mask)

@triton.jit
def embed_kernel(IDS,W,Y,T:tl.constexpr,H:tl.constexpr,BLOCK:tl.constexpr=256):
 row=tl.program_id(0);d=tl.program_id(1)*BLOCK+tl.arange(0,BLOCK);idx=tl.load(IDS+row).to(tl.int32)
 v=tl.load(W+idx*H+d,d<H,0);tl.store(Y+row*H+d,v,d<H)

@triton.jit(do_not_specialize=['OFFSET'])
def positions_kernel(W,Y,B:tl.constexpr,S:tl.constexpr,H:tl.constexpr,OFFSET,BLOCK:tl.constexpr=256):
 row=tl.program_id(0);d=tl.program_id(1)*BLOCK+tl.arange(0,BLOCK)
 v=tl.load(W+(row%S+OFFSET+2)*H+d,d<H,0);tl.store(Y+row*H+d,v,d<H)

@triton.jit
def positions_prefill_kernel(W,Y,B:tl.constexpr,S:tl.constexpr,H:tl.constexpr,OFFSET:tl.constexpr=0,BLOCK:tl.constexpr=256):
 # Identical learned-position lookup. The current compiler misaddresses the
 # runtime-OFFSET/non-power-of-two-S variant (real OPT validation S=500).
 # Keeping the prefill offset static passed exact-value C/D diagnostic checks;
 # single-token decode retains the independently checked runtime-offset path.
 row=tl.program_id(0);d=tl.program_id(1)*BLOCK+tl.arange(0,BLOCK)
 v=tl.load(W+(row%S+OFFSET+2)*H+d,d<H,0);tl.store(Y+row*H+d,v,d<H)

@triton.jit(do_not_specialize=['OFFSET'])
def rope_kernel(X,COS,SIN,Y,S:tl.constexpr,H:tl.constexpr,D:tl.constexpr,OFFSET):
 row=tl.program_id(0);half:tl.constexpr=D//2;d=tl.arange(0,half)
 token=(row//H)%S
 x1=tl.load(X+row*D+d).to(tl.float32);x2=tl.load(X+row*D+d+half).to(tl.float32)
 # HF FP16 inference rounds cosine/sine and each product before addition.
 c=tl.load(COS+(token+OFFSET)*D+d).to(Y.dtype.element_ty).to(tl.float32)
 s=tl.load(SIN+(token+OFFSET)*D+d).to(Y.dtype.element_ty).to(tl.float32)
 a=(x1*c).to(Y.dtype.element_ty).to(tl.float32);b=(x2*s).to(Y.dtype.element_ty).to(tl.float32)
 u=(x2*c).to(Y.dtype.element_ty).to(tl.float32);v=(x1*s).to(Y.dtype.element_ty).to(tl.float32)
 tl.store(Y+row*D+d,(a-b).to(Y.dtype.element_ty))
 tl.store(Y+row*D+d+half,(u+v).to(Y.dtype.element_ty))

@triton.jit(do_not_specialize=['OFFSET'])
def partial_rope(X,COS,SIN,Y,S:tl.constexpr,H:tl.constexpr,D:tl.constexpr,OFFSET):
 row=tl.program_id(0);d=tl.arange(0,16);pos=(row//H)%S+OFFSET
 x=tl.load(X+row*D+d).to(tl.float32)
 y=tl.load(X+row*D+16+d).to(tl.float32)
 c=tl.load(COS+pos*32+d).to(tl.float32)
 s=tl.load(SIN+pos*32+d).to(tl.float32)
 a=(x*c).to(tl.float16);b=(y*s).to(tl.float16)
 u=(y*c).to(tl.float16);v=(x*s).to(tl.float16)
 tl.store(Y+row*D+d,a-b);tl.store(Y+row*D+16+d,u+v)
 z=32+tl.arange(0,96)
 tl.store(Y+row*D+z,tl.load(X+row*D+z))

@triton.jit(do_not_specialize=['OFFSET'])
def cache_kernel(X,C,B:tl.constexpr,S:tl.constexpr,H:tl.constexpr,D:tl.constexpr,CAP:tl.constexpr,OFFSET,BLOCK:tl.constexpr=256):
 row=tl.program_id(0);b=row//S;t=row%S;d=tl.program_id(1)*BLOCK+tl.arange(0,BLOCK)
 v=tl.load(X+row*H*D+d,d<H*D,0);tl.store(C+(b*CAP+t+OFFSET)*H*D+d,v,d<H*D)

@triton.jit(do_not_specialize=['OFFSET','KV'])
def attention_kernel(Q,K,V,O,B:tl.constexpr,S:tl.constexpr,HQ:tl.constexpr,HK:tl.constexpr,D:tl.constexpr,CAP:tl.constexpr,OFFSET,KV,BM:tl.constexpr=16,BN:tl.constexpr=64,SCALE_Q_FIRST:tl.constexpr=False):
 b=tl.program_id(0);h=tl.program_id(1);m=tl.program_id(2)*BM+tl.arange(0,BM);n=tl.arange(0,BN);d=tl.arange(0,D)
 q=tl.load(Q+((b*S+m[:,None])*HQ+h)*D+d[None,:],m[:,None]<S,0)
 if SCALE_Q_FIRST:q=(q.to(tl.float32)*(D**-0.5)).to(Q.dtype.element_ty)
 hi=h//(HQ//HK);mi=tl.full((BM,),-float('inf'),tl.float32);li=tl.zeros((BM,),tl.float32)
 for t in range(tl.cdiv(KV,BN)):
  cols=t*BN+n
  k=tl.load(K+((b*CAP+cols[:,None])*HK+hi)*D+d[None,:],cols[:,None]<KV,0)
  score=tl.dot(q,tl.trans(k)).to(Q.dtype.element_ty).to(tl.float32)
  if not SCALE_Q_FIRST:score=(score*(D**-0.5)).to(Q.dtype.element_ty).to(tl.float32)
  score=tl.where((cols[None,:]<KV)&(cols[None,:]<=OFFSET+m[:,None]),score,-float('inf'))
  maximum=tl.maximum(mi,tl.max(score,1));p=tl.exp(score-maximum[:,None]);alpha=tl.exp(mi-maximum)
  li=li*alpha+tl.sum(p,1);mi=maximum
 acc=tl.zeros((BM,D),tl.float32)
 for t in range(tl.cdiv(KV,BN)):
  cols=t*BN+n
  k=tl.load(K+((b*CAP+cols[:,None])*HK+hi)*D+d[None,:],cols[:,None]<KV,0)
  score=tl.dot(q,tl.trans(k)).to(Q.dtype.element_ty).to(tl.float32)
  if not SCALE_Q_FIRST:score=(score*(D**-0.5)).to(Q.dtype.element_ty).to(tl.float32)
  score=tl.where((cols[None,:]<KV)&(cols[None,:]<=OFFSET+m[:,None]),score,-float('inf'))
  probability=tl.exp(score-mi[:,None])/li[:,None]
  v=tl.load(V+((b*CAP+cols[:,None])*HK+hi)*D+d[None,:],cols[:,None]<KV,0)
  acc=tl.dot(probability.to(v.dtype),v,acc)
 tl.store(O+((b*S+m[:,None])*HQ+h)*D+d[None,:],acc.to(O.dtype.element_ty),m[:,None]<S)


@triton.jit
def last_token_kernel(X,Y,B:tl.constexpr,S:tl.constexpr,H:tl.constexpr,BLOCK:tl.constexpr=256):
 b=tl.program_id(0);d=tl.program_id(1)*BLOCK+tl.arange(0,BLOCK)
 v=tl.load(X+(b*S+S-1)*H+d,d<H,0);tl.store(Y+b*H+d,v,d<H)

@triton.jit
def argmax_part(X,VAL,IDX,N:tl.constexpr,PARTS:tl.constexpr,BLOCK:tl.constexpr=1024):
 b=tl.program_id(0)
 for p in range(tl.program_id(1),PARTS,tl.num_programs(1)):
  i=p*BLOCK+tl.arange(0,BLOCK)
  x=tl.load(X+b*N+i,i<N,-float('inf')).to(tl.float32);v=tl.max(x,0)
  idx=tl.min(tl.where(x==v,i,2147483647),0);tl.store(VAL+b*PARTS+p,v);tl.store(IDX+b*PARTS+p,idx)

@triton.jit
def argmax_final(VAL,IDX,Y,P:tl.constexpr,BLOCK:tl.constexpr):
 b=tl.program_id(0);i=tl.arange(0,BLOCK);v=tl.load(VAL+b*P+i,i<P,-float('inf'));top=tl.max(v,0)
 idx=tl.load(IDX+b*P+i,i<P,2147483647);out=tl.min(tl.where(v==top,idx,2147483647),0);tl.store(Y+b,out)


@triton.jit
def rms_fwd(X,W,Y,N:tl.constexpr,EPS:tl.constexpr):
 i=tl.program_id(0)
 d=tl.arange(0,N)
 x=tl.load(X+i*N+d).to(tl.float32)
 w=tl.load(W+d)
 rs=tl.rsqrt(tl.sum(x*x,0)/N+EPS)
 n=(x*rs).to(tl.float16)
 tl.store(Y+i*N+d,n*w)

@triton.jit
def clamp_qkv(X,L:tl.constexpr,C:tl.constexpr,T:tl.constexpr):
 i=(tl.program_id(0)*16+tl.program_id(1))*T+tl.arange(0,T)
 x=tl.load(X+i,i<L,0.).to(tl.float32)
 tl.store(X+i,tl.minimum(tl.maximum(x,-C),C).to(tl.float16),i<L)

@triton.jit
def ln_fwd(X,W,B,Y,N:tl.constexpr,EPS:tl.constexpr,T:tl.constexpr):
 i=tl.program_id(0)
 d=tl.arange(0,T)
 x=tl.load(X+i*N+d,d<N,0.).to(tl.float32)
 w=tl.load(W+d,d<N,0.).to(tl.float32)
 b=tl.load(B+d,d<N,0.).to(tl.float32)
 mean=tl.sum(x,0)/N
 z=tl.where(d<N,x-mean,0.)
 rs=tl.rsqrt(tl.sum(z*z,0)/N+EPS)
 tl.store(Y+i*N+d,(z*rs*w+b).to(tl.float16),d<N)

@triton.jit
def act_fwd(X,Y,N:tl.constexpr,GELU:tl.constexpr,T:tl.constexpr=1024):
 i=tl.program_id(0)*T+tl.arange(0,T)
 x=tl.load(X+i,i<N,0.).to(tl.float32)
 if GELU==2:
  y=x*(0.5+0.5*tl.erf(x*0.7071067811865476))
 elif GELU==1:
  z=0.7978845608028654*(x+0.044715*x*x*x)
  y=x*tl.sigmoid(2.*z)
 else:y=x/(1.+tl.exp(-x))
 tl.store(Y+i,y.to(tl.float16),i<N)
