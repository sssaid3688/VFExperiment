"""Select a legal launch for an existing VF region. Run once per specialization, never per token."""
import math
import triton
import triton.language as tl

@triton.jit(do_not_specialize=['OFFSET','KV'])
def causal_attention(Q,K,V,O,B:tl.constexpr,S:tl.constexpr,HQ:tl.constexpr,HK:tl.constexpr,D:tl.constexpr,CAP:tl.constexpr,OFFSET,KV,BM:tl.constexpr=16,BN:tl.constexpr=64,SCALE_Q_FIRST:tl.constexpr=False):
    # The final row of this tile defines an upper bound on every visible column.
    b=tl.program_id(0)
    h=tl.program_id(1)
    block=tl.program_id(2)
    m=block*BM+tl.arange(0,BM)
    n=tl.arange(0,BN)
    d=tl.arange(0,D)
    q=tl.load(Q+((b*S+m[:,None])*HQ+h)*D+d[None,:],m[:,None]<S,0)
    if SCALE_Q_FIRST:q=(q.to(tl.float32)*(D**-0.5)).to(Q.dtype.element_ty)
    hi=h//(HQ//HK)
    mi=tl.full((BM,),-float('inf'),tl.float32)
    li=tl.zeros((BM,),tl.float32)
    stop=tl.minimum(KV,OFFSET+(block+1)*BM)
    for t in range(tl.cdiv(stop,BN)):
        cols=t*BN+n
        k=tl.load(K+((b*CAP+cols[:,None])*HK+hi)*D+d[None,:],cols[:,None]<KV,0)
        score=tl.dot(q,tl.trans(k)).to(Q.dtype.element_ty).to(tl.float32)
        if not SCALE_Q_FIRST:score=(score*(D**-0.5)).to(Q.dtype.element_ty).to(tl.float32)
        score=tl.where((cols[None,:]<KV)&(cols[None,:]<=OFFSET+m[:,None]),score,-float('inf'))
        maximum=tl.maximum(mi,tl.max(score,1))
        p=tl.exp(score-maximum[:,None])
        alpha=tl.exp(mi-maximum)
        li=li*alpha+tl.sum(p,1)
        mi=maximum
    acc=tl.zeros((BM,D),tl.float32)
    for t in range(tl.cdiv(stop,BN)):
        cols=t*BN+n
        k=tl.load(K+((b*CAP+cols[:,None])*HK+hi)*D+d[None,:],cols[:,None]<KV,0)
        score=tl.dot(q,tl.trans(k)).to(Q.dtype.element_ty).to(tl.float32)
        if not SCALE_Q_FIRST:score=(score*(D**-0.5)).to(Q.dtype.element_ty).to(tl.float32)
        score=tl.where((cols[None,:]<KV)&(cols[None,:]<=OFFSET+m[:,None]),score,-float('inf'))
        probability=tl.exp(score-mi[:,None])/li[:,None]
        v=tl.load(V+((b*CAP+cols[:,None])*HK+hi)*D+d[None,:],cols[:,None]<KV,0)
        acc=tl.dot(probability.to(v.dtype),v,acc)
    tl.store(O+((b*S+m[:,None])*HQ+h)*D+d[None,:],acc.to(O.dtype.element_ty),m[:,None]<S)

@triton.jit(do_not_specialize=['OFFSET','KV'])
def grouped_decode(Q,K,V,O,B:tl.constexpr,S:tl.constexpr,HQ:tl.constexpr,HK:tl.constexpr,D:tl.constexpr,CAP:tl.constexpr,OFFSET,KV,BM:tl.constexpr=16,BN:tl.constexpr=64,SCALE_Q_FIRST:tl.constexpr=False):
    # Row j is query head j in a group with the same K/V head, for one token.
    b=tl.program_id(0)
    hi=tl.program_id(1)
    group:tl.constexpr=HQ//HK
    row=tl.program_id(2)*BM+tl.arange(0,BM)
    head=hi*group+row
    n=tl.arange(0,BN)
    d=tl.arange(0,D)
    q=tl.load(Q+(b*HQ+head[:,None])*D+d[None,:],row[:,None]<group,0)
    if SCALE_Q_FIRST:q=(q.to(tl.float32)*(D**-0.5)).to(Q.dtype.element_ty)
    mi=tl.full((BM,),-float('inf'),tl.float32)
    li=tl.zeros((BM,),tl.float32)
    stop=tl.minimum(KV,OFFSET+1)
    for t in range(tl.cdiv(stop,BN)):
        cols=t*BN+n
        k=tl.load(K+((b*CAP+cols[:,None])*HK+hi)*D+d[None,:],cols[:,None]<stop,0)
        score=tl.dot(q,tl.trans(k)).to(Q.dtype.element_ty).to(tl.float32)
        if not SCALE_Q_FIRST:score=(score*(D**-0.5)).to(Q.dtype.element_ty).to(tl.float32)
        score=tl.where(cols[None,:]<stop,score,-float('inf'))
        maximum=tl.maximum(mi,tl.max(score,1))
        p=tl.exp(score-maximum[:,None])
        alpha=tl.exp(mi-maximum)
        li=li*alpha+tl.sum(p,1)
        mi=maximum
    acc=tl.zeros((BM,D),tl.float32)
    for t in range(tl.cdiv(stop,BN)):
        cols=t*BN+n
        k=tl.load(K+((b*CAP+cols[:,None])*HK+hi)*D+d[None,:],cols[:,None]<stop,0)
        score=tl.dot(q,tl.trans(k)).to(Q.dtype.element_ty).to(tl.float32)
        if not SCALE_Q_FIRST:score=(score*(D**-0.5)).to(Q.dtype.element_ty).to(tl.float32)
        score=tl.where(cols[None,:]<stop,score,-float('inf'))
        probability=tl.exp(score-mi[:,None])/li[:,None]
        v=tl.load(V+((b*CAP+cols[:,None])*HK+hi)*D+d[None,:],cols[:,None]<stop,0)
        acc=tl.dot(probability.to(v.dtype),v,acc)
    tl.store(O+(b*HQ+head[:,None])*D+d[None,:],acc.to(O.dtype.element_ty),row[:,None]<group)

def service(tasks,tile_work,tile_count,parallelism,total_work=None):
    # Bound from the slowest program and aggregate capacity, with a wave-rounding term.
    waves=math.ceil(tasks/parallelism)
    per_wave=tile_count*tile_work
    aggregate=per_wave*tasks if total_work is None else total_work
    return max(per_wave,aggregate/parallelism)+0.35*per_wave*(waves-tasks/parallelism)

def attn_plans(b,s,hq,hk,d,cap,allowed):
    assert hq%hk==0
    menu=[]
    def candidate(tag,bm,packed=False,prune=False):
        blocks=math.ceil((hq//hk if packed else s)/bm)
        tasks=b*(hk if packed else hq)*blocks
        tiles=math.ceil((cap if s==1 else s)/64)
        repeats=sum(math.ceil(min(s,(i+1)*bm)/64)for i in range(blocks)) if prune else tiles*blocks
        # Two QK loads and one PV load. Preserve width 64, reduction tree and normalization order.
        cube=3*bm*64*d/4096
        ub=(3*64*d*2+bm*64*4*8+bm*d*4)/256
        vector=2*bm*(9+3*math.ceil(64/64))
        per=max(cube,ub,vector)+125
        load=tasks*repeats/blocks*per
        latency=service(tasks,per,tiles,28,load)
        menu.append(dict(tag=tag,bm=bm,tiles=tiles,tasks=tasks,serial=per*tiles,work=load,cost=latency))
    candidate('staged',16)
    if s==1 and 'group' in allowed:candidate('group',16,packed=True)
    if s>1 and 'causal' in allowed:candidate('causal',16,prune=True)
    if s>1 and 'causal32' in allowed:candidate('causal32',32,prune=True)
    return menu

def select(fn,grid,args,context):
    name=fn.__name__
    sch=context['schedule']
    allowed=sch.get('menu',['group','causal'])
    def record(g,t,tag,ev,k=fn):
        return dict(fn=k,grid=tuple(g),args=tuple(t),tag=tag,evidence=ev)
    if name=='attention_kernel':
        b,s,hq,hk,d,cap=args[4:10]
        if args[12:15]!=(16,64,False) or d not in (64,128):return
        menu=attn_plans(b,s,hq,hk,d,cap,allowed)
        plan=min(menu,key=lambda q:q['cost'])
        tag=plan['tag']; bm=plan['bm']
        evidence=dict(menu=menu,criterion='predicted critical wave time',columns=64)
        if tag=='group':
            assert s==1
            return record((b,hk,math.ceil((hq//hk)/bm)),args,tag,evidence,grouped_decode)
        if tag.startswith('causal'):
            return record((b,hq,math.ceil(s/bm)),(*args[:12],bm,*args[13:]),tag,evidence,causal_attention)
        return record(grid,args,'staged',evidence)
    if name in ('vector_kernel','act_fwd') and 'vector' in allowed:
        flat=name=='act_fwd'
        cols=args[2] if flat else args[4]
        rows=1 if flat else args[3]//cols
        # After a VEC UB alignment exception, only the original row tile is admitted
        # for short row grids. Activation kernels use a separate flat index space.
        if not flat and rows < 56 and 'guard-short-row' in allowed:
            return None
        # Retain original tail handling when the original pointwise width does not divide the row.
        if not flat and cols % args[-1] and 'guard-row-tail' in allowed:
            return None
        widths=sorted({args[-1],256,512,1024,2048,4096})
        choices=[]
        for t in widths:
            tasks=rows*math.ceil(cols/t)
            service_time=service(tasks,80+(t//64)*(12 if flat else 4),1,56)
            choices.append(dict(tile=t,cost=service_time))
        t=min(choices,key=lambda q:q['cost'])['tile']
        g=(math.ceil(cols/t),) if flat else (rows,math.ceil(cols/t))
        return record(g,(*args[:-1],t),'vector',dict(menu=choices))
    return None
