"""Mojo A5 forward-only leaves aligned to frozen B200 norm/rotation inputs."""
import hashlib
from a5_adapter_common import context,result,shape_plan,_module
OPS=('residual_rmsnorm','residual_layernorm','rope','group_rmsnorm','mrope')

def build_case(op,dtype,index,device='npu:0'):
    if op not in OPS:raise ValueError(op)
    if op=='group_rmsnorm':
        raise NotImplementedError('Strict all-output cohort requires B200 rstd output, absent in this original Mojo group leaf. Retained as separate y-only source candidate, no device execution authorized by this module.')
    torch,triton,dt,shape,gen,cores,options=context(op,dtype,index,device)
    cpu={};dev={};outputs={};refs={};tol={};extra=0;keys=[op]
    rt,at={'fp32':(2e-5,2e-6),'fp16':(2e-3,2e-3),
           'fp8_e4m3fn':(.063,2**-10),'fp8_e5m2':(.126,2**-17)}[dtype]
    def rand(name,dims):
        value=(torch.randn(dims,generator=gen,dtype=torch.float32)*.5).to(dt)
        cpu[name]=value;return value
    contract={'compile_options':options,'input_distribution':'Exactly B200 norm_rope_ops: seeded CPU FP32 randn*.5 then requested storage dtype.',
              'precision_policy':'Independent FP64 reference on actual rounded inputs; no device/harness FP16 substitution.',
              'VF_eligibility':'AIV candidate, effective mode and noinline still require compiler/device validation.'}
    if op.startswith('residual_'):
        M,D=shape;x=rand('x',(M,D));r=rand('residual',(M,D));w=rand('weight',(D,))
        if op=='residual_layernorm':bias=rand('bias',(D,))
        dev={k:v.to(device) for k,v in cpu.items()};xd,rd,wd=dev['x'],dev['residual'],dev['weight']
        y=torch.empty((M,D),device=device,dtype=dt);s=torch.empty_like(y);rstd=torch.empty(M,device=device,dtype=torch.float32)
        outputs={'normalized':y,'rounded_residual':s,'rstd':rstd}
        summed=(x.double()+r.double()).to(dt).double();refs['rounded_residual']=summed
        tol['rounded_residual']={'rtol':0.,'atol':0.};tol['rstd']={'rtol':2e-5,'atol':2e-6}
        if op=='residual_rmsnorm':
            kernel=_module(op)._fused_add_rmsnorm_fwd_single_pass_kernel
            bm=4 if D>=2048 else (8 if D>=1024 else (16 if D>=512 else ((4 if M<=32 else 32) if D<=128 else (16 if D<=256 else 8))))
            grid=(max(1,min(cores,triton.cdiv(M,bm))),);bn=D
            refs['rstd']=torch.rsqrt(summed.square().mean(-1)+1e-6)
            refs['normalized']=summed*refs['rstd'][:,None]*w.double()
            def fn():
                kernel[grid](y,D,s,D,xd,D,rd,D,wd,rstd,1,M,D,1e-6,0.,casting_mode=1,
                             STORE_S=True,STORE_RSTD=True,DROP_COLS_MASK=True,DROP_ROWS_MASK=M%bm==0,
                             BLOCK_SIZE_N=bn,BLOCK_SIZE_M=bm,**options)
            useful=(4*M*D+D)*x.element_size();extra=4*M
            contract.update(formula='s=round_input_dtype(x+residual); y=s*rsqrt(mean(s*s)+1e-6)*weight',
                            mode='Explicit GEMMA=1, offset0. Does not silently use A5 public wrapper llama default.',
                            scope_difference='One original A5 fused forward versus B200 add+norm two-kernel composition; both return rounded residual and normalized result, helpers/stats disclosed.')
        else:
            kernel=_module(op)._fused_add_layernorm_fwd_kernel
            table={128:24,256:18,512:10,1024:8,2048:4,16384:1}
            bm=next(v for n,v in sorted(table.items()) if D<=n);bn=D;grid=(max(1,min(cores,triton.cdiv(M,bm))),)
            mean=torch.empty_like(rstd);outputs['mean']=mean;bd=dev['bias']
            refs['mean']=summed.mean(-1);center=summed-refs['mean'][:,None]
            refs['rstd']=torch.rsqrt(center.square().mean(-1)+1e-6)
            refs['normalized']=center*refs['rstd'][:,None]*w.double()+bias.double()
            tol['mean']={'rtol':2e-5,'atol':2e-6}
            def fn():kernel[grid](y,D,s,D,xd,D,rd,D,wd,bd,mean,1,rstd,1,M,D,1e-6,BLOCK_SIZE_N=bn,BLOCK_SIZE_M=bm,**options)
            useful=(4*M*D+2*D)*x.element_size();extra=M*D*x.element_size()+8*M
            contract.update(formula='s=round_input_dtype(x+residual); y=LN(s,weight,bias,eps1e-6)',
                            variance_caveat='A5 E[s²]-E[s]² versus B200 centered-squareFP32; fixed independentFP64 reference, no bitwise-equivalence claim.',
                            byte_policy='Required rounded residual output counted useful; additional S read and mean/rstd writes counted separately.')
        contract['launch']={'BLOCK_SIZE_M':bm,'BLOCK_SIZE_N':bn,'grid':grid}
    elif op=='group_rmsnorm':
        T,G,D=shape;x=rand('x',(T,G,D));w=rand('weight',(G,D));cpu['head_to_group']=torch.arange(G,dtype=torch.int32)
        dev={k:v.to(device) for k,v in cpu.items()};xd,wd,mapping=dev['x'],dev['weight'],dev['head_to_group']
        y=torch.empty_like(xd);outputs={'normalized':y};xf=x.double()
        refs['normalized']=xf*torch.rsqrt(xf.square().mean(-1,keepdim=True)+1e-6)*w.double()[None,:,:]
        kernel=_module(op)._group_rmsnorm_interleaved_kernel;grid=(max(1,min(cores,T*G)),)
        def fn():kernel[grid](xd,y,wd,mapping,D,D,D,T*G,D,G,1e-6,G=G,BLOCK_SIZE_M=1,BLOCK_SIZE_N=D,**options)
        useful=(2*T*G*D+G*D)*x.element_size()+4*G;extra=0
        contract.update(formula='Independent last-dim RMS for each head, weight[group,d] selected in kernel.',
                        grouping='Exactly frozen B200 valid subset: G2..4, one head per group, D<=1536; input[T,G,D].',
                        output_scope='A5 original group kernel returns normalized groups only. B200 additionally writes rstd helper stats; this difference is disclosed, not emulated with extra unrelated kernels.',
                        metadata='Head-to-group arange[G] is auxiliary int32 input, not a new random draw or pre-normalization.',
                        launch={'grid':grid,'BLOCK_SIZE_M':1,'BLOCK_SIZE_N':D})
    else:
        B,S,HQ,HK,D=shape;q=rand('q',(B,S,HQ,D));k=rand('k',(B,S,HK,D));half=D//2
        inv=1./(10000.**(torch.arange(0,D,2,dtype=torch.float64)/D));pos=torch.arange(B*S,dtype=torch.float64).view(B,S)
        angle=pos[...,None]*inv[None,None,:] if op=='rope' else torch.stack([pos,pos*1.5+.25,pos*.75+.5])[...,None]*inv[None,None,None,:]
        cos=torch.cat([angle.cos(),angle.cos()],-1).float();sin=torch.cat([angle.sin(),angle.sin()],-1).float()
        if op=='mrope':cos=cos.to(dt);sin=sin.to(dt)
        canonical_hashes={'cos':hashlib.sha256(cos.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest(),
                          'sin':hashlib.sha256(sin.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()}
        if op=='rope':
            cpu.update(cos=cos,sin=sin);cc=cos.double()[...,:half];ss=sin.double()[...,:half]
        else:
            cpu.update(cos=cos[...,:half].contiguous().view(3,B*S,half),sin=sin[...,:half].contiguous().view(3,B*S,half))
            nt,nh=D//6,D//6;sections=[nt,nh,half-nt-nh]
            c,sn=cos.double(),sin.double()
            cc=torch.cat([c[0,...,:nt],c[1,...,nt:nt+nh],c[2,...,nt+nh:half]],-1)
            ss=torch.cat([sn[0,...,:nt],sn[1,...,nt:nt+nh],sn[2,...,nt+nh:half]],-1)
        dev={name:value.to(device) for name,value in cpu.items()};qd,kd,cd,sd=dev['q'],dev['k'],dev['cos'],dev['sin']
        qo=torch.empty_like(qd);ko=torch.empty_like(kd);outputs={'q_rotated':qo,'k_rotated':ko}
        for name,value in [('q_rotated',q),('k_rotated',k)]:
            left,right=value.double()[...,:half],value.double()[...,half:];c4,s4=cc[:,:,None,:],ss[:,:,None,:]
            refs[name]=torch.cat([left*c4-right*s4,right*c4+left*s4],-1)
        cache_bytes=B*S*D*cos.element_size();useful=2*(q.numel()+k.numel())*q.element_size()+cache_bytes
        if op=='rope':
            kernel=_module(op)._rope_kernel;grid=(max(1,min(cores,B*S)),)
            def fn():
                kernel[grid](qd,S*HQ*D,HQ*D,kd,S*HK*D,HK*D,qo,ko,cd,S*D,D,sd,S*D,D,
                             S,B,HQ,HK,D,0,D,half,TOKEN_BLOCK_SIZE=1,ALIGNED=True,INVERSE=False,
                             CACHE_HALVES_REPEATED=True,CAST_CACHE_TO_FP32=False,**options)
            contract.update(formula='NeoX half-split Q/K RoPE, full head, auxiliary FP32 duplicated caches.',
                            arithmetic='Q/K cast to FP32 cache dtype inside original kernel. Matches A5 public infer keep_cos_sin_dtype=True.',
                            scope_difference='A5 original noninplace leaf needs no restoration copies; B200 original inplace leaf includes two timed copies.')
        else:
            kernel=_module(op)._triton_mrope_kernel;copy=_module('copy')._alias_copy_kernel;keys.append('copy')
            nq,nk=q.numel(),k.numel();qgrid,kgrid=(triton.cdiv(nq,1024),),(triton.cdiv(nk,1024),)
            phq,phk,pd=map(triton.next_power_of_2,(HQ,HK,D));grid=(B*S,)
            def fn():
                copy[qgrid](qd,qo,nq,BLOCK_SIZE=1024,**options)
                copy[kgrid](kd,ko,nk,BLOCK_SIZE=1024,**options)
                kernel[grid](qo,ko,cd,sd,B*S,HQ,HK,D,D,phq,phk,pd,nt,nh,sections[2],False,**options)
            extra=2*(nq+nk)*q.element_size()+2*cache_bytes
            contract.update(formula='Three-axis section cache selection then NeoX Q/K rotation; no preselected GPU cache.',
                            cache_dtype='Same requested storage dtype as Q/K, matching corrected B200 mRoPE contract.',
                            cache_layout='B200 raw[3,B,S,D] duplicated cache packed losslessly to A5[3,B*S,D/2] outside timing. CPU/device_inputs describe actual packed storage.',
                            canonical_B200_input_hashes=canonical_hashes,mrope_sections=sections,
                            byte_policy='Timed input restoration copies counted extra; A5 loads all3 cache axes before selection, so two extra logical-cache reads are included.')
        contract['launch']={'grid':grid}
    return result(op,dtype,index,shape,cpu,dev,outputs,refs,fn,useful,extra,contract,keys,rt,at,tol)
