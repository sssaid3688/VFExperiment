"""Original Ascend/general FlagGems JIT leaves, fixed explicit launch metadata."""
from a5_adapter_common import context,result,quant_ref,shape_plan,_module
OPS=('log_softmax','embedding','cumsum','groupnorm','sum_reduce','max_pool2d')

def build_case(op,dtype,index,device='npu:0'):
    if op not in OPS:raise ValueError(op)
    torch,triton,dt,shape,gen,cores,options=context(op,dtype,index,device)
    f8=dtype.startswith('fp8');cpu={};dev={};outputs={};refs={};math_refs={};extra=0;tol={}
    rt,at=(2e-5,2e-5 if op in ['cumsum','sum_reduce'] else 2e-6) if dtype=='fp32' else ((2e-3,2e-3) if dtype=='fp16' else ((.125,2**-9) if dtype=='fp8_e4m3fn' else (.25,2**-16)))
    contract={'compile_options':options,'source_provider':'Ascend-specific FlagGems v5.0.2' if op not in ['sum_reduce','max_pool2d'] else 'FlagGems shared generic Triton; no Ascend/950PR specialization proof'}
    keys=[op,'tle']
    if op=='embedding':
        T,V,H=shape
        cpu={'weight':torch.randn(V,H,generator=gen,dtype=torch.float32).to(dt),
             'indices':torch.randint(0,V,(T,),generator=gen,dtype=torch.int64)}
        dev={k:v.to(device) for k,v in cpu.items()}
        y=torch.empty((T,H),device=device,dtype=dt);idx=dev['indices'];weight=dev['weight'];block=triton.next_power_of_2(H)
        kernel=_module(op).embedding_kernel
        def fn():kernel[(T,)](y,idx,weight,H,block,**options)
        outputs={'output':y};refs={'output':cpu['weight'].double()[cpu['indices']]};math_refs=dict(refs)
        useful=8*T+2*T*H*cpu['weight'].element_size();rt=at=0.
        contract.update(formula='weight[indices], output[T,H], input table[V,H]',
                        precision='Direct requested-dtype load/store, no arithmetic cast.',launch={'grid':[T],'BLOCK_SIZE':block})
    elif op=='groupnorm':
        B,C,H,W=shape;G=C//8;HW=H*W
        cpu={'x':torch.randn(shape,generator=gen,dtype=torch.float32).to(dt),
             'weight':torch.randn(C,generator=gen,dtype=torch.float32).to(dt),
             'bias':torch.randn(C,generator=gen,dtype=torch.float32).to(dt)}
        dev={k:v.to(device) for k,v in cpu.items()};x=dev['x'];weight=dev['weight'];bias=dev['bias']
        y=torch.empty_like(x);mean=torch.empty((B,G),device=device,dtype=dt);rstd=torch.empty_like(mean)
        xf=cpu['x'].double().reshape(B,G,8,H,W);rm=xf.mean((2,3,4));center=xf-rm[:,:,None,None,None]
        rs=torch.rsqrt(center.square().mean((2,3,4))+1e-5)
        ry=(center*rs[:,:,None,None,None]).reshape(shape)*cpu['weight'].double()[None,:,None,None]+cpu['bias'].double()[None,:,None,None]
        kernel=_module(op).group_norm_kernel;block=triton.next_power_of_2(HW);sub=min(256,block)
        def fn():
            kernel[(B*G,)](x,y,weight,bias,mean,rstd,8,C,HW,G,1e-5,
                           BLOCK_GROUP_SIZE=8,BLOCK_HW_SIZE=block,BLOCK_SUB_HW_SIZE=sub,**options)
        outputs={'output':y,'mean':mean,'rstd':rstd};refs={'output':quant_ref(ry,dt),'mean':quant_ref(rm,dt),'rstd':quant_ref(rs,dt)}
        math_refs={'output':ry,'mean':rm,'rstd':rs};useful=(2*x.numel()+2*C)*x.element_size();extra=2*B*G*x.element_size()
        contract.update(formula='Affine groupnorm population variance over8*HW, groups=C/8, eps1e-5.',
                        source_helper='rsqrt resolves to triton.language.extra.cann.libdevice for installed Triton>=3.2.0, matching official Ascend vendor shim.',
                        source_algorithm='Original Ascend three-pass channel/spatial loop; no body modifications.',
                        stats='Mean/Rstd in actual input dtype, matching B200 auxiliary storage contract.',
                        launch={'BLOCK_GROUP_SIZE':8,'BLOCK_HW_SIZE':block,'BLOCK_SUB_HW_SIZE':sub})
    elif op=='max_pool2d':
        B,C,H,W=shape;raw=torch.randn(shape,generator=gen,dtype=torch.float32);raw[:,:,:2,:2]=7.
        cpu={'x':raw.to(dt)};dev={'x':cpu['x'].to(device)};x=dev['x'];OH,OW=H//2,W//2
        y=torch.empty((B,C,OH,OW),device=device,dtype=dt);indices=torch.empty((B,C,OH,OW),device=device,dtype=torch.int64)
        ref,refidx=torch.nn.functional.max_pool2d(cpu['x'].double(),2,stride=2,return_indices=True)
        kernel=_module(op).max_pool2d_forward_kernel;strides=x.stride();grid=(B*C,triton.cdiv(OH,8)*triton.cdiv(OW,8))
        def fn():kernel[grid](x,y,indices,*strides,C,H,W,OH,OW,2,2,2,2,0,0,1,1,BLOCK_H=8,BLOCK_W=8,**options)
        outputs={'output':y,'indices':indices};refs={'output':ref,'indices':refidx};math_refs=dict(refs)
        useful=x.numel()*x.element_size()+y.numel()*(y.element_size()+8);rt=at=0.;keys=[op,'limits']
        contract.update(formula='NCHW maxpool2x2 stride2, no padding/dilation, outputs plus exact int64 argmax.',
                        input_distribution='Exactly B200: seed FP32 randn, inject top-left2x2 tie7 before requested dtype cast.',
                        semantic_boundary='Finite inputs only; original kernel does not match PyTorch NaN/all-negative-infinity windows. No broadened claim.',
                        FP8_caveat='E4M3FN cannot represent original -inf initializer; actual compiler/numeric gate required.',
                        selection='Fixed8x8 tile is an original upstream autotune candidate, not retuned to test results.')
    else:
        M,N=shape;raw=torch.randn(M,N,generator=gen,dtype=torch.float32)
        if op in ['cumsum','sum_reduce']:raw=raw*.125
        cpu={'x':raw.to(dt)};dev={'x':cpu['x'].to(device)};x=dev['x'];xf=cpu['x'].double()
        y=torch.empty((M,1) if op=='sum_reduce' else (M,N),device=device,dtype=dt)
        outputs={'output':y};kernelmod=_module(op);block=triton.next_power_of_2(N)
        if op=='log_softmax':
            kernel=kernelmod.log_softmax_kernel;grid=(triton.cdiv(M,8),1)
            def fn():kernel[grid](y,x,M,N,1,BLOCK_M=8,BLOCK_N=256,**options)
            ref=xf-torch.logsumexp(xf,-1,keepdim=True)
            contract.update(formula='logsoftmax(x,dim=-1)',accumulation='Original Ascend explicitly FP32 online logsumexp.',launch={'BLOCK_M':8,'BLOCK_N':256})
        elif op=='sum_reduce':
            kernel=kernelmod.sum_dim_kernel_inner;grid=(M,1,1)
            def fn():kernel[grid](y,x,M,N,TILE_N=block,ONE_TILE_PER_CTA=True,**options)
            ref=xf.sum(-1,keepdim=True)
            contract.update(formula='sum(x,dim=-1,keepdim=True)',input_distribution='Exactly B200 all precisions: normal*.125 before CPU cast.',
                            accumulation='Original shared sum promotesFP16 toFP32; FP8 source path remains independently unverified.')
        else:
            ref=xf.cumsum(-1);grid=(M,1,1)
            if f8:
                kernel=kernelmod.scan_part_sum_abc_kernel;partial=torch.empty((M,1,1),device=device,dtype=torch.float32)
                def fn():kernel[grid](x,y,partial,N,1,1,block,**options)
                outputs['partial_sum']=partial;refs['partial_sum']=xf.sum(-1).reshape(M,1,1);math_refs['partial_sum']=refs['partial_sum']
                extra=4*M;tol['partial_sum']={'rtol':2e-5,'atol':2e-5}
            else:
                kernel=kernelmod.reduce_then_scan_root_scan_kernel_row
                def fn():kernel[grid](x,y,N,block,**options)
            contract.update(formula='Inclusive cumsum(x,dim=-1)',input_distribution='Exactly B200 all precisions: normal*.125 before CPU cast.',
                            FP8_policy='Same original alternate part-sum kernel explicitly loadsFP32, actual FP8 output, part_num1; no masked width padding for frozen power2 N.')
        refs['output']=quant_ref(ref,dt);math_refs['output']=ref
        useful=(M*N+y.numel())*x.element_size()
    return result(op,dtype,index,shape,cpu,dev,outputs,refs,fn,useful,extra,contract,keys,rt,at,tol,math_refs)
