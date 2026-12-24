"""Official FlagGems scalar functions and official generated direct JIT leaves."""
from a5_adapter_common import context,result,quant_ref,shape_plan,_module
OPS=('sigmoid','relu')

def build_case(op,dtype,index,device='npu:0'):
    if op not in OPS:raise ValueError(op)
    torch,triton,dt,shape,gen,cores,options=context(op,dtype,index,device)
    M,N=shape;x=torch.randn((M,N),generator=gen,dtype=torch.float32).to(dt);xd=x.to(device)
    output=torch.empty_like(xd);xf=x.double();ref=torch.sigmoid(xf) if op=='sigmoid' else torch.where(xf>0,xf,0.)
    kernel=getattr(_module(op),op+'_forward_kernel_rank_1');n=M*N;grid=(triton.cdiv(n,512),1,1)
    def fn():kernel[grid](xd,output,1,1,n,n,1,tile_size=512,one_tile_per_cta=True,**options)
    rt,at={'fp32':(2e-5,2e-6),'fp16':(.002,.002),'fp8_e4m3fn':(.125,2**-9),'fp8_e5m2':(.25,2**-16)}[dtype]
    if op=='relu':rt=at=0.
    contract={'compile_options':options,'formula':'sigmoid(x)' if op=='sigmoid' else 'where(x>0,x,0)',
       'source_transform':'Exact upstream scalar AST, original official KernelGenerator.codegen_1d_tile output. No handwritten math/load/store replacement.',
       'launch':{'grid':grid,'tile_size':512,'rank':1,'one_tile_per_cta':True},
       'baseline':'Official1D generator chosen explicitly; Ascend3.2 defaultND codegen differs. Untuned portable study baseline, no950PR-specific claim.',
       'arithmetic':'Sigmoid explicitly FP32 exp2 via exact Ascend cann.libdevice shim; ReLU load/compare/select/store in original storage dtype.',
       'input_distribution':'Exactly B200 basic_ops seeded CPU FP32 randn then requested dtype.',
       'fp8_policy':'Actual FP8 input/output and CPU final quantized FP64 reference; no FP16 substitution.',
       'source_constraints':'Contiguous flattened finite inputs only; no NaN/negative-zero special-value claims.',
       'VF_eligibility':'AIV candidate; effective compile and VF trigger unverified.'}
    return result(op,dtype,index,shape,{'x':x},{'x':xd},{'output':output},{'output':quant_ref(ref,dt)},fn,
                  2*n*x.element_size(),0,contract,[op],rt,at,math_refs={'output':ref})
