"""A5 core forward adapters. Module/shape import is standard-library-only.

Exact upstream JIT bodies are archived alongside this file. Device allocation,
reference construction and source loading happen only inside build_case.
"""
import hashlib,importlib.util,json,sys
from functools import lru_cache
from pathlib import Path
ROOT=Path(__file__).resolve().parent
UPSTREAM=ROOT/'a5_upstream'
OPS=('silu','gelu_tanh','swiglu','rms_norm','layer_norm','softmax')
_OPTIONS={'enable_vf_fusion':False,'vf_fusion_mode':'max-parallel','vf_merge_level':0}

def shape_plan(op):
    if op not in OPS:raise ValueError(op)
    return json.loads((ROOT/'shape_plans.json').read_text())[op]

def configure_compile_options(**options):
    """Process-local study settings, frozen into each case callable."""
    allowed={'enable_vf_fusion','vf_fusion_mode','vf_merge_level'}
    if set(options)-allowed:raise ValueError('Unaudited compile options '+str(set(options)-allowed))
    if options.get('vf_fusion_mode','max-parallel') not in ('max-parallel','all-op','ub-aware-op','ub-aware-max-parallel'):
        raise ValueError('Unknown VF mode')
    _OPTIONS.update(options)

@lru_cache(None)
def _manifest():return json.loads((UPSTREAM/'manifest.json').read_text())

@lru_cache(None)
def _module(key):
    m=_manifest()[key];path=UPSTREAM/m['extracted_file']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==m['extracted_sha256']
    name='_a5_vf_exact_upstream_'+key
    spec=importlib.util.spec_from_file_location(name,path);mod=importlib.util.module_from_spec(spec)
    if key!='tle':mod.tle=_module('tle')
    if key=='max_pool2d':mod.get_dtype_min=_module('limits').get_dtype_min
    sys.modules[name]=mod;spec.loader.exec_module(mod)
    return mod

def _sources(keys):
    result=[]
    for key in keys:
        m=_manifest()[key]
        for filename,digest,role in [(m['original_file'],m['original_sha256'],'complete upstream source'),
                                     (m['extracted_file'],m['extracted_sha256'],'exact JIT function extraction')]:
            path=UPSTREAM/filename;assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
            result.append({'path':str(path),'sha256':digest,'commit':m['commit'],'upstream_commit':m['commit'],
                           'url':m['url'],'role':role,'function_AST_unchanged':True})
        if 'generator' in m:
            g=m['generator']
            for rel,digest,upstream_rel in [(g['source'],g['sha256'],g['path']),
                  (g['buffer_source'],g['buffer_sha256'],'src/flag_gems/utils/code_utils.py')]:
                path=ROOT/rel;assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
                result.append({'path':str(path),'sha256':digest,'commit':m['commit'],
                               'upstream_commit':m['commit'],'url':m['repository']+'/blob/'+m['commit']+'/'+upstream_rel,
                               'role':'unchanged official CPU generator dependency'})
    return result

def build_case(op,dtype,index,device='npu:0'):
    if op not in OPS:raise ValueError(op)
    if not 0<=index<100:raise ValueError(index)
    if str(device)!='npu:0':raise ValueError('This study is confined to A5 device0 (npu:0).')
    import torch,torch_npu,triton
    torch.npu.set_device(0)
    table={'fp32':torch.float32,'fp16':torch.float16,
           'fp8_e4m3fn':torch.float8_e4m3fn,'fp8_e5m2':torch.float8_e5m2}
    if dtype not in table:raise NotImplementedError('Requested storage dtype is outside the frozen B200 cohort: '+str(dtype))
    dt=table[dtype];M,N=shape_plan(op)[index]
    gen=torch.Generator(device='cpu').manual_seed(20261020+index)
    cpu={'x':torch.randn(M,N,generator=gen,dtype=torch.float32).to(dt)}
    if op=='swiglu':cpu['b']=torch.randn(M,N,generator=gen,dtype=torch.float32).to(dt)
    if op in ['rms_norm','layer_norm']:
        cpu['weight']=torch.randn(N,generator=gen,dtype=torch.float32).to(dt)
        if op=='layer_norm':cpu['bias']=torch.randn(N,generator=gen,dtype=torch.float32).to(dt)
    dev={k:v.to(device) for k,v in cpu.items()};x=dev['x'];y=torch.empty_like(x)
    outputs={'y':y};xf=cpu['x'].double();refs={};output_tolerances={};extra=0
    rt,at={'fp32':(2e-5,2e-6),'fp16':(2e-3,2e-3),
           'fp8_e4m3fn':(.063,.00098),'fp8_e5m2':(.126,.000008)}[dtype]
    options=dict(_OPTIONS)
    props=triton.runtime.driver.active.utils.get_device_properties('npu')
    cores=int(props['num_vectorcore']);assert cores>0
    contract={'operator':op,'shape_index':index,'seed':20261020+index,
      'input_generation':'Exactly B200 base_ops: CPU torch.randn FP32 seed20261020+index, then genuine requested dtype cast; weight follows X with same generator.',
      'reference':'Independent CPU FP64 mathematics on actual rounded CPU inputs; no host FP16 replacement.',
      'timed_scope':'Only direct original Triton JIT kernel launch into preallocated output/stat buffers.',
      'VF_eligibility':'AIV candidate only; per-mode effective compiler state and actual final IR still require proof.',
      'compile_options':options,'actual_vector_cores':cores,
      'evidence_status':'CPU source/shape audit only; no device qualification by adapter author.',
      'FP8_policy':'Genuine FP8 storage. Source math follows original kernel; compile/numeric unsupported cases must be retained, never staged through FP16.',
      '950PR_dedicated_optimization_proven':False}
    if op=='silu':
        kernel=_module('silu')._silu_fwd_flatten_kernel
        block=4096;n=M*N;grid=(max(1,min(cores,triton.cdiv(n,block))),)
        def fn():kernel[grid](x,y,n,BLOCK_SIZE=block,**options)
        refs['y']=xf/(1+torch.exp(-xf));useful=2*n*x.element_size();keys=['silu']
        contract.update(formula='x/(1+exp(-x))',arithmetic='FP32 SiLU then requested output storage.',
                        launch={'BLOCK_SIZE':block,'grid':grid},selection='4096 is an existing upstream autotune candidate, frozen for the study; not claimed optimal.')
    elif op=='gelu_tanh':
        kernel=_module('gelu_tanh')._gelu_fwd_kernel
        block=4096;n=M*N;grid=(max(1,min(cores,triton.cdiv(n,block))),)
        def fn():kernel[grid](x,y,n,BLOCK_SIZE=block,**options)
        import math
        refs['y']=.5*xf*(1+torch.tanh(math.sqrt(2/math.pi)*(xf+.044715*xf**3)))
        useful=2*n*x.element_size();keys=['gelu_tanh']
        contract.update(formula='Tanh-approximate GELU',source_arithmetic='Original Mojo equivalent sigmoid/exp expression, explicitly FP32 input; not exact-erf GELU.',launch={'BLOCK_SIZE':block,'grid':grid})
    elif op=='swiglu':
        kernel=_module('swiglu')._swiglu_fwd_kernel;bm=16;bn=min(N,2048);b=dev['b'];grid=(max(1,min(cores,triton.cdiv(M,bm))),)
        def fn():kernel[grid](x,b,None,y,N,M,N,HAS_SCALES=False,BLOCK_SIZE_N=bn,BLOCK_SIZE_M=bm,**options)
        refs['y']=xf/(1+torch.exp(-xf))*cpu['b'].double();useful=3*M*N*x.element_size();keys=['swiglu']
        contract.update(formula='silu(x)*b, no scales',source_arithmetic='Both SiLU and final multiply FP32, final requested dtype store; matches selected B200 FlagGems source contract.',launch={'BLOCK_SIZE_M':bm,'BLOCK_SIZE_N':bn,'grid':grid})
    elif op=='rms_norm':
        # This original forward-only helper retains rstd, matching the B200
        # auxiliary output contract; no backward kernel is included or counted.
        kernel=_module('rms_norm')._rmsnorm_fwd_kernel
        thresholds={128:48,256:24,512:18,1024:10,2048:8,4096:6,8192:2,10240:2,16384:1}
        bm=next(v for limit,v in sorted(thresholds.items()) if N<=limit)
        bn=N;grid=(max(1,min(cores,triton.cdiv(M,bm))),)
        outputs['rstd']=torch.empty(M,device=device,dtype=torch.float32)
        rstd=outputs['rstd'];w=dev['weight']
        refs['rstd']=torch.rsqrt(xf.square().mean(-1)+1e-6)
        refs['y']=xf*refs['rstd'][:,None]*cpu['weight'].double()
        output_tolerances['rstd']={'rtol':2e-5,'atol':2e-6}
        def fn():
            kernel[grid](y,N,x,N,w,rstd,1,M,N,1e-6,0.,casting_mode_int=1,
                         BLOCK_SIZE_N=bn,BLOCK_SIZE_M=bm,**options)
        useful=(2*M*N+N)*x.element_size();extra=4*M;keys=['rms_norm']
        contract.update(formula='x*rsqrt(mean(x*x,lastdim)+1e-6)*weight',
                        mode='GEMMA=1, offset0; FP32 variance, normalization and affine. rstd[M] FP32 checked independently.',
                        selected_source='Original forward-only _rmsnorm_fwd_kernel; additional rstd output matches B200, without backward work.',
                        launch={'grid':grid,'BLOCK_SIZE_M':bm,'BLOCK_SIZE_N':bn},
                        shape_constraint='Frozen B200 N64..8192 are multiples of64, so N equals source dtype-byte-aligned width; original heuristic M tile retained.')
    elif op=='softmax':
        kernel=_module('softmax').softmax_kernel_inner
        tile=triton.next_power_of_2(N);grid=(M,1,1)
        def fn():kernel[grid](y,x,M,N,TILE_N=tile,ONE_TILE_PER_CTA=True,**options)
        refs['y']=torch.softmax(xf,-1);useful=2*M*N*x.element_size();keys=['softmax','tle']
        contract.update(formula='softmax(x,dim=-1)',
                        source_pair='Same officialv5.0.2 softmax_kernel_inner function as B200; platform helper uses original int64 program_id.',
                        launch={'grid':grid,'TILE_N':tile,'ONE_TILE_PER_CTA':True},
                        precision_caveat='Preserves one-tile source cast to output dtype before max/subtraction. Do not claim all FP32 intermediates without compiled IR.',
                        tile_pairing='B200v5.0.2 NVIDIA heuristic uses nextpow2(N) and one-tile for N<=32768; this cohort N<=8192 matches that source branch.',
                        FP8_padding_caveat='Original masked-load -inf may be unrepresentable in E4M3FN; leave actual compiler/numeric failure explicit.')
    else:
        mod=_module('layer_norm');w=dev['weight'];b=dev['bias']
        outputs['mean']=torch.empty(M,device=device,dtype=torch.float32);outputs['rstd']=torch.empty(M,device=device,dtype=torch.float32)
        mean,rstd=outputs['mean'],outputs['rstd'];refs['mean']=xf.mean(-1);center=xf-refs['mean'][:,None]
        refs['rstd']=torch.rsqrt(center.square().mean(-1)+1e-6)
        refs['y']=center*refs['rstd'][:,None]*cpu['weight'].double()+cpu['bias'].double()
        output_tolerances.update(mean={'rtol':2e-5,'atol':2e-6},rstd={'rtol':2e-5,'atol':2e-6})
        if N<=2048:
            bm=16 if N<=128 else (18 if N<=256 else (12 if N<1024 else (8 if N<2048 else 4)))
            bn=triton.next_power_of_2(N);kernel=mod._layernorm_fwd_single_pass_kernel
            grid=(max(1,min(cores,triton.cdiv(M,bm))),)
            def fn():
                kernel[grid](x,y,w,b,mean,rstd,N,N,M,N,1e-6,DROP_COLS_MASK=N%bn==0,
                             DROP_ROWS_MASK=False,STORE_STATS=True,BLOCK_SIZE_N=bn,BLOCK_SIZE_M=bm,**options)
            launch={'BLOCK_SIZE_M':bm,'BLOCK_SIZE_N':bn}
        else:
            bm=2;bn=2048;pass1=8192;kernel=mod._layernorm_fwd_kernel
            grid=(max(1,min(cores,triton.cdiv(M,bm))),)
            dropcols=N%bn==0 and N%pass1==0
            def fn():
                kernel[grid](x,y,w,b,mean,rstd,N,N,M,N,1e-6,DROP_COLS_MASK=dropcols,
                             DROP_ROWS_MASK=M%bm==0,STORE_STATS=True,BLOCK_SIZE_N=bn,
                             BLOCK_SIZE_N_PASS1=pass1,BLOCK_SIZE_M=bm,**options)
            launch={'BLOCK_SIZE_M':bm,'BLOCK_SIZE_N':bn,'BLOCK_SIZE_N_PASS1':pass1,'DROP_COLS_MASK':dropcols}
        useful=(2*M*N+2*N)*x.element_size();extra=8*M;keys=['layer_norm']
        contract.update(formula='Affine LayerNorm eps1e-6, population variance.',
                        variance_caveat='Original A5 E[x²]-E[x]² with clamp0 differs in FP32 rounding from B200 centered-square variance. Independent FP64 reference and fixed tolerances unchanged.',
                        mask_safety='Wide-row DROP_COLS_MASK requires divisibility by BOTH output and pass1 widths; source wrapper checks only output width, so adapter conservatively retains masks at N4096.',launch=launch)
    return {'fn':fn,'outputs':outputs,'refs':refs,'cpu_inputs':cpu,'device_inputs':dev,
            'useful_bytes':useful,'additional_bytes':extra,'shape':[M,N],
            'contract':contract,'sources':_sources(keys),'rtol':rt,'atol':at,
            'output_tolerances':output_tolerances}
