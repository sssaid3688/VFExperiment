"""Same source-derived launch rules for A/B/V, bound to accepted raw records."""
import json
from protocol import ROOT,PROFILES
COMPILE_KEYS=set(next(iter(PROFILES.values())))

def clean_launches(launches):
    return [dict(kernel=x['kernel'],options={k:v for k,v in x['options'].items() if k not in COMPILE_KEYS},
                 **({'grid':list(x['grid'])} if x.get('grid') is not None else {})) for x in launches]

def ln_rows(n):
    return (16 if n<=128 else 18 if n<=256 else 12 if n<1024 else 8 if n<2048 else 4) if n<=2048 else 2

def affine(m,n,cores):
    policy=json.loads((ROOT/'launch_policy.json').read_text())
    if str(n) in policy['selected']:
        rows,cols=policy['selected'][str(n)]['rows'],policy['selected'][str(n)]['cols']
        basis='exact accepted common policy'
    else:
        # Preregistered capacity envelope, no new-shape timing information.
        upper=min(int(x) for x in policy['selected'] if int(x)>=n)
        rows=policy['selected'][str(upper)]['rows'];cols=min(n,policy['selected'][str(upper)]['cols'])
        basis='holdout uses next wider accepted capacity row bound; cols=min(N,bound)'
    return dict(BLOCK_SIZE_M=rows,BLOCK_SIZE_N=cols,grid=[max(1,min(cores,(m+rows-1)//rows))],basis=basis)

def override(op,m,n,cores,kernel,kw):
    values={}
    if op=='rmsnorm_affine':
        assert kernel=='_rmsnorm_fwd_kernel';p=affine(m,n,cores)
        values={k:(tuple(v) if k=='grid' else v) for k,v in p.items() if k!='basis'}
    elif op=='layernorm':values={'BLOCK_SIZE_M':min(m,ln_rows(n))}
    elif op in ['gelu_tanh','swiglu','relu','sum_reduce']:
        if 'BLOCK_SIZE_M' in kw:values['BLOCK_SIZE_M']=1
        if 'BLOCK_SIZE_N' in kw and kernel!='_layernorm_fwd_single_pass_kernel':values['BLOCK_SIZE_N']=min(n,1024)
        if 'BLOCK_SIZE_N_PASS1' in kw:values['BLOCK_SIZE_N_PASS1']=min(n,1024)
    elif op!='embedding':raise AssertionError(('UNDECLARED_EXTENSION',op))
    return values

def historical(op,m,n):
    return json.loads((ROOT/'baseline_registry.json').read_text())['cases'].get(f'{op}/{m}/{n}')

def verify_record(r):
    op=r['operator'];m,n=r['shape'];record=historical(op,m,n)
    actual=clean_launches(r['launches'])
    assert actual and all(x.get('grid') for x in actual), 'ACTUAL_GRID_NOT_CAPTURED'
    if record:
        assert r['input_sha256']==record['input_sha256'], 'HISTORICAL_INPUT_CHANGED'
        expected=record['launches'];assert len(actual)==len(expected)
        for a,e in zip(actual,expected):
            assert a['kernel']==e['kernel'] and a['options']==e['options'], ('HISTORICAL_LAUNCH_CHANGED',a,e)
            if 'grid' in e:assert a['grid']==e['grid'], 'HISTORICAL_GRID_CHANGED'
        r['historical_binding']=dict(path=record['path'],sha256=record['sha256'],input_identical=True,
                                    options_identical=True,grid_basis='Actual when recorded; otherwise unchanged frozen wrapper grid source')
    r['launch_policy']=dict(operator=op,shape=[m,n],launches=actual)
    return r
