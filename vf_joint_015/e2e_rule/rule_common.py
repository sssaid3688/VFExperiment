"""Read-only admission and binding policy for the VF015 follow-up. Pure Python."""
from pathlib import Path,PurePosixPath
import hashlib,json,math,statistics as st,collections,os
D=Path(__file__).resolve().parent
if not __debug__:raise RuntimeError('Assertions must be enabled')
sha=lambda b:hashlib.sha256(b).hexdigest()
def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):h.update(block)
    return h.hexdigest()
read=lambda p:json.loads(Path(p).read_bytes())
norm=lambda x:json.loads(json.dumps(x,allow_nan=False))
PIN_FILE=Path(os.environ.get('VF015_RULE_PINS',D/'pins.json')).resolve()
PIN_HASH=sha(PIN_FILE.read_bytes().replace(b'\r\n',b'\n'))
if PIN_FILE==D/'pins.json':
    assert PIN_HASH=='5be62b6684faf72ede1af0957c9bb7bb495b657aeb7277e6aec400f5b1dbe878'
else:
    assert PIN_FILE.name.endswith('_'+PIN_HASH+'.json'),'unverified pin manifest'
PINS=read(PIN_FILE)
assert len(PINS['ready'])==18 and len(PINS['schedule']['models'])==6
def file_under(root,k):
    path=PurePosixPath(k)
    assert not path.is_absolute() and '..' not in path.parts
    p=(root/k).resolve(strict=True)
    assert root.resolve() in p.parents and p.is_file()
    return p
def filesystem(root):
    return lambda k:file_under(root,k).read_bytes()
def pointer(get,k):
    ptr=json.loads(get(k));data=get(ptr['file'])
    assert sha(data)==ptr['sha256'],k
    return ptr,json.loads(data)
def original_qualification(get,model):
    point,q=pointer(get,f'qualification/{model}/pass.json')
    assert q['status']=='PASS' and q['model']==model and q['device']==1
    assert q['source']==PINS['source'] and q['checked']==PINS['metadata'][model]
    assert q['roles']=={'A':'reference','B':'selected'} and q['arms']['A']==q['arms']['B']
    assert len(q['windows'])==32
    for p in 'AB':
        full=kv=0.
        for i,w in enumerate(q['windows']):
            a=w['arms'][p]
            assert w['window']==i and len(a['full'])==16 and len(a['decode'])==12
            for x in a['full']+a['decode']:
                assert x['pass_gate']and 0<=x['relative']<=.01 and x['cosine']>=.999
            full+=a['nll']-w['expected_nll'];kv+=a['sample_nll']-w['sample_expected']
        for k,n in [('ppl_ratio',full/16352),('kv_ratio',kv/384)]:
            assert math.isclose(math.exp(n),q['quality'][p][k])and abs(math.exp(n)-1)<=.01
    return point,q
def original_request(get,tag,qualification):
    raw=get(f'build/{tag}/ready.json')
    assert sha(raw)==PINS['ready'][tag]
    build=json.loads(raw);q=build['case']
    point,r=pointer(get,'results/'+tag+'.json')
    assert r['status']=='PASS' and r['case']==q and r['device']==1
    assert r['qualification']==qualification and r['input_sha']==PINS['inputs'][tag]
    assert r['source']==build['source']==PINS['source'] and r['build_sha']==sha(raw)
    assert r['roles']==build['roles']=={'A':'reference','B':'selected'}
    assert [v['order'] for v in r['rounds']]==q['pairs']and collections.Counter(q['pairs'])=={'AB':5,'BA':5}
    first=r['rounds'][0]['A']['ids'];assert len(first)==q['b']and all(len(row)==q['g']for row in first)
    total=build['arms']['A']['cut']*q['g']
    assert sum(r['calls'].values())==total
    for p in 'AB':
        for stage in ('prefill','decode'):
            v=r['accuracy'][p][stage]
            assert v['pass_gate']and 0<=v['relative']<=.01 and v['cosine']>=.999
        assert len(r['warmup'][p])==3
    for pair in r['rounds']:
        assert pair['equal']and pair['A']['ids']==pair['B']['ids']==first
        for p in 'AB':
            y=pair[p]
            assert y['calls']==total and y['start_ns']<y['pre_ns']<=y['first_ns']<y['end_ns']
            assert math.isclose(y['total'],(y['end_ns']-y['start_ns'])/1e6)
    assert math.isclose(r['metrics']['total'],st.median(v['A']['total']/v['B']['total']for v in r['rounds']))
    return point,r,build
def admit(get,model=None):
    if model is not None:assert model in PINS['schedule']['models']
    models=[model]if model else PINS['schedule']['models'];details={'qualification':{},'results':{}}
    for m in models:details['qualification'][m]=original_qualification(get,m)[0]
    for t in PINS['ready']:
        if t.split('_')[0]not in models:continue
        details['results'][t]=original_request(get,t,details['qualification'][t.split('_')[0]])[0]
    assert len(details['results'])==3*len(models)
    return details
def select_arm(logical,reference,selected):
    # The decision only uses the logical operation, query length and head counts.
    def same_request(a,b):
        # Live Engine.launch stores grid tuples in the physical trace and lists in the logical trace.
        return tuple(a['grid'])==tuple(b['grid'])and all(a[k]==b[k]for k in ('kernel','args','params'))
    assert same_request(reference,logical)
    op=logical['kernel'];args=logical['args']
    if op!='attention_kernel':
        if op not in ('vector_kernel','act_fwd'):
            assert same_request(selected,logical)
        return 'A'
    b,s,hq,hk,d,cap,off,kv,bm,bn,pre=args[4:]
    assert hq%hk==0 and bm==16 and bn==64 and not pre and off+s==kv
    if s>1:
        assert selected['kernel']=='causal_attention' and off==0 and tuple(selected['grid'])==(b,hq,math.ceil(s/bm))
        arm='B'
    elif hq>hk:
        assert selected['kernel']=='grouped_decode' and tuple(selected['grid'])==(b,hk,math.ceil(hq/hk/bm))
        arm='B'
    else:
        assert hq==hk and same_request(selected,logical)
        arm='A'
    assert selected['args']==args and selected['params']==logical['params']
    return arm
def derive(logical,a,b,proof,cut,g):
    assert len(logical)==len(a)==len(b)==2*cut
    counts=collections.Counter();mismatch=collections.Counter()
    result=[];sources=[]
    for i,(x,l,r) in enumerate(zip(logical,a,b)):
        src=select_arm(x,l,r); chosen=l if src=='A'else r
        n=1 if i<cut else g-1;name=x['kernel']
        counts[src]+=n;result.append(chosen);sources.append(src)
        if name=='attention_kernel':
            assert (i<cut)==(x['args'][5]>1)
            assert all(chosen[k]==r[k]for k in ['grid','args','kernel','params'])
            assert proof[src][chosen['binary']]['text']==proof['B'][r['binary']]['text']
        changed=proof[src][chosen['binary']]['text']!=proof['B'][r['binary']]['text']
        route=any(chosen[k]!=r[k]for k in ('grid','args','kernel','params'))
        if changed or route:
            assert name in ('vector_kernel','act_fwd'),(name,'unexpected non-vector contrast')
            mismatch[name]+=n
    return result,sources,dict(counts),dict(mismatch)
class CheckedCache(dict):
    """Preflight only. Fail before any candidate can enter the JIT path."""
    def __contains__(self,key):
        if not super().__contains__(key):raise KeyError('unseen launch requested in splice preflight')
        return True
def compose(arms):
    a,b=arms['A'],arms['B']
    assert a.fast.keys()==b.fast.keys()
    out=CheckedCache();bindings=[]
    for key in a.fast:
        fa,fb=a.fast[key],b.fast[key]
        assert fa[1]==fb[1] and key[0].__name__==fa[3]['kernel']
        assert tuple(key[1])==tuple(fa[3]['grid'])and not key[2]
        # Each fast entry contains a compiled object and grid-bound callable; argument values are supplied anew.
        src=select_arm(fa[3],fa[3],fb[3])
        for binding in (fa,fb):
            obj,idx,launch,entry=binding
            assert callable(launch) and sha(obj.kernel)==entry['binary']
            assert tuple(idx)==tuple(key[0].non_constexpr_indices)
        out[key]=arms[src].fast[key]
        bindings.append(dict(logical=key[0].__name__,logical_grid=list(key[1]),source=src,live=list(fa[1]),
            reference=fa[3],selected=fb[3],rule=out[key][3]))
    return out,bindings
