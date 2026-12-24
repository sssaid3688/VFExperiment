"""Independently reconcile the R/C full-window and cache reference validation."""
import sys,tarfile,json,csv,hashlib,math
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'e2e_results'))
from audit15 import window_statistics
from selection import digest,replay,raw_text
from archive15 import Evidence,COMPILER,sha_file,dump
from width_policy import choose
def audit(p,complete=True):
    assert __debug__
    h=sha_file(p);assert Path(str(p)+'.sha256').read_text('utf8').split()[0]==h
    files={}
    with tarfile.open(p,'r|gz')as z:
        for t in z:
            assert t.name not in files and (t.isfile()or t.islnk())
            files[t.name]=files[t.linkname] if t.islnk()else z.extractfile(t).read()
    get=lambda k:json.loads(files[k])
    hashed=lambda k:digest(files[k])
    z=Evidence(D.parent/'aligned3.tar.gz')
    rows=[];trace=[]
    for n in ('width_policy.py','qualification.py','check_queue.py','export_checks.py'):
        assert hashed('source/'+n)==sha_file(D/n)
    for m in z.schedule['models']:
        if 'verified/'+m+'.json' not in files:
            assert not complete
            continue
        receipt=get('verified/'+m+'.json')
        health=receipt['admission'];assert health['device']==1 and health['locks']==2 and not health['conflicts']
        ptr=receipt['qualification']
        assert hashed(ptr['file'])==ptr['sha256']
        q=get(ptr['file'])
        assert q['model']==m and q['device']==1 and q['status']=='PASS' and q['roles']==dict(A='R-fixed-attention',B='C-width-model')
        assert q['checked']==z.pins['inputs/'+m+'/metadata.json']and q['config']==z.inputs['inputs/'+m+'/metadata.json']['config']
        assert all(q['arms'][t]==z.cfg['B']for t in 'AB')
        assert not any(q['loaded'].get(t)for t in ('missing_keys','mismatched_keys','error_msgs','unexpected_keys'))
        source=dict(q['source'])
        for name in ('width_policy.py','qualification.py'):assert source.pop(name)==hashed('source/'+name)
        z.source(source)
        for arm in 'AB':
            checks,equal,ppl,kv=window_statistics(q,arm)
            assert equal==32 and len(checks)==896
            assert set(q['guards'][arm])<={'aten.empty.memory_format','aten.empty_like.default','aten.view.default'}
            sub=m+'/'+arm+'/'
            objects=get(sub+'objects.json')
            kernels=set()
            for obj,o in objects.items():
                pref=sub+obj+'/'
                report=get(pref+'report.json');cmd=get(pref+'compiler.json');ctx=get(pref+'context.json')
                assert hashed(pref+'kernel.o')==obj==report['object_sha256'] and raw_text(files[pref+'kernel.o'])
                assert report['returncode']==0 and report['semantic_retention_gate']and hashed(pref+'report.json')==o['report_sha']
                assert cmd['sha256']==o['compiler']==COMPILER and cmd['enforced_options']==o['flags']==z.cfg['A' if o['guarded'] else 'B']['flags']
                assert hashed(pref+'compiler.json')==o['cmd_sha']==report['upper_compiler_command_sha256']
                assert hashed(pref+'context.json')==cmd['submitted_launch_context']['sha256'] and ctx['entrypoint']==o['kernel']
                if pref+'original.mlir' in files:assert hashed(pref+'original.mlir')==report['original_sha256']
                kernels.add(o['kernel'])
            seen=[]
            for d in q['decisions'][arm]:
                x=d['original'];a=x['args'];k=x['kernel']
                assert d['kernel']in kernels
                if k=='attention_kernel'and a[5]>1:
                    b,s,hq,hk,dim,cap=a[4:10]; assert b==1 and s in (500,511)
                    rule={'bm':16,'bn':64,'kind':'fixed causal'} if arm=='A'else choose(b,s,hq,hk,dim,cap)
                    bm=rule['bm']
                    assert d['evidence']==rule and d['kernel']=='causal_attention'and d['grid']==[b,hq,math.ceil(s/bm)]
                    assert d['args']==a[:12]+[bm,64,False]
                    seen.append(s)
                elif k=='attention_kernel'and a[6]>a[7]:
                    assert a[5]==1 and d['kernel']=='grouped_decode' and d['args']==a
                    assert d['grid']==[a[4],a[7],math.ceil((a[6]//a[7])/16)]
                elif arm=='B' and d['phase']=='prefill' and k in ('act_fwd','vector_kernel'):
                    replay(d,z.schedule['menu'])
                else:assert d['kernel']==k and d['grid']==x['grid']and d['args']==a
                if k=='attention_kernel':trace.append(dict(model=m,arm='R'if arm=='A'else 'C',phase=d['phase'],S=a[5],
                    selected=d['kernel'],bm=d['args'][12],grid=d['grid']))
            assert sorted(seen)==[500,511]
            rows.append(dict(model=m,arm='R'if arm=='A'else'C',windows=32,identical_logits=equal,cache_checks=384,
                max_relative=max(v['relative']for v in checks),min_cosine=min(v['cosine']for v in checks),ppl_ratio=ppl,
                cache_ppl_ratio=kv,object_proofs=len(objects),record_sha=ptr['sha256']))
    assert rows and (not complete or len(rows)==12)
    path=D/('checks_'+h[:10]);path.mkdir(exist_ok=True)
    dump(path,'qualification',rows);dump(path,'attention',trace)
    print(path.name,len(rows),'arms',sum(r['object_proofs']for r in rows),'object receipts',
          max(r['max_relative']for r in rows),min(r['min_cosine']for r in rows))
if __name__=='__main__':audit(Path(sys.argv[1]),'--partial'not in sys.argv[2:])
