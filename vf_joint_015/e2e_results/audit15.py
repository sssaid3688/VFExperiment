"""Audit a VF015 export with the frozen VF013 evidence. No imports from either archive."""
from archive15 import Evidence,ROLES,ROOT,D,sha_ok,close,dump
from selection import routes
from pathlib import Path,PurePosixPath as P
from collections import Counter,defaultdict
import json,sys,statistics as st,math
def accuracy(x):
    assert x['pass_gate'] and 0<=x['relative']<=.01 and .999<=x['cosine']<=1.00001
def window_statistics(qual,p):
    assert len(qual['windows'])==32
    checks=[];f=0.;c=0.;eq=0
    for j,w in enumerate(qual['windows']):
        assert w['window']==j
        row=w['arms'][p]
        assert len(row['full'])==16 and len(row['decode'])==12 and sha_ok(row['logits_sha'])
        eq+=int(w['arms']['A']['logits_sha']==w['arms']['B']['logits_sha'])
        checks.extend(row['full']+row['decode'])
        f+=row['nll']-w['expected_nll'];c+=row['sample_nll']-w['sample_expected']
    for x in checks:accuracy(x)
    ppl=math.exp(f/16352);kp=math.exp(c/384)
    assert close(ppl,qual['quality'][p]['ppl_ratio']) and close(kp,qual['quality'][p]['kv_ratio'])
    assert abs(ppl-1)<=.01 and abs(kp-1)<=.01
    return checks,eq,ppl,kp
def qualify(a,m):
    qual,ptr=a.pointer(f'qualification/{m}/pass.json')
    assert qual['model']==m and qual['device']==1 and qual['status']=='PASS'
    assert qual['checked']==a.pins[f'inputs/{m}/metadata.json'] and qual['config']==a.inputs[f'inputs/{m}/metadata.json']['config']
    assert qual['roles']==ROLES and all(qual['arms'][p]==a.cfg['B'] for p in 'AB')
    a.source(qual['source'])
    for k in ('missing_keys','mismatched_keys','error_msgs','unexpected_keys'):assert not qual['loaded'].get(k)
    for p in 'AB':
        checks,eq,ppl,kp=window_statistics(qual,p)
        a.data['qualification'].append(dict(model=m,arm=p,role=ROLES[p],windows=32,full_positions=16352,
                  cache_checks=384,incremental_cache_steps=352,equal_logit_digests=eq,
                  max_relative=max(x['relative']for x in checks),min_cosine=min(x['cosine']for x in checks),
                  ppl_ratio=ppl,cache_ppl_ratio=kp,qualification_sha=ptr['sha256']))
    return qual,ptr
def validate_generation(v,bs,g,count,vocab):
    assert v['calls']==count
    start,pre,first,end=(v[k+'_ns'] for k in ('start','pre','first','end'))
    assert start<pre<=first<end
    expected={'total':end-start,'ttft':first-start,'prefill':pre-start,'decode':end-first}
    for k,x in expected.items():assert close(v[k],x/1e6)
    assert len(v['ids'])==bs and all(len(row)==g and all(type(i)is int and 0<=i<vocab for i in row)for row in v['ids'])
def qualified_case(a,tag,prepared,qualified):
    report,receipt=a.pointer('results/'+tag+'.json')
    q=a.cases[tag];m=q['model'];b,s,g=q['b'],q['s'],q['g']
    src=prepared['ready'];proof,passed=qualified
    assert report['status']=='PASS'and report['roles']==ROLES and report['case']==q and report['device']==1
    assert report['qualification']==passed and report['source']==proof['source']==src['source']
    assert report['build_sha']==a.sha(f'build/{tag}/ready.json') and report['reference_reused']==src['reference_reused']
    md=a.inputs[f'inputs/{m}/metadata.json']
    assert report['input_sha']==md['prompts'][f'b{b}_s{s}']
    vocab=md['config']['vocab_size']
    for k in ('calls','changed','rerouted'):assert prepared[k]==report[k],(tag,k)
    same=prepared['record']['same_code_schedule'];assert report['same_executable_and_schedule']==same
    cut=src['arms']['A']['cut'];calls=cut*g
    attempt=str(P(receipt['file']).parent)
    assert all(t['locks']==2 and not t['conflicts']and t['pid']==report['pid']and t['device']==1 for t in report['health'])
    assert report['health']
    for arm in 'AB':
        x=report['accuracy'][arm]
        accuracy(x['prefill']);accuracy(x['decode']);assert x['cut']==cut
        compiled=prepared['profiles'][arm]
        assert set(report['guards'][arm])<={'aten.empty.memory_format','aten.empty_like.default','aten.view.default'}
        assert len(report['warmup'][arm])==3 and all(v>0 for v in report['warmup'][arm])
        folder=attempt+'/'+arm+'/'
        calls_loaded=a.json(folder+tag+'.json');loads=a.json(folder+'load.json');path=a.json(folder+'route.json')
        assert calls_loaded==compiled['calls']and len(loads)==len(compiled['ev'])==len(src['cache'][arm])
        assert {v['binary']for v in calls_loaded}=={v['object']for v in loads}
        if compiled['decisions'] is not None:assert path==compiled['decisions']
        routes(compiled['logical'],calls_loaded,path,cut,arm,a.schedule['menu'],loads)
        for i,(ev,loaded)in enumerate(zip(compiled['ev'],loads)):
            assert all(ev[k]==loaded[k]for k in ('kernel','grid','object','ctx','key'))
            assert loaded['ns']==loaded['end_ns']-loaded['start_ns']>0
            assert loaded['object']==src['cache'][arm][i]['binary']
    ordered=[(p,j-3)for j in range(3)for p in q['compile_order']]+[(p,j)for j,o in enumerate(q['pairs'])for p in o]
    assert [(r['arm'],r['index'])for r in report['conditioning']]==ordered
    assert len({r['pause']for r in report['conditioning']})==1
    rr=report['rounds']
    assert [r['order']for r in rr]==q['pairs'] and Counter(q['pairs'])==dict(AB=5,BA=5)
    pair_fields=('total','prefill','ttft','decode'); last=0; timings=[]
    for j,t in enumerate(rr):
        for p in t['order']:
            v=t[p];validate_generation(v,b,g,calls,vocab)
            assert v['start_ns']>last
            last=v['end_ns']
        assert t['equal']and t['A']['ids']==t['B']['ids']
        gains={k:t['A'][k]/t['B'][k]for k in pair_fields}
        timings.append(gains)
        a.data['pairs'].append(dict(id=tag,model=m,B=b,S=s,G=g,index=j+1,order=t['order'],equal=t['equal'],
           **{p+'_'+k+'_ms':t[p][k]for k in pair_fields for p in 'AB'},**{k+'_x':gains[k]for k in pair_fields}))
    med={k:st.median(x[k]for x in timings)for k in pair_fields}
    for k,v in med.items():assert close(v,report['metrics'][k])
    orders={o:st.median(x['total']for x,y in zip(timings,rr)if y['order']==o)for o in ('AB','BA')}
    def saving(k):
        return st.fmean(y['A'][k]-y['B'][k]for y in rr)
    def contribution(k):
        return 100*st.fmean((y['A'][k]-y['B'][k])/y['A']['total']for y in rr)
    assert close(saving('total'),saving('decode')+saving('ttft'))
    row=prepared['record']|dict(raw_x=med['total'],normalized_x=1.0 if same else med['total'],
           raw_drop_pct=100*(1-1/med['total']),normalized_drop_pct=0 if same else 100*(1-1/med['total']),
           **{k+'_x':med[k]for k in pair_fields if k!='total'},AB_x=orders['AB'],BA_x=orders['BA'],
           median_A_ms=st.median(r['A']['total']for r in rr),median_B_ms=st.median(r['B']['total']for r in rr),
           ttft_saved_ms=saving('ttft'),decode_saved_ms=saving('decode'),total_saved_ms=saving('total'),
           ttft_contribution_pp=contribution('ttft'),decode_contribution_pp=contribution('decode'),
           paired_wins=sum(x['total']>1 for x in timings),equal_pairs=len(timings),
           tokens_checked=b*g*len(rr),measured_sha=receipt['sha256'])
    a.data['cases'].append(row)
    return row
def summarize(rows,name,key):
    def gm(k):return st.geometric_mean(r[k]for r in rows)
    def ties(k):return st.geometric_mean(1 if r['same_code_schedule']else r[k]for r in rows)
    return dict(group=name,value=key,cases=len(rows),pairs=10*len(rows),
          raw_x=gm('raw_x'),normalized_x=gm('normalized_x'),raw_drop_pct=100*(1-1/gm('raw_x')),
          normalized_drop_pct=100*(1-1/gm('normalized_x')),better=sum(r['normalized_x']>1 for r in rows),
          slower=sum(r['normalized_x']<1 for r in rows),same_code_schedule=sum(r['same_code_schedule']for r in rows),
          pair_wins_raw=sum(r['paired_wins']for r in rows),prefill_raw_x=gm('prefill_x'),ttft_raw_x=gm('ttft_x'),
          decode_raw_x=gm('decode_x'),prefill_normalized_x=ties('prefill_x'),ttft_normalized_x=ties('ttft_x'),
          decode_normalized_x=ties('decode_x'),AB_raw_x=gm('AB_x'),BA_raw_x=gm('BA_x'),
          mean_ttft_saved_ms=st.fmean(v['ttft_saved_ms']for v in rows),
          mean_decode_saved_ms=st.fmean(v['decode_saved_ms']for v in rows),
          mean_ttft_pp=st.fmean(v['ttft_contribution_pp']for v in rows),
          mean_decode_pp=st.fmean(v['decode_contribution_pp']for v in rows),
          normalized_ge2=sum(r['normalized_drop_pct']>=2 for r in rows),tokens_checked=sum(r['tokens_checked']for r in rows))
def audit(path):
    z=Evidence(path)
    expected=set(z.expected)
    built={k.split('/')[1] for k in z.files if k.startswith('build/')and k.endswith('/ready.json')}
    completed={P(k).stem for k in z.files if k.startswith('results/')and k.endswith('.json')}
    passed={k.split('/')[1] for k in z.files if k.startswith('qualification/')and k.endswith('/pass.json')}
    assert completed<=built<=expected and passed<=set(z.schedule['models'])
    qualifications={m:qualify(z,m)for m in sorted(passed)}
    for tag in z.expected:
        q=z.cases[tag];m=q['model']
        z.data['coverage'].append(dict(id=tag,model=m,B=q['b'],S=q['s'],G=q['g'],built=tag in built,
                       model_qualified=m in passed,measured=tag in completed))
        if tag not in built:continue
        try:
            info=z.build(tag)
            if tag in completed:qualified_case(z,tag,info,qualifications[m])
        except Exception:
            print('Failure for',tag);raise
    for name in sorted(z.files):
        if name.startswith('failed/')and name.endswith('.json'):
            row=z.json(name)
            z.data['failures'].append(dict(receipt=name,tag=row.get('tag',row.get('case',{}).get('id','')),
                                            last_error=str(row.get('error','')).strip()[-300:]))
    cases=z.data['cases']
    if cases:
        z.data['groups'].append(summarize(cases,'all','measured'))
        for label,fields in [('model',['model']),('shape',['B','S','G']),('B',['B']),('S',['S']),('G',['G'])]:
            groups=defaultdict(list)
            for row in cases:groups[tuple(row[k]for k in fields)].append(row)
            for key,items in sorted(groups.items()):z.data['groups'].append(summarize(items,label,'x'.join(map(str,key))))
    dossier=D/(path.name.removesuffix('.tar.gz')+'_'+z.hash[:10])
    assert dossier.parent==D;dossier.mkdir(exist_ok=True)
    for k,v in z.data.items():dump(dossier,k,v)
    fe=[o for o in z.data['objects']if o['feature_count']!='']
    summary=dict(archive=path.name,sha256=z.hash,planned=len(z.expected),builds=len(built),qualified_models=sorted(passed),
                 measured=len(completed),pairs=len(z.data['pairs']),failed_attempts=len(z.data['failures']),
                 compile_events=sum(v['compile_events']for v in z.data['builds']),object_records=len(z.data['objects']),
                 cache_metadata_rehashed=sum(v['cache_metadata_verified']for v in z.data['builds']),
                 feature_objects=len(fe),semantic_gate_positive=sum(bool(o['plan_semantic_gate'])for o in fe),
                 execution_weighted=sum(bool(o['weighted'])for o in fe),complete=expected==completed,
                 total=z.data['groups'][0] if cases else None)
    (dossier/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf8')
    print(dossier.name,json.dumps(summary,ensure_ascii=False))
    return summary
if __name__=='__main__':
    for fn in sys.argv[1:]or ['stageA.tar.gz']:
        p=Path(fn);audit((p if p.is_file()else ROOT/p).resolve(strict=True))
