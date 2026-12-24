"""Reconstruct R from the real A/B source manifests and check all ten completed R/B pairs offline."""
from rule_common import *
import sys,csv,tarfile
sys.dont_write_bytecode=True
sys.path.insert(0,str(D.parent/'e2e_results'))
from archive15 import Evidence
from audit15 import qualified_case,qualify,validate_generation,accuracy

def read_result_source(p):
    if p.is_dir():return filesystem(p)
    assert digest(p)==Path(str(p)+'.sha256').read_text('utf-8-sig').split()[0]
    data={}
    with tarfile.open(p,'r|gz')as z:
        for t in z:
            if t.isdir():continue
            assert t.isfile()or t.islnk()
            v=data[t.linkname] if t.islnk()else z.extractfile(t).read()
            assert data.setdefault(t.name,v)==v
    return data.__getitem__
def audit_one(z,compiled,get,tag,approval):
    model=z.cases[tag]['model']
    qual=approval['qualification'][model]
    main,orig,b=original_request(z.files.__getitem__,tag,qual)
    point,r=pointer(get,'results/'+tag+'.json')
    assert r['case']==z.cases[tag]and r['main_result']==main and r['main_qualification']==qual
    assert r['device']==1 and r['status']=='PASS'and r['schema']=='vf015-rule-1'
    assert r['roles']=={'R':'attention-rule','B':'selected'}
    assert r['main_source']==PINS['source']and r['main_build']==PINS['ready'][tag]
    assert r['original_sha']==PINS['archive']and r['code']['pins']==PIN_HASH
    assert r['input_sha']==PINS['inputs'][tag]
    assert r['admission']['locks']==2 and not r['admission']['conflicts']
    assert r['admission']['device']==1 and r['admission']['pid']==r['pid']
    assert len(r['reference_logits_sha'])==2 and all(len(v)==64 for v in r['reference_logits_sha'])
    assert r['versions']==json.loads(z.files[qual['file']])['versions']
    for k in ('run_rule.py','rule_common.py','run_rule.sh'):assert r['code'][k]==digest(D/k)
    folder=str(PurePosixPath(point['file']).parent)+'/'
    for n,h in r['preflight_files'].items():assert sha(get(folder+n))==h
    def pre(n):
        assert n in r['preflight_files']
        return json.loads(get(folder+n))
    frozen=pre('bindings.json')
    assert frozen['compiled_from']==b['arms']and frozen['cache']==b['cache']
    logical=frozen['original_logical'];proof=frozen['objects'];actual={}
    for p in 'AB':
        side=compiled['profiles'][p]
        assert logical==side['logical']and proof[p]==side['objects']
        actual[p]=pre(p+'/calls.json')
        assert actual[p]==side['calls']
        loads=pre(p+'/load.json')
        assert len(loads)==len(side['ev'])
        for v,w in zip(loads,side['ev']):
            assert all(v[k]==w[k]for k in ('kernel','grid','ctx','key','object'))
            assert v['ns']==v['end_ns']-v['start_ns']>0
        assert pre(p+'/route.json')==z.json(str(PurePosixPath(main['file']).parent)+'/'+p+'/route.json')
    q=b['case'];cut=b['arms']['A']['cut']
    expected,origins,counts,changed=derive(logical,actual['A'],actual['B'],proof,cut,q['g'])
    assert pre('R/calls.json')==expected and frozen['trace_sources']==origins
    assert 'R/load.json' not in r['preflight_files']
    assert r['source_calls']==counts and r['changed_calls']==changed and r['same_code_schedule']==(not changed)
    call_count=sum(counts.values());assert r['expected_per_request']==call_count
    first={}
    for i,v in enumerate(logical):first.setdefault(json.dumps(v,sort_keys=True),i)
    bindings=frozen['bindings'];assert len(bindings)==len(first)
    for i,bind in zip(first.values(),bindings):
        assert bind['source']==origins[i]and bind['rule']==expected[i]and bind['logical']==logical[i]['kernel']
        assert bind['reference']==actual['A'][i]and bind['selected']==actual['B'][i]
        assert bind['logical_grid']==logical[i]['grid']and bind['live']
        if bind['logical']=='attention_kernel':assert bind['live']==[0,1,2,3,10,11]
    for p in 'ABR':
        for f in ('prefill','decode'):accuracy(r['checks'][p][f])
        assert r['checks'][p]['cut']==cut
        assert set(r['guards'][p])<={'aten.empty.memory_format','aten.empty_like.default','aten.view.default'}
    assert all(len(r['warmup'][p])==3 and min(r['warmup'][p])>0 for p in 'RB')
    assert [x['order'] for x in r['rounds']]==[order.replace('A','R')for order in q['pairs']]
    assert collections.Counter(x['order']for x in r['rounds'])=={'RB':5,'BR':5}
    vocab=z.inputs[f'inputs/{model}/metadata.json']['config']['vocab_size']
    pairs=[];prior=0
    for j,pair in enumerate(r['rounds']):
        for p in pair['order']:
            v=pair[p]
            validate_generation(v,q['b'],q['g'],call_count,vocab)
            assert prior<v['start_ns'];prior=v['end_ns']
        assert pair['equal']and pair['R']['ids']==pair['B']['ids']==orig['rounds'][j]['B']['ids']
        pairs.append(dict(id=tag,index=j+1,order=pair['order'],**{p+'_'+k+'_ms':pair[p][k]for p in 'RB'for k in ('total','prefill','ttft','decode')}))
    med={k:st.median(x['R'][k]/x['B'][k]for x in r['rounds'])for k in ('total','prefill','ttft','decode')}
    assert all(math.isclose(x,r['metrics'][k]) for k,x in med.items())
    norm_x=med['total']if changed else 1.
    assert math.isclose(r['normalized_x'],norm_x)
    summary=dict(id=tag,model=model,B=q['b'],S=q['s'],G=q['g'],calls=call_count,from_A=counts['A'],from_B=counts['B'],
          different=sum(changed.values()),raw_x=med['total'],normalized_x=norm_x,drop_pct=100*(1-1/norm_x),
          prefill_raw_x=med['prefill'],decode_raw_x=med['decode'],ttft_raw_x=med['ttft'],
          RB_x=st.median(x['R']['total']/x['B']['total']for x in r['rounds']if x['order']=='RB'),
          BR_x=st.median(x['R']['total']/x['B']['total']for x in r['rounds']if x['order']=='BR'),
          faster_pairs=sum(x['R']['total']>x['B']['total']for x in r['rounds']),main_sha=main['sha256'],
          rule_sha=point['sha256'],equal_pairs=10)
    return summary,pairs
def audit(main_export,folder,models):
    z=Evidence(main_export)
    assert z.schedule==PINS['schedule']
    if folder is not None:get=read_result_source(folder)
    if not models:models=z.schedule['models']
    assert len(set(models))==len(models)
    cases=[];pairs=[]
    for m in models:
        admission=admit(z.files.__getitem__,m)
        qualified=qualify(z,m)
        for tag in admission['results']:
            build=z.build(tag)
            qualified_case(z,tag,build,qualified)
            if folder is None:
                print('Main A/B admission passed:',tag,admission['results'][tag]['sha256'])
                continue
            row,rounds=audit_one(z,build,get,tag,admission)
            cases.append(row);pairs.extend(rounds)
    if folder is None:return
    out=D/('audit_'+sha(json.dumps(cases,sort_keys=True).encode())[:12]);out.mkdir(exist_ok=True)
    groups=[]
    for label,fields in [('all',()),('model',('model',)),('shape',('B','S','G'))]:
        sets=collections.defaultdict(list)
        for x in cases:sets[tuple(x[k]for k in fields)].append(x)
        for key,g in sets.items():
            stats={k:st.geometric_mean(t[k]for t in g)for k in ('raw_x','normalized_x','prefill_raw_x','decode_raw_x','ttft_raw_x','RB_x','BR_x')}
            groups.append(dict(group=label,key='x'.join(map(str,key))or'all',cases=len(g),pairs=10*len(g),
              wins=sum(t['normalized_x']>1 for t in g),drop_pct=100*(1-1/stats['normalized_x']),**stats))
    for n,data in [('cases',cases),('pairs',pairs),('groups',groups)]:
        with (out/(n+'.csv')).open('w',encoding='utf8',newline='')as f:
            writer=csv.DictWriter(f,fieldnames=data[0]);writer.writeheader();writer.writerows(data)
    print(out,groups[0])
if __name__=='__main__':
    assert len(sys.argv)>=3,'audit_rule.py <main-export.tar.gz> <rule-output-dir-or-export.tar.gz|--admission> [model ...]'
    folder=None if sys.argv[2]=='--admission'else Path(sys.argv[2]).resolve(strict=True)
    audit(Path(sys.argv[1]).resolve(strict=True),folder,sys.argv[3:])
