"""Validate all 18 builds from a complete local export before generating a new R/B manifest."""
from pathlib import Path
import hashlib,json,csv,sys,os
D=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
sys.path.insert(0,str(D.parent/'e2e_results'))
from archive15 import Evidence,COMPILER
from rule_common import derive,sha,digest
def make(path):
    z=Evidence(path)
    version=z.schedule['version']
    source_dir=D.parent/{'vf015-service-1':'e2e_port','vf015-service-2':'e2e_guarded','vf015-service-3':'e2e_aligned'}[version]
    assert z.schedule==json.loads((source_dir/'frozen_schedule.json').read_bytes())
    assert ('guard-short-row'in z.schedule['menu'])==(version in ('vf015-service-2','vf015-service-3'))
    assert ('guard-row-tail'in z.schedule['menu'])==(version=='vf015-service-3')
    ids=z.expected;assert len(ids)==18
    present={k.split('/')[1]for k in z.files if k.startswith('build/')and k.endswith('/ready.json')}
    assert set(ids)==present,'expected a full archive with 18 frozen builds'
    keys={};inputs={};case_rows=[]
    src=None
    for t in ids:
        item=z.build(t);ready=item['ready'];q=ready['case'];pr=item['profiles'];rec=item['record']
        if src is None:src=ready['source']
        assert src==ready['source']and ready['compiler']==COMPILER
        assert rec['compile_events']==rec['cache_metadata_verified'],'export the full cache metadata'
        keys[t]=z.sha(f'build/{t}/ready.json')
        inputs[t]=z.inputs['inputs/'+q['model']+'/metadata.json']['prompts'][f"b{q['b']}_s{q['s']}"]
        proof={p:pr[p]['objects']for p in 'AB'}
        ref,sel=pr['A']['calls'],pr['B']['calls']
        logical=pr['A']['logical'];cut=ready['arms']['A']['cut']
        plan,origin,counts,changed=derive(logical,ref,sel,proof,cut,q['g'])
        # z.build has replayed every choice with e2e_results/selection.py. Count only for reporting.
        guarded=0
        for v in pr['B']['decisions']:
            old=v['original']
            if old['kernel']=='vector_kernel'and old['args'][3]//old['args'][4]<56 and 'guard-short-row'in z.schedule['menu']:
                assert v['tag']=='staged' and v['grid']==old['grid']and v['args']==old['args']
                guarded+=1
            if old['kernel']=='vector_kernel'and old['args'][4]%old['args'][-1] and 'guard-row-tail'in z.schedule['menu']:
                assert v['tag']=='staged' and v['grid']==old['grid']and v['args']==old['args']
        if version!='vf015-service-1':assert guarded>0
        case_rows.append(dict(id=t,ready=keys[t],short_row_preserved=guarded,calls=sum(counts.values()),
            from_A=counts['A'],from_B=counts['B'],R_B_act_changes=changed.get('act_fwd',0),
            R_B_vector_changes=changed.get('vector_kernel',0),changed_total=sum(changed.values())))
    for key,h in src.items():
        if key in ('config','schedule'):continue
        # Source bytes uploaded to Linux may only differ in line endings from a local checkout.
        disk=(source_dir/key).read_bytes()
        assert z.files['source/'+key].replace(b'\r\n',b'\n')==disk.replace(b'\r\n',b'\n'),key
    inc=dict(archive=z.hash,ready=keys,schedule=z.schedule,source=src,inputs=inputs,
        metadata={m:z.pins[f'inputs/{m}/metadata.json']for m in z.schedule['models']})
    payload=(json.dumps(inc,indent=2)+'\n').encode()
    name='pins_'+version+'_'+z.hash[:10]+'_'+sha(payload)
    out=D/(name+'.json')
    if out.exists():assert out.read_bytes()==payload
    else:
        with out.open('xb')as f:f.write(payload)
    with (D/(name+'.csv')).open('w',encoding='utf8',newline='')as f:
        w=csv.DictWriter(f,fieldnames=case_rows[0]);w.writeheader();w.writerows(case_rows)
    print('All 18 host builds verified. No qualification or timing implied.')
    print('VF015_RULE_PINS='+str(out))
    return out
if __name__=='__main__':
    assert len(sys.argv)==2,'pass one complete export .tar.gz with adjacent .sha256'
    p=Path(sys.argv[1]);make((p if p.exists()else D.parent/p).resolve(strict=True))
