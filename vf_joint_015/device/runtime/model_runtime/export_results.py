"""Read-only model-session conversion; missing/failed slots never disappear."""
import argparse,math,os,subprocess
from pathlib import Path
from .common import read,save,sha,digest,verify_bindings

MODEL_IDS={'mistral': 'mistral'}
CHECKS=('same_input_and_launch','correctness','actual_compiler_flags','executed_binary_chain','timing_boundaries','frozen_sources')
METRICS=('prefill_ms','ttft_ms','decode_ms','tpot_ms','tokens_ps','prefill_tokens_ps','total_tokens_ps','total_ms')

def descriptor(path):return {'path':str(Path(path).resolve()),'sha256':sha(path)}
def require(ok,message):
    if not ok:raise ValueError(message)

def paired_rounds(raw,case,device):
    require(raw.get('status')=='PASS' and raw.get('phase')=='TERMINAL','model run failed or incomplete')
    require(raw.get('model')==MODEL_IDS[case['model']] and raw.get('batch')==case['batch'] and raw.get('prompt')==case['prompt'] and raw.get('generate')==128,'model/case work changed')
    require(raw.get('physical_device')==device,'wrong physical device')
    require(set(raw.get('profiles',{}))=={'A','B'},'missing or extra arms')
    values={}
    for arm in ('A','B'):
        row=raw['profiles'][arm];require(row.get('status')=='PASS','failed arm')
        rounds=row.get('rounds',[]);require(len(rounds)==10 and {x['round'] for x in rounds}==set(range(10)),'ten unique paired rounds required')
        values[arm]={x['round']:x for x in rounds}
        for value in rounds:
            require(all(type(value.get(k)) in (int,float) and math.isfinite(value[k]) and value[k]>0 for k in METRICS),'invalid model timing metric')
            require(value['ttft_ms']>=value['prefill_ms'] and math.isclose(value['total_ms'],value['ttft_ms']+value['decode_ms'],rel_tol=1e-9,abs_tol=1e-9),'timing intervals do not partition generation')
            for got,expected in [('tpot_ms',value['decode_ms']/127),('tokens_ps',case['batch']*127000/value['decode_ms']),('prefill_tokens_ps',case['batch']*case['prompt']*1000/value['prefill_ms']),('total_tokens_ps',case['batch']*128000/value['total_ms'])]:
                require(math.isclose(value[got],expected,rel_tol=1e-9),'derived metric disagrees with complete work: '+got)
            tokens=value.get('output_token_ids');require(isinstance(tokens,list) and len(tokens)==128 and all(isinstance(t,list) and len(t)==case['batch'] and all(isinstance(x,list) and len(x)==1 and type(x[0]) is int for x in t) for t in tokens),'128 actual token outputs per batch required')
            require(value.get('kernel_call_counts') and all(type(v) is int and v>0 for v in value['kernel_call_counts'].values()),'missing actual kernel call counts')
    schedule=raw.get('schedule',[]);require(len(schedule)==10 and all(len(order)==2 and set(order)=={'A','B'} for order in schedule),'invalid paired ordering')
    rows=[]
    for i in range(10):
        a,b=values['A'][i],values['B'][i]
        require(a['kernel_call_counts']==b['kernel_call_counts'],'A/B external kernel graph changed')
        require(raw.get('input_sha256'),'unbound input')
        rows.append({'pair_id':str(i),'status':'PASS','A_latency_ns':a['total_ms']*1e6,'B_new_latency_ns':b['total_ms']*1e6,
            'physical_device_A':device,'physical_device_B':device,'generated_tokens_A':128,'generated_tokens_B':128,
            'input_sha256':raw['input_sha256'],'input_sha256_B':raw['input_sha256'],
            'phase_metrics':{'A':{k:a[k] for k in METRICS},'B_new':{k:b[k] for k in METRICS}},
            'kernel_call_counts':a['kernel_call_counts']})
    return rows

def assemble_case(case,protocol,sessions,out):
    required={(d,str(s)) for d in (0,1) for s in range(3)}
    require(len(sessions)==6 and {(x['device'],str(x['session_id'])) for x in sessions}==required,'six explicit session slots required')
    checked=[];seen=set()
    for slot in sessions:
        row=dict(slot)
        if row['status']=='PASS':
            identity=tuple(row['process_identity'])
            if identity in seen:row.update(status='FAIL',error='INDEPENDENT_SESSION_PROCESS_REUSED')
            seen.add(identity)
        checked.append(row)
    sessions=checked;passed=all(s['status']=='PASS' for s in sessions)
    record={**case,'kind':'model','protocol_sha256':protocol['protocol_sha256'],'comparison':'A/B-new',
        'status':'PASS' if passed else 'FAIL','correctness_passed':passed,'sessions':sessions,
        'failures':[{'device':s['device'],'session_id':s['session_id'],'reason':s.get('error',s['status'])} for s in sessions if s['status']!='PASS']}
    if protocol.get('test_only'):record['test_only']=True
    if passed:
        receipt={'schema':'vf-classified-case-qualification-v2','status':'PASS','case_id':case['case_id'],
            'protocol_sha256':protocol['protocol_sha256'],'timing_payload_sha256':digest(record),
            'checks':dict.fromkeys(CHECKS,True),'sessions':[s['qualification_receipt'] for s in sessions],
            'basis':'Six complete read-only model session audits; original full validation and actual selected-object proofs.'}
        path=Path(out)/'case_qualification'/(case['case_id']+'.json');save(path,receipt);record['qualification_receipt']=descriptor(path)
    return record

def convert(batch_path,out,*,allow_test=False):
    batch=read(batch_path);require(batch.get('schema')=='vf-model-confirmation-batch-v2','wrong model batch schema')
    verify_bindings([batch['protocol']]);protocol=read(batch['protocol']['path'])
    require(not protocol.get('test_only') or allow_test,'synthetic model protocol cannot create production results')
    require(protocol.get('status')=='FROZEN' and protocol.get('history_holdout_frozen') is True,'formal protocol not frozen')
    require(protocol['protocol_sha256']==digest({k:v for k,v in protocol.items() if k!='protocol_sha256'}),'protocol hash changed')
    require(set(protocol['models'])==set(MODEL_IDS) and len(protocol['model_cases'])==36,'six-model/36-case cohort required')
    for name in MODEL_IDS:
        require({(x['batch'],x['prompt']) for x in protocol['model_cases'] if x['model']==name}=={(b,s) for b in (1,4) for s in (128,512,1024)},'model cohort changed')
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=False)
    index={};allowed={(c['case_id'],d,str(s)) for c in protocol['model_cases'] for d in (0,1) for s in range(3)}
    for entry in batch.get('sessions',[]):
        key=(entry['case_id'],entry['device'],str(entry['session_id']))
        require(key in allowed and key not in index,'unknown or duplicate model session');index[key]=entry
    records=[]
    for case in protocol['model_cases']:
        sessions=[]
        for device in (0,1):
            for session_id in ('0','1','2'):
                slot={'device':device,'session_id':session_id};entry=index.get((case['case_id'],device,session_id))
                try:
                    require(entry is not None,'MISSING_SESSION')
                    require(not entry.get('blocked_reason'),'MODEL_STAGE_BLOCKED: '+str(entry.get('blocked_reason')))
                    rawpath=Path(entry['raw_result']);require(rawpath.is_file(),'MISSING_RAW_RESULT')
                    root=Path(entry['workspace']).resolve();audit_path=out/'session_qualification'/('device'+str(device))/session_id/(case['case_id']+'.json')
                    audit_source=root/'model_runtime/audit_session.py'
                    require(sha(audit_source)==sha(Path(__file__).with_name('audit_session.py')),'model auditor source differs')
                    command=['bash',str(root/'env.sh'),'-m','model_runtime.audit_session','--raw',str(rawpath),
                        '--protocol',str(Path(batch['protocol']['path']).resolve()),'--case-id',case['case_id'],
                        '--device',str(device),'--session-id',session_id,'--output',str(audit_path)]
                    run=subprocess.run(command,env=dict(os.environ,VF_DEVICE_ID=str(device)),capture_output=True,timeout=1800)
                    log=audit_path.with_suffix('.log');log.parent.mkdir(parents=True,exist_ok=True);log.write_bytes(run.stdout+run.stderr)
                    require(run.returncode==0 and audit_path.is_file(),'MODEL_NATIVE_SESSION_AUDIT_FAILED; see '+str(log))
                    audit=read(audit_path);require(audit.get('schema')=='vf-classified-model-session-qualification-v2' and audit['status']=='PASS' and audit['raw_result']==descriptor(rawpath),'stale/failed model audit')
                    require((audit['case_id'],audit['device'],audit['session_id'],audit['protocol_sha256'])==(case['case_id'],device,session_id,protocol['protocol_sha256']),'model native session identity differs')
                    require(all(audit['checks'].get(k) is True for k in CHECKS),'model audit incomplete')
                    raw=read(rawpath);rows=paired_rounds(raw,case,device)
                    slot.update(status='PASS',rounds=rows,qualification_receipt=descriptor(audit_path),raw_result=descriptor(rawpath),
                        arm_evidence=audit['arm_evidence'],coverage=audit['coverage'],process_identity=audit['process_identity'],
                        phase_metrics=[{'pair_id':r['pair_id'],**r['phase_metrics']} for r in rows])
                except Exception as error:
                    slot.update(status='FAIL',error=str(error))
                    if entry:
                        slot['planned_raw_result']=entry['raw_result']
                        if Path(entry['raw_result']).is_file():slot['raw_result']=descriptor(entry['raw_result'])
                sessions.append(slot)
        records.append(assemble_case(case,protocol,sessions,out))
    result={'schema':'vf-classified-confirmation-results-v2','scope':'models','protocol_sha256':protocol['protocol_sha256'],
        'records':records,'model_denominator':6,'model_case_denominator':36,'batch':descriptor(batch_path),
        'converter':descriptor(__file__),'operator_results':'NOT_INCLUDED; combine matching-protocol operator records before full acceptance'}
    if protocol.get('test_only'):result['test_only']=True
    save(out/'results.json',result);return out/'results.json'

def main():
    p=argparse.ArgumentParser();p.add_argument('--batch',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    print(convert(a.batch,a.out))

if __name__=='__main__':main()
