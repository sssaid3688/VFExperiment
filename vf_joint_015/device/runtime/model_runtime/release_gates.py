"""CPU re-audit of actual profile/42 cases and completed formal operator queues."""
import argparse,importlib.util,json,sys
from pathlib import Path
from .common import read,save,sha,verify_bindings
from .export_results import descriptor,require


def load(path,name):
    path=Path(path).resolve();sys.path.insert(0,str(path.parent))
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module;spec.loader.exec_module(module);return module


def profile_ready(request_path,handoff_path,preflight_path,out):
    request=read(request_path);handoff=read(handoff_path);preflight=read(preflight_path)
    require(preflight.get('status')=='PASS_NECESSARY_MODEL_P0_PREFLIGHT','necessary model preflight failed')
    require(len(preflight['jobs'])==3 and all(r['returncode']==0 for r in preflight['jobs']),'incomplete necessary model preflight')
    for row in preflight['jobs']:verify_bindings([{'path':row['result_path'],'sha256':row['result_sha256']}])
    p0=Path(preflight_path).parent/'p0_pair_identity.json'
    require(read(p0)['status']=='PASS_ACTUAL_A_B_P0_BINARY_IDENTITY','necessary A/B P0 identity unproved')
    require(handoff.get('status')=='QUALIFICATION_CALLBACK_TERMINAL' and handoff.get('returncode')==0,
            'profile qualification callback did not succeed')
    verify_bindings([handoff['qualification_summary'],handoff['measured_profile']])
    summary=read(handoff['qualification_summary']['path'])
    require(summary.get('schema')=='vf-development-profile-qualification-summary-v2' and
        summary.get('status')=='PASS_DEVELOPMENT_QUALIFICATION','42-case qualification failed')
    require(summary['profile']==handoff['measured_profile'] and summary['compiler']==request['compiler'],'qualification identity changed')
    primitive=read(preflight['jobs'][0]['result_path'])
    require(primitive['context_binding']['compiler_identity']==summary['compiler'],'necessary preflight used another compiler')
    for receipt in primitive['configuration_proof']['receipts']:
        verify_bindings([receipt]);record=read(receipt['path'])
        require(record['compiler_sha256']==summary['compiler']['sha256'] and record['trace_only'] is True,
                'necessary primitive execution does not prove this P0 compiler')
    profile=read(summary['profile']['path'])
    require(profile.get('schema')=='measured-plan-cost-class-v3' and profile.get('production_ready') is True and
            profile.get('test_only') is False and profile.get('origin')=='measured-hardware','real hardware profile required')
    require(str(Path(request['profile_path']).resolve())==summary['profile']['path'],'wrong requested profile')
    require(len(summary['case_receipts'])==42,'42-case denominator incomplete')
    for item in request['implementation_sources']:verify_bindings([item])
    source=next(item for item in request['implementation_sources'] if item['path'].endswith('/qualification_runtime/summarize.py'))
    module=load(source['path'],'_vf_model_profile_reauditor')
    # This repeats the frozen CPU auditor over the original executed receipts;
    # it never calls the compiler, NPU, fit collector, or timing routine.
    fresh=module.summarize(summary['prepared']['path'],Path(out)/'qualification_reaudit')
    require(fresh['status']=='PASS_DEVELOPMENT_QUALIFICATION' and fresh['profile']==summary['profile'] and
            fresh['compiler']==summary['compiler'],'frozen 42-case re-audit failed')
    result={'schema':'vf-model-profile-preparation-gate-v2','status':'PASS_PROFILE_AND_MODEL_PREFLIGHT',
        'profile':summary['profile'],'compiler':summary['compiler'],'profile_identity':profile['identity'],
        'qualification_summary':handoff['qualification_summary'],'qualification_reaudit':descriptor(Path(out)/'qualification_reaudit/summary.json'),
        'preflight':descriptor(preflight_path),'p0_pair_identity':descriptor(p0),'handoff':descriptor(handoff_path),
        'request':descriptor(request_path),'device_operations':False,'model_numeric_qualified':False}
    save(Path(out)/'profile_ready.json',result);return result


def operator_ready(path,expected):
    terminal=read(path)
    require(terminal.get('schema')=='vf-operator-confirmation-controller-terminal-v2' and
        terminal.get('status')=='ALL_OPERATOR_SESSIONS_ACCOUNTED','formal operator stage incomplete')
    for key in ('batch','release','profile','protocol','converted_results'):verify_bindings([terminal[key]])
    require(terminal['profile']==expected['profile'] and terminal['protocol']==expected['protocol'],
            'operator stage profile/protocol differs from frozen models')
    batch=read(terminal['batch']['path']);release=read(terminal['release']['path'])
    require(batch['release']==terminal['release'] and release['compiler']==expected['compiler'],
            'operator compiler/release mismatch')
    launcher=batch['launcher'];verify_bindings([launcher])
    bound={b['path']:b['sha256'] for b in release['source_bindings']}
    for name in ('launch.py','support.py','prepare.py'):
        f=Path(launcher['path']).with_name(name)
        require(bound.get(str(f))==sha(f),'operator accounting code not frozen')
    module=load(launcher['path'],'_vf_model_formal_operator_launcher')
    module.validate_batch(terminal['batch']['path'])
    require(module.phase_accounted(batch,'primary') and module.phase_accounted(batch,'diagnostic'),
            'operator phase has missing or altered raw terminal records')
    results=read(terminal['converted_results']['path'])
    require(results.get('protocol_sha256')==read(expected['protocol']['path'])['protocol_sha256'],
            'converted operator results use another protocol')
    return {'status':'PASS_OPERATOR_STAGE_ACCOUNTED','terminal':descriptor(path),
            'profile':terminal['profile'],'compiler':expected['compiler'],'protocol':terminal['protocol'],
            'single_operator_stage_complete':True,'all_failures_retained':True,
            'performance_target_pass_required':False,'accounting_source':launcher}


def main():
    p=argparse.ArgumentParser();p.add_argument('--request',required=True);p.add_argument('--handoff',required=True)
    p.add_argument('--preflight',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    print(json.dumps(profile_ready(a.request,a.handoff,a.preflight,a.out)))

if __name__=='__main__':main()
