"""Executed object proof, performed once per compiled object outside timing."""
from pathlib import Path
from .common import read, sha, save, verify_bindings, digest


def effective_arm(config, arm, trace=False):
    selected=dict(config['arms'][arm]);selected['flags']=dict(selected['flags'])
    if trace:
        selected['flags']['enable-vf-fusion']='false'
        selected['flags'].pop('vf-cost-profile',None)
        selected['flags']['vf-plan-candidate']='p0'
    return selected


def choose_bridge_report(out,binary,safety,parent):
    """Select the actual context and native output, never first matching bytes."""
    matches=[]
    for path in sorted(Path(out).glob('lowering/calls/*/report.json')):
        report=read(path)
        if report.get('object_sha256')!=binary or report.get('returncode')!=0 or not report.get('semantic_retention_gate'):continue
        command=Path(report['upper_compiler_command']);cmd=read(command)
        if sha(command)!=report['upper_compiler_command_sha256']:raise ValueError('compiler command changed')
        contexts=[x.partition('=')[2] for x in cmd['argv'] if x.startswith('--vf-plan-launch-context=')]
        if len(contexts)!=1:raise ValueError('actual compiler context argument not unique')
        context_path=Path(contexts[0])
        if (context_path.resolve()!=(command.parent/'launch_context.json').resolve() or
            cmd.get('submitted_launch_context')!={'path':str(context_path),'sha256':sha(context_path)}):
            raise ValueError('actual compiler context lacks pre-execution binding')
        context=read(context_path)
        if safety['applied']:
            if context.get('model_frontend_safety')!=safety or context.get('frontend_safety_parent_context')!=parent:continue
        elif context.get('capture_source')!=parent:continue
        decisions=list(command.parent.glob('plans/compile-*/decision.json'))
        if decisions:
            if len(decisions)!=1:raise ValueError('actual compiler production decision ambiguous')
            decision=read(decisions[0])
            if decision.get('output_sha256')!=binary or decision.get('delivered') is not True:continue
            expected=Path(decision['selected_object'])
        else:
            indices=[i for i,x in enumerate(cmd['argv']) if x=='-o']
            if len(indices)!=1 or indices[0]+1>=len(cmd['argv']):raise ValueError('actual output argument not unique')
            stem=cmd['argv'][indices[0]+1];expected=Path(stem if stem.endswith('.o') else stem+'.o')
        if Path(report.get('object','')).resolve()!=expected.resolve():continue
        matches.append(path)
    if len(matches)!=1:raise ValueError('actual context/selected object has no unique bridge receipt: '+str(len(matches)))
    return matches[0]


def prove(compiled, arm, out, config, trace=False):
    import hashlib
    from protocol import PROFILES
    raw=compiled.kernel
    if not isinstance(raw,(bytes,bytearray)):raise ValueError('executed object bytes unavailable')
    binary=hashlib.sha256(raw).hexdigest();selected=effective_arm(config,arm,trace)
    from .pilot_policy import arm as pilot_arm
    actual={k:getattr(compiled.metadata,k,None) for k in PROFILES[arm]}
    if actual!=PROFILES[arm]:raise ValueError('original frontend metadata changed')
    binding=read(config['native_binding'])['binary_files']
    safety=getattr(compiled.metadata,'vf_model_frontend_safety',None)
    from .frontend_safety import verify_metadata
    guard_receipt=verify_metadata(safety)
    report_path=choose_bridge_report(out,binary,safety,guard_receipt['parent_launch_context'])
    for report_path in [report_path]:
        report=read(report_path)
        if report.get('object_sha256')!=binary or report.get('returncode')!=0 or not report.get('semantic_retention_gate'):continue
        if report['real_compiler']!=binding['native_compiler']['path']:raise ValueError('native compiler changed')
        files=[report_path,report_path.parent/'original.mlir',report_path.parent/'translated.mlir',
               report_path.parent/'kernel.o',report_path.parent/'bridge_proxy.py.snapshot']
        if sha(files[1])!=report['original_sha256'] or sha(files[2])!=report['translated_sha256'] or sha(files[3])!=binary or sha(files[4])!=binding['bridge']['sha256']:
            raise ValueError('native object/bridge/IR binding changed')
        command=Path(report['upper_compiler_command']);cmd=read(command)
        selected=pilot_arm(config,arm,trace,read(command.parent/'launch_context.json'))
        if sha(command)!=report['upper_compiler_command_sha256'] or cmd['sha256']!=selected['compiler']['sha256'] or cmd['enforced_options']!=selected['flags'] or cmd['proxy_sha256']!=sha(Path(__file__).with_name('proxy.py')):
            raise ValueError('compiler command or actual flags changed')
        if cmd.get('trace_only')!=trace:raise ValueError('trace/performance native mode mixed')
        for flag,value in selected['flags'].items():
            if [v.split('=',1)[1] for v in cmd['argv'] if v.startswith('--'+flag+'=')]!=[value]:
                raise ValueError('native option not uniquely enforced')
        files += [command,*sorted(report_path.parent.glob('*.ll*'))]
        from .native_plan_evidence import anchor_features
        artifacts=[{'path':str(p),'sha256':sha(p),'kind':'compiler_provenance' if p==command else 'native_lowering'} for p in files]
        artifacts=anchor_features(artifacts,binary)
        from .frontend_safety import verify_evidence
        artifacts+=verify_evidence(safety,command,binary)
        record={'version':'model-classified-isolation-v2','profile':arm,'options':actual,
            'model_frontend_safety':safety,
            'frontend_launch_metadata':{'coalesce_factor':int(getattr(compiled.metadata,'coalesce_factor',1) or 1),
                'coalesce_axis':int(getattr(compiled.metadata,'coalesce_axis',-1))},
            'mixed_guard':read(command.parent/'launch_context.json').get('mixed_guard'),'kernel_hash':str(compiled.metadata.hash),'binary_sha256':binary,'trace_only':trace,
            'native_flags':selected['flags'],'compiler_sha256':selected['compiler']['sha256'],
            'artifacts':artifacts}
        path=Path(out)/'executed_kernels'/(binary+'_'+digest(record)+'.json');save(path,record)
        return {'path':str(path),'sha256':sha(path),'binary_sha256':binary,'mixed_guard':record.get('mixed_guard')}
    raise ValueError('actual executed native object has no matching bridge receipt')


def require_configuration(record, profile):
    import os
    from protocol import ROOT,PROFILES
    proof=record.get('configuration_proof',{})
    if proof.get('version')!='model-classified-isolation-v2' or not proof.get('receipts'):
        raise ValueError('new production model object proof required')
    config=read(os.environ['VF_STUDY_CONFIG']);trace=os.environ.get('VF_MODEL_TRACE_ONLY')=='1';selected=effective_arm(config,profile,trace)
    for binding in proof['receipts']:
        verify_bindings([binding]);item=read(binding['path']);verify_bindings(item['artifacts'])
        from .pilot_policy import arm as pilot_arm
        commands=[a for a in item['artifacts']if a.get('kind')=='compiler_provenance'and Path(a['path']).name=='command.json']
        if len(commands)!=1:raise ValueError('ambiguous pilot command')
        selected=pilot_arm(config,profile,trace,read(Path(commands[0]['path']).parent/'launch_context.json'))
        if item['profile']!=profile or item['trace_only']!=trace or item['options']!=PROFILES[profile] or item['native_flags']!=selected['flags'] or item['compiler_sha256']!=selected['compiler']['sha256']:
            raise ValueError('model qualification arm/compiler mismatch')
    if proof['isolation_source_sha256']!=sha(ROOT/'jit_isolation.py'):
        raise ValueError('isolation wrapper changed')
