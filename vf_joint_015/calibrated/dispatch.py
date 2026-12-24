#!@VF_VENV@/bin/python
"""VF-015. Compile one instrumented candidate for the pre-timing selector."""
import math, os, sys, subprocess, time, shutil
from pathlib import Path
D = Path(__file__).resolve().parent
sys.path[:0] = [str(D),os.environ['VF_STUDY_ROOT']]
import qc, cost
from model_runtime.common import read, save, sha, verify_bindings
from model_runtime.base_launch import bind_compiler_context

def main():
    cfg = read(os.environ['VF_STUDY_CONFIG'])
    compiler = cfg['arms'][os.environ['VF_PROFILE']]['compiler']
    args = sys.argv[1:]
    if any(x in ('--help','-h','--help-hidden','--version') for x in args):
        return subprocess.call([compiler['path'],*args])
    assert __debug__ and compiler['sha256']==qc.HASH and os.environ['VF_PROFILE'] in ('A','B')
    verify_bindings(cfg['bindings'])
    verify_bindings([compiler])
    policy=cfg['selection']
    assert policy in ('fixed','p0','parallel','structure','pre','matched','wide','compact')
    out=Path(os.environ['VF_CASE_DIR'])
    assert out.name==policy
    src=read(os.environ['VF_PLAN_CONTEXT_SOURCE'])
    assert src['runtime_value_scope']['kind']=='fixed_call_closure'
    managed=set(cfg['managed_options'])|set(qc.flags('staged'))|{'vf-cost-profile','vf-fusion-cost-profile'}
    args=[x for x in args if x.split('=',1)[0] not in {'--'+k for k in managed}]
    idx=args.index('-o')+1
    target=Path(args[idx])
    assert args.count('-o')==1 and target.name=='kernel'
    source_hash=sha(args[0])
    objects={}
    runs={}
    def build(plan):
        folder=out/'compiler'/plan
        folder.mkdir(parents=True)
        opts=qc.flags(plan)
        argv=args.copy()
        tmp=target.parent/('vf015-'+plan)
        tmp.mkdir()
        argv[idx]=str(tmp/'kernel')
        argv+=['--'+k+'='+v for k,v in sorted(opts.items())]
        argv+=['--mlir-print-ir-before=vf-fusion','--mlir-print-ir-after=vf-fusion']
        assert sha(argv[0])==source_hash
        ctx=bind_compiler_context(argv,compiler,folder)
        argv+=['--vf-plan-launch-context='+str(ctx),'--vf-plan-feature-output='+str(folder/'features.json'),
               '--vf-plan-output-dir='+str(folder/'plans')]
        save(folder/'command.json',dict(binary=compiler['path'],sha256=compiler['sha256'],argv=argv,
             profile=os.environ['VF_PROFILE'],enforced_options=opts,proxy_sha256=sha(__file__),trace_only=False,
             submitted_launch_context=dict(path=str(ctx),sha256=sha(ctx))))
        env=dict(os.environ,VF_COMPILER_COMMAND_PATH=str(folder/'command.json'),BISHENG_INSTALL_PATH=cfg['bridge_bin'])
        start=time.perf_counter_ns()
        proc=subprocess.run([compiler['path'],*argv],capture_output=True,env=env,timeout=300)
        duration=(time.perf_counter_ns()-start)/1e6
        (folder/'stdout.txt').write_bytes(proc.stdout)
        (folder/'passes.mlir').write_bytes(proc.stderr)
        save(folder/'result.json',dict(returncode=proc.returncode))
        if proc.returncode:
            sys.stderr.buffer.write(proc.stderr[-3500:])
            raise RuntimeError('candidate compilation failed: '+plan)
        for suffix in ['.o','.json','_reloc.o']:
            path=tmp/('kernel'+suffix)
            if path.exists():shutil.copyfile(path,folder/path.name)
        obj=folder/'kernel.o'
        fp=folder/'features.json'
        f=read(fp)
        artifact=read(folder/'features.json.artifact.json')
        rejection=None
        support=folder/'features.json.support.json'
        if support.exists():
            record=read(support)
            # A support rejection returns a P0 object carrying the requested plan id.
            # Preserve the receipt. Never admit that object to ranking or dispatch.
            assert plan!='staged' and record['schema']=='vf-candidate-support-rejection-v1'
            assert record['requested_candidate']==plan and record['fallback_completed'] and record['p0_fallback']
            assert record['object_sha256']==sha(obj) and record['transform_count']==0
            assert record['rejected_ir']['sha256']==sha(folder/'features.json.rejected.mlir')
            assert record['common_p0_ir']['sha256']==sha(folder/'features.json.p0-common.mlir')
            rejection=record['support_rejection']
            assert rejection['candidate']==plan and rejection['reason']
        assert artifact['plan']['id']==('P0' if plan=='p0' else plan) and artifact['returncode']==0 and artifact['feature_artifacts_bound']
        assert artifact['plan']['resource_gate'] and artifact['plan']['semantic_gate']
        assert not artifact['failure'] and not artifact['identity_failure']
        assert artifact['object_sha256']==sha(obj)==artifact['plan']['executed_binary_sha256']
        assert f['low_level_ir_sha256']==sha(folder/'features.json.mlir') and f['launch_context_sha256']==sha(ctx)
        assert artifact['plan']['features']==f['features']
        ev=f['feature_evidence']
        verified=f['native_launch_abi_verified'] and not ev['unknown_features'] and all(ev[k] for k in
          ['execution_weighted','loop_multiplicity_verified','runtime_launch_geometry_scope_verified','runtime_value_scope_verified'])
        runs[plan]=proc
        objects[plan]=dict(sha256=sha(obj),feature_sha256=sha(fp),domain=f['domain'],features=f['features'],
             feature_evidence=ev,verified=verified and rejection is None,support_rejection=rejection,
             transforms=f['transform_count'],backend_ms=duration,
             context_sha256=sha(ctx),initial_ir=f['initial_provenance']['initial_ir_sha256'])
        return f['initial_provenance']['class']
    plan=cfg['explicit_plan']
    category=build(plan)
    decision=dict(selected=plan,reason='instrumented candidate',scores={})
    score_us=0
    k=decision['selected']
    assert k in objects
    winner=out/'compiler'/k
    for suffix in ['.o','.json','_reloc.o']:
        path=winner/('kernel'+suffix)
        if path.exists():
            dst=Path(str(target)+suffix)
            assert not dst.exists()
            shutil.copyfile(path,dst)
    delivered=sha(str(target)+'.o')
    assert delivered==objects[k]['sha256']
    save(out/'selection.json',dict(policy=policy,objects=objects,decision=decision,score_us=score_us,
         delivered=delivered,category=category,common_ir_sha256=source_hash,model_sha256=sha(cost.__file__)))
    sys.stdout.buffer.write(runs[k].stdout)
    sys.stderr.buffer.write(runs[k].stderr)
    return 0
if __name__=='__main__':raise SystemExit(main())
