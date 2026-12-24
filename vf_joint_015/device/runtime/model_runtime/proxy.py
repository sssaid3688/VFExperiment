"""Model native proxy; original frontend A/B options remain unchanged."""
import os,sys,subprocess,time
from pathlib import Path
from .common import read,save,sha,verify_bindings
from .native_proof import effective_arm
from .base_launch import bind_compiler_context
from .native_plan_evidence import capture_delivery


def main():
    config=read(os.environ['VF_STUDY_CONFIG']);verify_bindings(config['bindings'])
    arm=os.environ['VF_PROFILE'];trace=os.environ.get('VF_MODEL_TRACE_ONLY')=='1'
    selected=effective_arm(config,arm,trace);compiler=selected['compiler'];verify_bindings([compiler])
    args=sys.argv[1:]
    if any(x in ('--help','-h','--help-hidden','--version') for x in args):
        return subprocess.call([compiler['path'],*args])
    managed=set().union(*(set(v['flags']) for v in config['arms'].values()))|{'vf-cost-profile'}
    managed.update(config.get('managed_options',[]))
    args=[x for x in args if x.split('=',1)[0] not in {'--'+k for k in managed}]
    from .pilot_policy import arm as pilot_arm
    source=read(os.environ['VF_PLAN_CONTEXT_SOURCE'])
    selected=pilot_arm(config,arm,trace,source)
    args += ['--'+k+'='+v for k,v in sorted(selected['flags'].items())]
    args += ['--mlir-print-ir-before=vf-fusion','--mlir-print-ir-after=vf-fusion']
    folder=Path(os.environ['VF_CASE_DIR'])/'compiler'/str(time.time_ns());folder.mkdir(parents=True)
    context=bind_compiler_context(args,compiler,folder)
    args += ['--vf-plan-launch-context='+str(context),'--vf-plan-feature-output='+str(folder/'features.json'),'--vf-plan-output-dir='+str(folder/'plans')]
    save(folder/'command.json',{'binary':compiler['path'],'sha256':compiler['sha256'],
        'argv':args,'profile':arm,'enforced_options':selected['flags'],'proxy_sha256':sha(__file__),'trace_only':trace,
        'submitted_launch_context':{'path':str(context),'sha256':sha(context)}})
    env=os.environ.copy();env['VF_COMPILER_COMMAND_PATH']=str(folder/'command.json');env['BISHENG_INSTALL_PATH']=config['bridge_bin']
    run=subprocess.run([compiler['path'],*args],env=env,capture_output=True,timeout=config.get('compile_timeout_seconds',1800))
    (folder/'stdout.txt').write_bytes(run.stdout);(folder/'passes.mlir').write_bytes(run.stderr)
    if run.returncode==0:capture_delivery(folder)
    save(folder/'result.json',{'returncode':run.returncode});sys.stdout.buffer.write(run.stdout);sys.stderr.buffer.write(run.stderr)
    return run.returncode

if __name__=='__main__':raise SystemExit(main())
