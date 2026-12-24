"""Explicit fixed-candidate mechanism pilot; no learned cost-model claim."""
import copy

def arm(config, name, trace=False, context=None):
    selected=copy.deepcopy(config['arms'][name]);flags=selected['flags']
    if config.get('experiment_role')!='MODEL_FIXED_STAGED_MECHANISM_PILOT':
        raise ValueError('wrong pilot configuration')
    # Preserve the model runtime's existing conservative scope restriction.
    # Geometry-ineligible and frontend index-guarded kernels execute genuine P0.
    scope=(context or {}).get('runtime_value_scope',{})
    guarded=(context or {}).get('model_frontend_safety',{}).get('applied',False)
    if trace or name=='A' or guarded or scope.get('kind')!='fixed_model_schedule':
        flags.update({'enable-vf-fusion':'false','vf-plan-candidate':'p0'})
    else:
        flags.update({'enable-vf-fusion':'true','vf-plan-candidate':'staged'})
    flags['vf-optimization-policy']='classified-v2'
    flags.pop('vf-cost-profile',None)
    return selected

def permit(release, binding, mode):
    if release['binding']!=binding or mode not in ('gate','trace','qualify','paired'):
        raise ValueError('pilot release identity/mode changed')
    if release.get('scope')!='EXTENSION_FIXED_STAGED_6_SHAPES':
        raise ValueError('invalid pilot release')
    from .common import verify_bindings
    verify_bindings([release['pilot_plan']])

def changed(proof):
    """Direct forced-plan evidence used by existing warmup admission."""
    from .common import read,verify_bindings
    binaries=set();transformed=set();receipts=[]
    for binding in proof['receipts']:
        verify_bindings([binding]);execution=read(binding['path'])
        binaries.add(execution['binary_sha256'])
        for item in execution['artifacts']:
            if item.get('kind')!='native_plan_receipt':continue
            verify_bindings([item]);a=read(item['path'])
            if a.get('object_sha256')!=execution['binary_sha256']:
                raise ValueError('candidate proof object differs from execution')
            p=a.get('plan',{})
            if p.get('id')=='staged' and p.get('transform_count',0)>0:
                transformed.add(execution['binary_sha256']);receipts.append(item)
    return binaries,transformed,receipts
