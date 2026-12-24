"""Reuse frozen held-out builders with all original output/input/pointer guards."""
import hashlib
import json
import sys
from pathlib import Path
from protocol import ROOT, PROFILES
from expanded_contract import HELDOUT_OPERATORS, layout


def prepare(a, r, original_run, legacy_prepare):
    if a.op not in HELDOUT_OPERATORS:
        return legacy_prepare(a, r, original_run)
    import torch
    sys.path.insert(0, str(ROOT / 'runtime'))
    import a5_core_ops as core
    import a5_adapter_common as common
    import a5_basic_ops as basic
    import a5_pointwise_ops as points
    import a5_norm_rope_ops as norms
    contract = layout(a.op, a.m, a.n)
    shape = contract['storage_shape']
    plan = lambda _: [shape] * 100
    core.shape_plan = plan
    common.shape_plan = plan
    common.context.__globals__['shape_plan'] = plan
    basic.shape_plan = points.shape_plan = norms.shape_plan = plan
    core.configure_compile_options(enable_vf_fusion=PROFILES[a.profile]['enable_vf_fusion'],
                                   vf_fusion_mode='ub-aware-max-parallel', vf_merge_level=0)
    module = basic if a.op in basic.OPS else points if a.op in points.OPS else norms
    case = module.build_case(a.op, 'fp16', 1, 'npu:0')
    case['contract']['expanded_shape_contract'] = contract
    captured, binaries = [], []
    from triton.runtime.jit import JITFunction
    def launch(kernel, *args, **kw):
        # These five operators keep their original source-builder launches.
        # Do not impose the unrelated legacy nine-operator override table.
        kw.update(PROFILES[a.profile])
        captured.append((kernel, args, dict(kw)))
        compiled = original_run(kernel, *args, **kw)
        binaries.append(hashlib.sha256(compiled.kernel).hexdigest())
        return compiled
    JITFunction.run = launch
    for tensor in case['outputs'].values():
        value = float('nan') if tensor.is_floating_point() else torch.iinfo(tensor.dtype).min
        tensor.copy_(torch.full(tensor.shape, value, dtype=tensor.dtype, device='cpu'))
    case['fn']()
    torch.npu.synchronize()
    # Retain numerical evidence even when the original correctness gate fails.
    # This is CPU-only, before timing, and does not modify device values.
    r.update(sources=case['sources'], contract=case['contract'], actual_shape=shape,
             launches=[dict(kernel=k.__name__, grid=list(kw['grid']),
                            options={x: y for x, y in kw.items() if isinstance(y, (int, float, str, bool))})
                       for k, _, kw in captured])
    if a.op == 'log_softmax':
        actual = case['outputs']['output'].cpu().double()
        reference = case['refs']['output'].double()
        difference = actual - reference
        r['numerical_diagnostics'] = {
            'scope': 'CPU analysis of unchanged original output; no threshold adjustment',
            'actual_dtype': str(case['outputs']['output'].dtype),
            'row_error_mean': difference.mean(1).tolist(),
            'row_error_range': (difference.max(1).values - difference.min(1).values).tolist(),
            'row_exp_sum': actual.exp().sum(1).tolist(),
            'first_row_input': case['cpu_inputs']['x'][0, :16].double().tolist(),
            'first_row_actual': actual[0, :16].tolist(),
            'first_row_reference': reference[0, :16].tolist(),
            'max_abs_error': float(difference.abs().max())}
        from jit_isolation import proof
        r['configuration_proof'] = proof(Path(a.out))
    def check():
        for key, tensor in case['outputs'].items():
            tol = case.get('output_tolerances', {}).get(key, {})
            actual = tensor.cpu().double()
            assert torch.isfinite(actual).all(), 'OUTPUT_NONFINITE ' + key
            torch.testing.assert_close(actual, case['refs'][key].double(),
                rtol=tol.get('rtol', case.get('rtol', .002)),
                atol=tol.get('atol', case.get('atol', .002)), check_dtype=False)
        for key, tensor in case['device_inputs'].items():
            assert torch.equal(tensor.cpu(), case['cpu_inputs'][key]), 'INPUT_MUTATED ' + key
    check()
    frozen = list(captured)
    assert frozen and len(frozen) == len(binaries)
    from protected_buffers import protect
    guards = protect(case, frozen, binaries, original_run)
    def bench():
        for kernel, args, kw in frozen:
            original_run(kernel, *args, **kw)
    hashes = {k: hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
              for k, t in case['cpu_inputs'].items()}
    for source in case['sources']:
        assert hashlib.sha256(Path(source['path']).read_bytes()).hexdigest() == source['sha256']
    r.update(correctness=True, adapter_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             sources=case['sources'], contract=case['contract'], actual_shape=shape,
             input_hashes=hashes, input_sha256=hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(),
             output_sentinel_validation=guards, necessary_gm_bytes=case['useful_bytes'],
             algorithmic_extra_read_bytes=case['additional_bytes'], elements=a.m * a.n,
             output_names=list(case['outputs']), expanded_shape_contract=contract,
             launches=[dict(kernel=k.__name__, grid=list(kw['grid']),
                            options={x: y for x, y in kw.items() if isinstance(y, (int, float, str, bool))})
                       for k, _, kw in frozen])
    return bench, check
