"""Capture real Triton compilation/launch context without changing kernel math.

The compile hook runs only on a JIT miss. The caller retains the existing cache
and run method. A callable grid is evaluated once and its exact value is reused
by the original launcher. No device calculation is added by this module.
"""
import contextlib
import functools
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import struct
import threading

_current = threading.local()
_fixed_calls = {}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''): h.update(block)
    return h.hexdigest()


def save_once(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False,
                          allow_nan=False) + '\n').encode()
    if path.exists():
        if path.read_bytes() != payload: raise ValueError('immutable launch context collision')
    else:
        path.write_bytes(payload)


def describe(value):
    if value is None or isinstance(value, (bool, int, str)): return value
    if isinstance(value, float):
        if not math.isfinite(value): raise ValueError('nonfinite runtime scalar')
        return value
    if isinstance(value, (tuple, list)): return [describe(v) for v in value]
    if hasattr(value, 'shape') and hasattr(value, 'dtype') and callable(getattr(value, 'stride', None)):
        return {'kind': 'tensor', 'shape': list(value.shape), 'stride': list(value.stride()),
                'dtype': str(value.dtype), 'storage_offset': int(value.storage_offset())}
    # Triton dtype constants have stable names, not process-local repr addresses.
    if type(value).__module__.startswith('triton') and isinstance(getattr(value, 'name', None), str):
        return {'kind': 'triton_type', 'name': value.name}
    raise TypeError('unsupported launch value: ' + type(value).__name__)


def canonical_grid(grid):
    values = list(grid)
    if not 1 <= len(values) <= 3 or any(type(v) is not int or v <= 0 for v in values):
        raise ValueError('launch grid must contain 1..3 positive integers')
    return values + [1] * (3 - len(values))


class GridOnce:
    def __init__(self, source):
        self.source, self.value = source, None

    def __call__(self, bound):
        if self.value is None:
            self.value = canonical_grid(self.source(bound) if callable(self.source) else self.source)
        return tuple(self.value)


def scalar_abi_value(value, typename):
    if typename in ('fp32', 'f32'):
        return struct.unpack('<f', struct.pack('<f', float(value)))[0]
    if typename in ('fp64', 'f64'): return float(value)
    if typename == 'i1': return int(bool(value))
    match = re.fullmatch(r'([iu])(8|16|32|64)', typename)
    if match:
        v, bits = int(value), int(match[2]); signed = match[1] == 'i'
        lower, upper = (-(1 << (bits-1)), (1 << (bits-1))-1) if signed else (0, (1 << bits)-1)
        if not lower <= v <= upper: raise ValueError('runtime scalar outside native ABI range')
        return v
    raise ValueError('unsupported native scalar type: ' + typename)


def assemble_context(entrypoint, signature, constants, bound, grid, bindings, source_sha256):
    """ABI expectation; the native exporter must verify actual entry arguments."""
    grid = canonical_grid(grid)
    runtime, scalars = [], {}
    for name, ty in signature.items():
        if name in constants: continue
        index = len(runtime) + 2
        item = {'name': name, 'type': ty, 'entry_argument_index': index}
        runtime.append(item)
        if not ty.startswith('*'):
            scalars[str(index)] = scalar_abi_value(bound[name], ty)
    for dimension, value in enumerate(grid):
        scalars[str(2 + len(runtime) + dimension)] = value
    launch = {'entrypoint': entrypoint, 'grid': grid,
              'arguments': {k: describe(v) for k, v in bound.items()},
              'constants': {k: describe(v) for k, v in constants.items()},
              'source_sha256': source_sha256}
    return {'schema': 'vf-plan-launch-context-v2', 'entrypoint': entrypoint,
            'grid': grid, 'logical_grid': grid, 'scalar_arguments': scalars,
            'runtime_abi_signature': runtime,
            'abi': {'variant': 'ascend950-simd-sync-workspace-runtime-grid-v1',
                    'prefix_roles': ['sync_block_lock', 'workspace'],
                    'runtime_signature': runtime, 'suffix_types': ['i32', 'i32', 'i32'],
                    'entry_argument_count': 2 + len(runtime) + 3,
                    'requires_native_entry_verification': True,
                    'source_bindings': bindings['frontend']['binding_files']},
            'coalesce_factor': 1, 'launch_signature': launch,
            'frontend': bindings['frontend'], 'cann': bindings['cann'],
            'runtime_hardware': bindings['runtime_hardware']}


@functools.lru_cache(None)
def runtime_bindings():
    import triton
    jit, compiler, ascend_compiler, ascend_driver, utils = [importlib.import_module(name) for name in
        ['triton.runtime.jit', 'triton.compiler.compiler', 'triton.backends.ascend.compiler',
         'triton.backends.ascend.driver', 'triton.backends.ascend.utils']]
    if utils.triton_support_ffts():
        raise ValueError('current launch ABI audit requires Ascend950 without FFTS argument')
    paths = [Path(module.__file__).resolve() for module in
             [jit, compiler, ascend_compiler, ascend_driver, utils]]
    # Linked device code is part of the frontend/compiler identity, too.
    # A stable path alone does not establish that libdevice is unchanged.
    paths.append(Path(ascend_compiler.__file__).resolve().parent / 'lib/libdevice.10.bc')
    front = {str(path): file_sha(path) for path in paths}
    npu = ascend_driver.NPUUtils()
    hardware = {'vector_core_count': int(npu.get_aivector_core_num()),
                'cube_core_count': int(npu.get_aicore_num()),
                'source': 'same NPUUtils runtime getters used by the current Ascend launcher; one capture per process',
                'auto_map_parallel_blocks': bool(utils._is_auto_map_parallel_blocks_enabled())}
    native = Path('@VF_CANN_ROOT@/bin/hivmc-a5').resolve()
    library = Path('@VF_CANN_ROOT@/tools/bishengir/lib')
    cann_files = {str(path.resolve()): file_sha(path) for path in [native] +
                  [library / ('meta_op.' + stem + '.c310.bc')
                   for stem in ('aiv', 'aic', 'mix.aiv', 'mix.aic')]}
    return {'frontend': {'identity': 'triton-' + triton.__version__ + ':' + digest(front),
                         'binding_files': front},
            'cann': {'identity': 'cann-9.1.0-beta.3:' + digest(cann_files),
                     'binding_files': cann_files},
            'runtime_hardware': hardware}


@contextlib.contextmanager
def capture_call(kernel, args, kwargs):
    old = getattr(_current, 'call', None)
    wrapped = dict(kwargs)
    if kwargs.get('grid') is not None:
        wrapped['grid'] = GridOnce(kwargs['grid'])
    token = (os.environ.get('VF_CASE_DIR'), kernel)
    if token in _fixed_calls:
        expected = _fixed_calls[token]
        options = {k:v for k,v in wrapped.items() if k not in ('grid', 'warmup')}
        bound, *_ = kernel.binder(*args, **options)
        for item in expected['runtime_abi_signature']:
            if item['type'].startswith('*'): continue
            index = str(item['entry_argument_index'])
            if scalar_abi_value(bound[item['name']], item['type']) != expected['scalar_arguments'][index]:
                raise RuntimeError('fixed-call closure runtime scalar changed: ' + item['name'])
        if list(wrapped['grid'](bound)) != expected['grid']:
            raise RuntimeError('fixed-call closure launch grid changed')
    _current.call = {'kernel': kernel, 'args': args, 'kwargs': wrapped}
    try:
        yield wrapped
    finally:
        _current.call = old


def fixed_scope_from_case(context, config_path, case_path, output_dir, capture_guard_active=True):
    """Seal the actual fixed operator job and the audited frozen-call wrappers.

    This contract is never inferred for a whole model or a changing KV cache.
    The runner must explicitly declare its fixed-operator policy. Original job
    and wrapper hashes stay bound, so a scope flag alone is insufficient.
    """
    config_path, case_path = Path(config_path), Path(case_path)
    config, case = json.loads(config_path.read_text()), json.loads(case_path.read_text())
    if config.get('launch_value_policy') != 'fixed_operator_case':
        return {'kind': 'dynamic_runtime', 'fixed_entry_argument_indices': [], 'source_bindings': {}}
    if case.get('dtype') != 'float16' or not isinstance(case.get('shape'), list) or len(case['shape']) != 2:
        raise RuntimeError('fixed operator scope lacks a two-dimensional case contract')
    workspace = Path(config['adapter_settings']['workspace']).resolve()
    out = Path(output_dir).resolve()
    if not out.is_relative_to(Path(config['output_root']).resolve()):
        raise RuntimeError('fixed-case scope outside the sealed queue workspace')
    files = [config_path, case_path, Path(__file__), Path(config['adapter']['path'])]
    files += [workspace/name for name in ['core_case.py','extension_prepare.py','jit_isolation.py']]
    files += [workspace/name for name in ['expanded_extension.py','expanded_contract.py'] if (workspace/name).is_file()]
    expected = {item['path']:item['sha256'] for item in
                [*config['bindings'], *config['adapter_settings']['workspace_bindings']]}
    for path in files:
        if str(path) in expected and file_sha(path) != expected[str(path)]:
            raise RuntimeError('fixed-call source binding changed: ' + str(path))
    bindings = {str(path.resolve()):{'path':str(path.resolve()), 'sha256':file_sha(path)} for path in files}
    indices = [item['entry_argument_index'] for item in context['runtime_abi_signature']
               if not item['type'].startswith('*')]
    contract = {'schema':'vf-fixed-operator-call-contract-v2', 'case':case,
        'launch_signature':context['launch_signature'],
        'scalar_arguments':{str(i):context['scalar_arguments'][str(i)] for i in indices},
        'source_bindings':bindings, 'capture_guard_active':capture_guard_active,
        'basis':'audited core/extension preparation freezes kernel,args,kwargs into bench closure; per-case/per-arm cache isolation; scalar/grid invariance checked before cached calls',
        'measurement_scope':'one fixed operator case; never a model Decode value range'}
    path = out / 'launch_contracts' / (digest(contract) + '.json'); save_once(path,contract)
    bindings[str(path)] = {'path':str(path), 'sha256':file_sha(path)}
    return {'kind':'fixed_call_closure','fixed_entry_argument_indices':indices,
            'contract_path':str(path),'contract_sha256':file_sha(path),
            'source_bindings':bindings, 'capture_guard_active':capture_guard_active}


def install():
    from triton.runtime.jit import JITFunction
    if not hasattr(JITFunction, '_vf_plan_original_do_compile'):
        JITFunction._vf_plan_original_do_compile = JITFunction._do_compile
    JITFunction._do_compile = compile_with_context


def compile_with_context(kernel, key, signature, device, backend, target, constants, options, attrs, warmup):
    from triton.runtime.jit import JITFunction
    call = getattr(_current, 'call', None)
    if call is None or call['kernel'] is not kernel:
        raise RuntimeError('classified-v2 compilation lacks its actual launch context')
    if getattr(options, 'force_simt_only', False):
        raise RuntimeError('SIMT-only ABI is outside the qualified launch-context path')
    kwargs = {k: v for k, v in call['kwargs'].items() if k not in ('grid', 'warmup')}
    bound, _, _, _, _ = kernel.binder(*call['args'], **kwargs)
    grid = call['kwargs'].get('grid')
    if grid is None: raise RuntimeError('compile-only launch lacks a concrete grid')
    context = assemble_context(kernel.__name__, signature, constants, bound, grid(bound),
                               runtime_bindings(), hashlib.sha256(kernel.src.encode()).hexdigest())
    context['hook_sha256'] = file_sha(__file__)
    config_path = os.environ.get('VF_STUDY_CONFIG')
    case_path = Path(os.environ['VF_CASE_DIR']).parent / 'job.json'
    if config_path and case_path.is_file():
        context['runtime_value_scope'] = fixed_scope_from_case(
            context, config_path, case_path, os.environ['VF_CASE_DIR'])
    else:
        context['runtime_value_scope'] = {'kind':'dynamic_runtime', 'fixed_entry_argument_indices':[], 'source_bindings':{}}
    if context['runtime_value_scope']['kind'] == 'fixed_call_closure':
        _fixed_calls[(os.environ['VF_CASE_DIR'], kernel)] = context
    folder = Path(os.environ['VF_CASE_DIR']) / 'launch_contexts'
    path = folder / (digest(context) + '.json'); save_once(path, context)
    previous = os.environ.get('VF_PLAN_CONTEXT_SOURCE')
    os.environ['VF_PLAN_CONTEXT_SOURCE'] = str(path)
    try:
        compiled = JITFunction._vf_plan_original_do_compile(
            kernel, key, signature, device, backend, target, constants, options, attrs, warmup)
        if compiled is not None:
            if hasattr(compiled, 'result'):
                raise RuntimeError('asynchronous compilation is not qualified by this capture hook')
            if int(getattr(compiled.metadata, 'coalesce_factor', 1) or 1) != 1:
                raise RuntimeError('unexpected grid coalescing violates fixed launch policy')
        return compiled
    finally:
        if previous is None: os.environ.pop('VF_PLAN_CONTEXT_SOURCE', None)
        else: os.environ['VF_PLAN_CONTEXT_SOURCE'] = previous


def bind_compiler_context(args, compiler, folder):
    """Called by the experiment proxy after actual args have been finalized."""
    source = Path(os.environ['VF_PLAN_CONTEXT_SOURCE'])
    context = json.loads(source.read_text())
    inputs = [Path(arg) for arg in args if not arg.startswith('-') and
              arg.endswith('.mlir') and Path(arg).is_file()]
    if len(inputs) != 1: raise ValueError('cannot identify unique actual compiler input')
    source_ir = inputs[0].read_bytes()
    input_copy = Path(folder) / 'compiler_input.mlir'; input_copy.write_bytes(source_ir)
    context['compiler_input_sha256'] = hashlib.sha256(source_ir).hexdigest()
    context['compiler_executable_sha256'] = compiler['sha256']
    context['capture_source'] = {'path': str(source), 'sha256': file_sha(source)}
    text = source_ir.decode()
    modes = set(re.findall(r'\bmix_mode\s*=\s*"([^"]+)"', text))
    loop_enabled = any(a in ('--enable-auto-blockify-loop', '--enable-auto-blockify-loop=true') for a in args)
    product = math.prod(context['grid'])
    hardware = context['runtime_hardware']
    if modes in ({'aiv'}, {'aic'}):
        core_key = 'vector_core_count' if modes == {'aiv'} else 'cube_core_count'
        if loop_enabled and not hardware['auto_map_parallel_blocks']:
            raise ValueError('compiler/launcher automatic block mapping mismatch')
        physical = min(product, hardware[core_key]) if loop_enabled else product
        context['physical_program_count'] = physical
        context['physical_program_count_derivation'] = {
            'logical_grid_product': product, 'actual_auto_blockify_argument': loop_enabled,
            'mix_mode': next(iter(modes)), 'runtime_core_count': hardware[core_key],
            'method': 'current compiler.py emits enable-auto-blockify-loop iff launcher caps blockNum; source hashes pinned',
            'requires_native_target_and_pipeline_verification': True}
    else:
        context['physical_program_count'] = None
        context['physical_program_count_derivation'] = {'unknown': 'mixed or absent native core mode'}
    context['launch_signature']['physical_program_count'] = context['physical_program_count']
    path = Path(folder) / 'launch_context.json'; save_once(path, context)
    return path
