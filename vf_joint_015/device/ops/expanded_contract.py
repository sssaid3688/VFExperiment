"""Explicit coordinate-to-storage contracts; no kernels or math changes."""
import hashlib
import json

OPERATORS = ('silu', 'gelu_tanh', 'swiglu', 'sigmoid', 'relu', 'softmax',
             'log_softmax', 'rmsnorm_affine', 'layernorm', 'residual_layernorm',
             'groupnorm', 'rope', 'sum_reduce', 'embedding')
HELDOUT_OPERATORS = ('sigmoid', 'log_softmax', 'residual_layernorm', 'groupnorm', 'rope')
LEGACY_OPERATORS = tuple(x for x in OPERATORS if x not in HELDOUT_OPERATORS)


def layout(operator, m, n):
    if operator not in OPERATORS or not isinstance(m, int) or not isinstance(n, int) or min(m, n) < 1:
        raise ValueError('invalid explicit operator coordinate')
    result = {'schema': 'vf-expanded-shape-contract-v1', 'operator': operator,
              'coordinate_shape': [m, n], 'coordinate_elements': m * n,
              'cost_fit_eligible': operator not in HELDOUT_OPERATORS,
              'kernel_math_unchanged': True, 'launch_policy': 'unchanged historical rule or unchanged source builder'}
    if operator == 'rope':
        if n % 128:
            raise ValueError('RoPE N must be divisible by fixed head_dim=128')
        result.update(storage_shape=[1, m, n // 128, n // 128, 128],
                      primary_input_elements=2 * m * n,
                      definition='Q and K each [1,M,N/128,128]; NeoX half-split; original FP32 cos/sin caches')
    elif operator == 'groupnorm':
        if n % 8:
            raise ValueError('GroupNorm N must be divisible by fixed channel count=8')
        result.update(storage_shape=[m, 8, 1, n // 8], primary_input_elements=m * n,
                      channels=8, group_count=1, channels_per_group=8, reduction_elements_per_group=n,
                      definition='Original builder uses G=C/8: one group of eight channels, population variance over N values')
    elif operator == 'embedding':
        result.update(storage_shape=[m, 4096, n], primary_input_elements=4096 * n + m,
                      definition='Original fixed 4096-row vocabulary, M int64 indices, output [M,N]')
    else:
        result.update(storage_shape=[m, n], primary_input_elements=m * n,
                      definition='Original two-dimensional builder coordinate; auxiliary inputs/outputs retained separately')
    return result


def bind_new_case(record, contract):
    """Absence of a historical sample is explicit, never represented as a match."""
    if record.get('historical_binding'):
        return record['historical_binding']
    payload = {'shape_contract': contract, 'input_sha256': record['input_sha256'],
               'launch_policy': record['launch_policy'],
               'sources': record.get('sources', []), 'source_sha256': record.get('source_sha256')}
    return {'status': 'EXPLICIT_NEW_CASE_CONTRACT', 'historical_sample_exists': False,
            'contract': payload,
            'sha256': hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest()}
