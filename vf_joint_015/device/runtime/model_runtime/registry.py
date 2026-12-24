"""Six fixed checkpoints and architecture gates; no device imports."""
import struct
import hashlib

MODELS = {'mistral': ('mistralai/Mistral-7B-v0.1', 'mistral')}
def cases():
    return [{'model': m, 'batch': b, 'prompt': s, 'generate': 128, 'dtype': 'float16'}
            for m in MODELS for b in (1, 4) for s in (128, 512, 1024)]


def token_sha(ids):
    return hashlib.sha256(b''.join(struct.pack('<q', int(v)) for v in ids)).hexdigest()


def validate_config(model, cfg):
    if model not in MODELS or cfg.get('model_type') != MODELS[model][1]:
        raise ValueError('checkpoint architecture does not match frozen model ID')
    h, heads = cfg['hidden_size'], cfg['num_attention_heads']
    if h % heads or h // heads not in (64, 128):
        raise ValueError('unsupported original attention head dimension')
    if cfg['num_hidden_layers'] <= 0 or cfg['max_position_embeddings'] < 1152:
        raise ValueError('invalid layers or insufficient fixed-generation capacity')
    if cfg.get('model_type') == 'opt':
        if cfg.get('word_embed_proj_dim', h) != h:
            raise ValueError('original executor has no OPT project_in/project_out')
        if not cfg.get('do_layer_norm_before', True) or cfg.get('activation_function') != 'relu':
            raise ValueError('original executor requires pre-LN OPT with ReLU')
        if cfg.get('layer_norm_elementwise_affine', True) is not True:
            raise ValueError('original OPT normalization has affine parameters')
        if cfg.get('remove_final_layer_norm', False):
            raise ValueError('original executor includes final LayerNorm')
    else:
        kv = cfg.get('num_key_value_heads', heads)
        if heads % kv or cfg.get('hidden_act', 'silu') != 'silu':
            raise ValueError('unsupported GQA or activation')
        if cfg.get('use_sliding_window', False):
            raise ValueError('active sliding-window execution is not implemented')
        # Mistral's historical declared window exceeds every frozen case.
        if cfg.get('sliding_window') and cfg['sliding_window'] < 1152:
            raise ValueError('fixed case exceeds original full-attention equivalence')
    return {'model_type': cfg['model_type'], 'hidden_size': h,
            'layers': cfg['num_hidden_layers'], 'heads': heads,
            'head_dimension': h // heads, 'dtype': 'float16',
            'source_config_dtype': cfg.get('torch_dtype'),
            'reference_cast': 'same checkpoint explicitly loaded as FP16',
            'device_qualified': False}
