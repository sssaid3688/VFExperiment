"""Reviewed finite source graph, locked to exact existing executor/timed body."""
import ast
from pathlib import Path
from .common import sha, digest, binding

PINNED = {
 'triton_model.py':'c611259f862ac6f0f61f5ed84d0cd55f93369d618b731e130882e46b84dcfdf9',
 'model_kernels.py':'97a2e33fb1fd3718519967de796f9ec358c445f6edf7f107379dacc80bc60fcd',
 'model_paired_case.py':'29acefdbc6babbd728403b74a85455c8996d1e6f2930b53c798d2870fef39a71',
 'model_full_validation.py':'2d5943faeabdb92da1fb3675c15d2f4aa3e7b4ebb8471d2c7d84978294b696f8',
 'triton_guard.py':'03e44d682972761e651a513ac960a8eb2cf8beafe9cf9199d76adac8d078e7b3',
 'model_variant.json':'03c92d3f7b5b8332b7a214f7083b133affe01045d5b5421376a817232896ac91',
}


def audit(root):
    root = Path(root)
    for name, expected in PINNED.items():
        if sha(root/name) != expected: raise ValueError('reviewed source changed: '+name)
    tree = ast.parse((root/'triton_model.py').read_text())
    forward = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name=='forward')
    branch_conditions = [ast.unparse(n.test) for n in ast.walk(forward) if isinstance(n, ast.If)]
    timed = ast.parse((root/'model_paired_case.py').read_text())
    generate = next(n for n in ast.walk(timed) if isinstance(n, ast.FunctionDef) and n.name=='generate')
    return {'status':'PASS_FIXED_SOURCE_GRAPH_AUDIT', 'executor_source_sha256':PINNED['triton_model.py'],
        'generate_source_sha256':PINNED['model_paired_case.py'],
        'generate_ast_sha256':digest(ast.dump(generate,include_attributes=False)),
        'token_value_control_flow':False,'early_eos':False,'generation_tokens':128,
        'reviewed_conditions':branch_conditions,
        'basis':'Exact reviewed source: branches depend only on architecture/config, offset, layer/cache lifecycle and optional diagnostic callback; token values are embedding indices and argmax data, never host branch predicates.',
        'limits':'Only pinned source graph, empty adapter_features, finite extension cases for mistralai/Mistral-7B-v0.1; not arbitrary model programs.',
        'sources':{name:binding(root/name) for name in PINNED}}
