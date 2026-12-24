"""Restrict multi-pass mixed dot + softmax reduction loops to native P0."""
import ast,textwrap

def guard(src,context):
    tree=ast.parse(textwrap.dedent(src))
    loops=[]
    for block in ast.walk(tree):
        if not isinstance(block,ast.For):continue
        calls=[expr.func.attr for expr in ast.walk(block) if isinstance(expr,ast.Call)
               and isinstance(expr.func,ast.Attribute) and isinstance(expr.func.value,ast.Name)
               and expr.func.value.id=='tl']
        loops.append(calls)
    if (any({'dot','exp','sum','max'}.issubset(row) for row in loops)
        and any(row.count('dot')>=2 and 'exp' in row for row in loops)):
        if context.get('runtime_value_scope',{}).get('kind')=='fixed_model_schedule':
            context['bounded_float_chains']={'dot_counts':[row.count('dot') for row in loops]}
            return
        context['mixed_guard']={'reason':'multi_pass_dot_softmax_dot','dot_counts':[row.count('dot') for row in loops]}
        context['runtime_value_scope']={'kind':'dynamic_runtime','fixed_entry_argument_indices':[],
            'reason':'mixed loop with dot, online normalization and dot accumulation requires native P0'}

