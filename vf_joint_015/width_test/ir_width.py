"""Offline IR audit for the two VF-015 causal-prefill width archives. Writes ir_width.csv only."""
import ast
import csv
import math
import re
import sys
from collections import Counter, defaultdict

sys.dont_write_bytecode = True
import probe_audit as p

EXTRA = "61d058f9803fb81c7d3de99c7949eb0144688528b32384b60a51423658113e14"


def cube(data, bm, d):
    """Check the archived AIC loop nest using SSA dependencies. Line numbers start at 1."""
    lines = [''] + data.decode().splitlines()
    start, = (i for i,x in enumerate(lines) if 'func.func @causal_attention_mix_aic(' in x)
    end = next(i for i,x in enumerate(lines) if i > start and 'func.func ' in x)
    module, = (i for i,x in enumerate(lines) if 'module attributes {' in x)
    assert 'hacc.target<"Ascend950PR_9579">' in lines[module]
    assert '"CUBE_CORE_COUNT", 28 : i32' in lines[module]
    assert '"VECTOR_CORE_COUNT", 56 : i32' in lines[module]
    def find(pattern):
        return [(i,m.groups()) for i in range(start,end) if (m:=re.search(pattern,lines[i]))]
    def one(pattern):
        item, = find(pattern)
        return item
    constants = {a:int(v) for _,(a,v) in find(r'(%\d+) = llvm.mlir.constant\((\d+) : (?:index|i32|i64)\)')}
    for _,(a,v) in find(r'(%\d+) = builtin.unrealized_conversion_cast (%\d+) '):
        if v in constants:
            constants[a] = constants[v]
    mul,(bh,) = one(r'(%\d+) = llvm.mul %arg8, %arg9 ')
    _,(tasks,) = one(r'(%\d+) = llvm.mul '+bh+r', %arg10 ')
    _,(idx,) = one(r'(%\d+) = hivm.hir.get_block_idx ')
    _,(pid0,) = one(r'(%\d+) = llvm.trunc '+idx+r' ')
    outer,(stride,) = one(r'scf.for %arg11 = '+pid0+r' to '+tasks+r' step (%\d+) ')
    n = constants[stride]
    assert n == 28
    stride_line,_ = one(stride+r' = llvm.mlir.constant\(28 : i32\)')
    div,(quotient,) = one(r'(%\d+) = llvm.sdiv %arg11, '+bh+r' ')
    _,(qblock,) = one(r'(%\d+) = llvm.srem '+quotient+r', %arg10 ')
    bound,_ = one(r'llvm.intr.smin\(%arg7,')
    # probe_audit.ir_stats verifies the remaining SSA chain and constants (1,BM,63,64).
    assert 'llvm.add '+qblock+', ' in lines[bound-3]
    u = lines[bound+2].split()[0]
    inner = find(r'scf.for %arg12 = (%\d+) to (%\d+) step (%\d+) iter_args')
    assert len(inner) == 2
    for (i,(lo,hi,step)),drain in zip(inner,(2,3)):
        _,(delta,) = one(hi+r' = llvm.add '+u+r', (%\d+) ')
        assert (constants[lo], constants[step], constants[delta]) == (0,1,drain)
    guard = find(r'llvm.icmp "slt" %arg13, '+u+r' ')
    assert len(guard) == 2
    calls = find(r'func.call @mma_tile_half_to_float(_tb)?\(([^)]+)\)')
    assert [tag for _,(tag,_) in calls] == ['_tb','_tb',None]
    for _,(tag,args) in calls:
        shape = tuple(constants[v.strip()] for v in args.split(',')[3:6])
        assert shape == ((bm,d,64) if tag else (bm,64,d)),shape
    assert outer < div < bound < inner[0][0] < guard[0][0] < calls[0][0] < inner[1][0] < guard[1][0] < calls[1][0] < calls[2][0]
    operands = find(r'memref.extract_strided_metadata %arg(\d+) ')
    loads = find(r'func.call @nd2nz_half\(.*address_space<gm>.*address_space<cbuf>')
    assert len(loads) == 4 and [a for _,(a,) in operands] == ['2','3','3','4']
    left = outer
    for (meta,_),(copy,_),right in zip(operands,loads,[inner[0][0],*(i for i,_ in calls)]):
        assert left < meta < copy < right
        left = right
    line_ids = lambda pairs:'|'.join(str(i) for i,_ in pairs)
    return dict(target_line=module, stride_line=stride_line, grid_product_line=mul, grid_stride_line=outer,
                query_div_line=div, aic_min_line=bound, inner_loop_lines=line_ids(inner),
                guard_lines=line_ids(guard), mma_lines=line_ids(calls), cube_stride=n,
                source_buffer_lines=line_ids(operands), nd2nz_lines=line_ids(loads))


def analyze(files, r, arm):
    path, = (x for x in files if x.startswith(r['case']+'/'+arm+'/compiler/') and x.endswith('/features.json.mlir'))
    data = files[path]
    native = lambda name:r[arm+'_'+name]
    assert p.sha(data) == native('ir_sha256')
    bm = 16 if arm == 'A' else r['BM']
    b,s,h,d = (r[k] for k in ('B','S','HQ','D'))
    static = cube(data,bm,d)
    n = static['cube_stride']
    t = b*h*math.ceil(s/bm)
    u = [math.ceil(min(s,(i//(b*h)+1)*bm)/64) for i in range(t)]
    visits = sum(u)
    # Source-level K, K, V operands. Exclude masked KV rows. No cache or bus assumptions.
    kv_bytes = 3 * d * 2 * sum(min(s,m*64) for m in u)
    loads = [sum(u[i::n]) for i in range(n)]
    waves = math.ceil(t/n)
    assert (t,visits,waves) == tuple(native(k) for k in ('tasks','visits','waves'))
    assert sum(loads) == visits
    # For the examined D=64/128 layouts the vector term always dominates.
    per = 125+24*bm
    span = math.ceil(s/64)*per
    mean = visits*per/n
    tail = 0.35*span*(waves-t/n)
    assert mean >= span and math.isclose(mean+tail,r[f'score_{bm}'],rel_tol=1e-12)
    return dict(**{k:r[k] for k in ('layout','HQ','HK','D','B','S')},pair_width=r['BM'],arm=arm,BM=bm,
                median_us=r[arm+'_us'],paired_gain_over_16=r['speedup_x'] if arm=='B' else 1,
                grid=native('grid'),tasks=t,waves=waves,last_wave_tasks=(t-1)%n+1,
                visits_per_pass=visits,issued_row_tiles=visits*bm,aic_inner_iterations=2*visits+5*t,
                kv_logical_bytes=kv_bytes,q_logical_bytes=b*h*s*d*2,
                visits_min=min(loads),visits_max=max(loads),mean_over_max=visits/(n*max(loads)),
                visits_histogram='|'.join(f'{k}x{v}' for k,v in sorted(Counter(loads).items())),
                visits_by_block='|'.join(map(str,loads)),service_per=per,service_average=mean,
                service_span=span,service_tail=tail,service_score=mean+tail,
                **{k:native(k) for k in ('transforms','vf_sites','vldsx1','vstsx1','bound_lines')},
                **static,archive_sha256=r['archive_sha256'],member=path,ir_sha256=native('ir_sha256'),
                text_sha256=native('text_sha256'),object_sha256=native('object_sha256'))


def main():
    if not __debug__:
        raise SystemExit('Run without -O')
    base,h = p.archive(p.ROOT/'width_probe.tar.gz',p.BASE_HASH)
    extra,j = p.archive(p.ROOT/'width_mha32_final.tar.gz',EXTRA)
    source = base['candidate_plugin.py'].decode()
    fn, = (x for x in ast.parse(source).body if isinstance(x,ast.FunctionDef) and x.name=='causal_attention')
    src = p.sha((ast.get_source_segment(source,fn)+'\n').encode())
    records = p.audit(base,h,src)+p.audit(extra,j,src,True)
    groups = defaultdict(list)
    for r in records:
        groups[r['layout'],r['B'],r['S']].append(r)
    assert len(groups)==9 and len(records)==18
    rows = []
    for coord,group in sorted(groups.items()):
        pair = sorted(group,key=lambda r:r['BM'])
        assert [r['BM'] for r in pair] == [32,64]
        for k in ('Q','K','V','output','A_text','A_object','A_ir'):
            assert pair[0][k+'_sha256'] == pair[1][k+'_sha256'],(coord,k)
        for r in pair:
            for arm in ('A','B'):
                rows.append(analyze(base if r['archive_sha256']==h else extra,r,arm))
        assert len({x['issued_row_tiles'] for x in rows[-4:]}) == 1
        print(coord,' BM   T    visits  min-max   balance   avg+tail     paired_x')
        for x in rows[-4:]:
            print(f"{x['BM']:>4} {x['tasks']:>5} {x['visits_per_pass']:>7} "
                  f"{x['visits_min']:>5}-{x['visits_max']:<5} {x['mean_over_max']:>8.2%} "
                  f"{x['service_average']:>10.2f}+{x['service_tail']:.2f} {x['paired_gain_over_16']:.4f}")
    with (p.HERE/'ir_width.csv').open('w',newline='',encoding='utf-8-sig') as f:
        out = csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        out.writeheader()
        out.writerows(rows)
    print('Verified 18 pairs, 9 input coordinates, 36 IR records.')

if __name__=='__main__':
    main()
