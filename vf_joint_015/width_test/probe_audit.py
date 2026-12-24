"""Recompute independent paired width probes offline. Python 3.9+, no archive code execution.

python -B width_test/probe_audit.py
python -B width_test/probe_audit.py --extra width_mha32_final.tar.gz
"""
import argparse
import ast
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from math import ceil, isclose, isfinite, prod
from pathlib import Path, PurePosixPath
import random
import re
from statistics import geometric_mean as gm, median
import sys
import tarfile

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT/'e2e_results'))
from selection import raw_text
sys.path.insert(0,str(HERE))
BASE_HASH = 'fce0a2fd5377da8945146fae7e61ebfdce4540261b5cb4ef41c3fffbdf486f2e'
PREVIOUS = 'e4bbb852bdae97f3b558cfccd20cc6bcefc109ffd1bb2ac3a97dbf55decc9abd'
POLICY = 'f136ebb56059c8deee01da3007421757ba2626e23cafd9e1f8b75de8b4568227'
COMPILER = 'dcac5693302ac45b01f78d9188ce8341ab90db2bb295b2d8535671cd0364530f'
HEADS = {'GQA':(32,8,128),'MHA':(32,32,128),'MQA':(71,1,64)}
COORDS = {'GQA':[(1,128),(1,512),(4,1024)],'MHA':[(1,128),(1,511),(1,1024)],'MQA':[(1,128),(1,511),(1,1024)]}
FLAGS = {'enable-auto-vectorize-v2':'true','enable-hfusion-compile':'true','enable-triton-kernel-compile':'true',
         'enable-vf-fusion':'true','enable-vf-merge-level':'0','hfusion-max-fused-elementwise-ops':'1',
         'hfusion-max-fused-ops-in-auto-vectorize-v2':'0','vf-fusion-mode':'ub-aware-max-parallel',
         'vf-optimization-policy':'classified-v2','vf-plan-candidate':'staged'}


def sha(b):
    return hashlib.sha256(b).hexdigest()


def archive(path, known=None):
    path=path if path.is_file() else ROOT/path
    actual=sha(path.read_bytes())
    if known is not None:
        assert actual==known,path
    if known!=PREVIOUS:
        assert actual==Path(str(path)+'.sha256').read_text(encoding='utf-8-sig').split()[0]
    files={}
    with tarfile.open(path,'r|gz') as arc:
        for m in arc:
            if m.isdir():continue
            assert m.name not in files and '..' not in PurePosixPath(m.name).parts
            assert m.isfile() or m.islnk()
            files[m.name]=files[m.linkname] if m.islnk() else arc.extractfile(m).read()
    return files,actual


def policy(b,s,hq,hk,d,cap):
    # Recompute instead of trusting any externally provided estimate.
    assert sha((HERE/'width_policy.py').read_bytes())==POLICY
    import width_policy
    assert Path(width_policy.__file__).resolve()==HERE/'width_policy.py'
    prices={}
    for bm in (16,32,64):
        blocks=ceil(s/bm)
        visits=sum(ceil(min(s,m+bm)/64) for m in range(0,s,bm))
        tasks=b*hq*blocks
        unit=125+max(3*bm*d/64,(384*d+2048*bm+4*bm*d)/256,24*bm)
        work=tasks*visits/blocks*unit
        span=ceil(s/64)*unit
        waves=ceil(tasks/28)
        cost=max(span,work/28)+.35*span*(waves-tasks/28)
        prices[bm]=dict(bm=bm,blocks=blocks,tasks=tasks,per=unit,tiles=ceil(s/64),repeats=visits,
                        span=span,work=work,waves=waves,cost=cost)
    ranked=sorted(prices,key=lambda n:prices[n]['cost'])
    assert width_policy.choose(b,s,hq,hk,d,cap)==dict(bm=ranked[0],bn=64,menu=list(prices.values()))
    return prices,ranked


def ir_stats(data,bm):
    text=data.decode()
    lines=text.splitlines()
    pos=[i for i,l in enumerate(lines) if 'llvm.intr.smin(%arg7,' in l]
    assert len(pos)==2 and '_mix_aic(' in text and '_mix_aiv(' in text
    # Verify Cube's ((block+1)*BM+OFFSET) cap and 64-column ceiling.
    j=pos[0]
    constants=dict(re.findall(r'(%\d+) = llvm.mlir.constant\((\d+) : i32\)', '\n'.join(lines[17:j-3])))
    ops=[l.strip().split(' :')[0].strip() for l in lines[j-3:j+3]]
    for i,op in enumerate(('llvm.add','llvm.mul','llvm.add %arg6,','llvm.intr.smin(%arg7,','llvm.add','llvm.sdiv')):
        assert op in ops[i],ops
        if i:assert ops[i-1].split()[0] in re.findall(r'%\d+',ops[i])[1:]
    for i,value in ((0,1),(1,bm),(4,63),(5,64)):
        assert int(constants[ops[i].split()[-1]])==value,ops
    qk=text.count('func.call @mma_tile_half_to_float_tb(')
    pv=text.count('func.call @mma_tile_half_to_float(')
    assert (qk,pv)==(2,1)
    return dict(ir_sha256=sha(data),bound_lines='|'.join(str(n+1) for n in pos),
                vf_sites=len(re.findall(r'\bcall @\w+_outlined_vf_\d+\(',text)),
                vldsx1=text.count('.vldsx1.'),vstsx1=text.count('.vstsx1.'),scf_for=text.count('scf.for '),
                vcmax=text.count('.vcmax.'),vcadd=text.count('.vcadd.'),qk_sites=qk,pv_sites=pv)


def arm(files,case,k,rec,constants,src):
    root=case+'/'+k+'/'
    def get(end):
        path,=[p for p in files if p.startswith(root) and p.endswith('/'+end)]
        return files[path]
    read=lambda end:json.loads(get(end))
    obj,=rec['proof']
    proof=rec['proof'][obj]
    ev,=rec['events']
    dec,=rec['decisions']
    log,=rec['logical']
    bm=constants['BM']
    b,s,hq,hk,d,cap=(constants[n] for n in ('B','S','HQ','HK','D','CAP'))
    grid=[b,hq,ceil(s/bm)]
    assert ev['object']==obj==sha(get('kernel.o')) and rec['proof']==read('objects.json')
    assert ev['end_ns']-ev['start_ns']==ev['ns']>0
    assert log['grid']==ev['grid']==dec['grid']==grid
    assert dec['args']==log['args'] and dec['args'][4:]==[b,s,hq,hk,d,cap,0,s,bm,64,False]
    assert dec['original']=={key:dec[key] for key in ('kernel','grid','args')}
    assert dec['phase']=='prefill' and dec['tag']=='staged' and dec['evidence']=={}
    assert proof['flags']==FLAGS and not proof['guarded']
    cmd=read('command.json')
    assert sha(get('command.json'))==proof['cmd_sha']
    assert all('--'+n+'='+v in cmd['argv']for n,v in FLAGS.items())
    assert '--target=Ascend950PR_9579' in cmd['argv']
    report=read('report.json')
    assert report['returncode']==read('result.json')['returncode']==0
    assert report['object_exists'] and report['object_sha256']==obj and report['semantic_retention_gate']
    assert report['upper_compiler_command_sha256']==proof['cmd_sha'] and proof['report_sha']==sha(get('report.json'))
    for name in ('original','translated'):
        assert sha(get(name+'.mlir'))==report[name+'_sha256']
    ctx=read('launch_context.json')
    assert ctx['compiler_executable_sha256']==proof['compiler']==COMPILER
    assert ctx['compiler_input_sha256']==sha(get('compiler_input.mlir'))
    sig=ctx['launch_signature']
    assert ctx['entrypoint']==proof['kernel']==ev['kernel']==dec['kernel']==log['kernel']=='causal_attention'
    assert sig['source_sha256']==dec['source']==src
    assert all(sig[n]==v for n,v in ev['ctx'].items())
    assert ctx['grid']==sig['grid']==grid and sig['constants']==constants
    assert ctx['runtime_hardware']['cube_core_count']==28 and ctx['runtime_hardware']['vector_core_count']==56
    assert sig['arguments']['KV']==s and sig['arguments']['OFFSET']==0
    for i,n in enumerate('QKVO'):
        v=sig['arguments'][n]
        assert v['shape']==log['args'][i]==[b,s if n in 'QO' else cap,hq if n in 'QO' else hk,d]
        assert v['dtype']=='torch.float16' and v['storage_offset']==(512 if n=='O' else 0)
    feat=read('features.json')
    artifact=read('features.json.artifact.json')
    plan=artifact['plan']
    assert plan['id']=='staged' and plan['resource_gate'] and artifact['feature_artifacts_bound']
    assert plan['executed_binary_sha256']==artifact['object_sha256']==obj
    assert not artifact['failure'] and not artifact['identity_failure'] and artifact['returncode']==0
    assert feat['features']==plan['features'] and len(feat['features'])==16 and set(feat['features'].values())=={None}
    assert not feat['feature_evidence']['execution_weighted'] and not plan['semantic_gate']
    assert feat['domain']['class']=='cube_vector' and feat['launch_context_sha256']==sha(get('launch_context.json'))
    stats=ir_stats(get('features.json.mlir'),bm)
    assert stats['ir_sha256']==feat['low_level_ir_sha256'] and stats['vf_sites']==proof['vf']
    assert proof['contractions']==feat['transform_count']==plan['transform_count']
    assert 'selection=staged reason=explicit-development-candidate' in get('passes.mlir').decode()
    return dict(grid='x'.join(map(str,grid)),tasks=prod(grid),object_sha256=obj,text_sha256=raw_text(get('kernel.o')),
                transforms=proof['contractions'],**stats)


def timing(result):
    assert result['fp64'] and result['guards'] and result['exact']
    assert result['outputs']['A']==result['outputs']['B']
    assert len(result['inputs'])==3 and all(re.fullmatch('[a-f0-9]{64}',s) for s in result['inputs']+[result['outputs']['A']])
    order=['AB','BA']*5
    random.Random(808).shuffle(order)
    assert order==result['order'] and len(result['rounds'])==10
    samples={k:[]for k in 'AB'}
    for i,row in enumerate(result['rounds']):
        assert ''.join(row)==order[i]
        for k in 'AB':
            calls=ms=0
            for chunk in row[k]['chunks']:
                assert ms<100 and isfinite(chunk['ms']) and chunk['ms']>0
                assert isinstance(chunk['calls'],int) and chunk['calls']>0
                calls+=chunk['calls']
                ms+=chunk['ms']
            assert ms>=100 and isclose(1000*ms/calls,row[k]['us'],rel_tol=1e-12)
            samples[k].append(1000*ms/calls)
    pairs=[x/y for x,y in zip(samples['A'],samples['B'])]
    assert isclose(gm(pairs),result['gain'],rel_tol=1e-12)
    by=lambda seq:gm(v for i,v in enumerate(pairs)if order[i]==seq)
    return dict(A_us=median(samples['A']),B_us=median(samples['B']),speedup_x=gm(pairs),
                AB_x=by('AB'),BA_x=by('BA'),minimum_x=min(pairs),maximum_x=max(pairs),wins=sum(v>1 for v in pairs),
                fp64=True,guards=True,exact=True,output_sha256=result['outputs']['B'],
                **{n+'_sha256':val for n,val in zip('QKV',result['inputs'])})


def audit(files,archive_hash,src,extra=False):
    assert sha(files['probe_more.py'])=='9a2600bb65bfe25e46981ec81420f6e5af8bbe56398ecba693a5e07d5be43b41'
    if not extra:
        assert sha(files['probe_attention.py'])=='4c10ba189ba99cd4fb08dd3313d13f685a159cd4b40dfb93975da012aebb7cc6'
    roots=sorted(n[:-12] for n in files if n.startswith('runs/')and n.count('/')==3 and n.endswith('/result.json'))
    logs={}
    for path,data in files.items():
        if '/'in path or not path.endswith('.log'):continue
        folder=None
        for line in data.decode(errors='replace').splitlines():
            if line.startswith('DIR '):folder='runs/'+line.rsplit('/',1)[1]
            if line.startswith('PASS ') and folder:
                _,key,gain=line.split()
                if folder+'/'+key in roots:logs[folder+'/'+key]=float(gain)
    rows=[]
    for case in roots:
        build=json.loads(files[case+'/build.json'])
        result=json.loads(files[case+'/result.json'])
        assert isclose(logs[case],result['gain'],rel_tol=1e-12)
        con=build['B']['events'][0]['ctx']['constants']
        b,s,hq,hk,d,cap,bm=(con[k]for k in ('B','S','HQ','HK','D','CAP','BM'))
        layout,=[k for k,v in HEADS.items()if v==(hq,hk,d)]
        assert (b,s) in COORDS[layout] and cap==s+128 and bm in (32,64)
        assert con==dict(B=b,S=s,HQ=hq,HK=hk,D=d,CAP=cap,BM=bm,BN=64,SCALE_Q_FIRST=False)
        assert case.endswith(f'/b{b}_s{s}_prefill_{s}')
        run='width'if layout=='GQA' else f'shape-{hq}-{hk}-{d}'
        assert case.startswith(f'runs/{run}-{bm}-device-')
        prices,ranked=policy(b,s,hq,hk,d,cap)
        row=dict(layout=layout,HQ=hq,HK=hk,D=d,B=b,S=s,BM=bm,**timing(result),
                 score_ratio=prices[16]['cost']/prices[bm]['cost'],prediction='>'.join(map(str,ranked)),
                 predicted_best=ranked[0],archive_sha256=archive_hash,case=case,source_sha256=src)
        for k,w in (('A',16),('B',bm)):
            meta=arm(files,case,k,build[k],dict(con,BM=w),src)
            meta['visits']=b*hq*prices[w]['repeats']
            meta['waves']=prices[w]['waves']
            assert prices[w]['tasks']==meta['tasks']
            row.update({k+'_'+name:v for name,v in meta.items()})
        assert row['A_visits']*16==row['B_visits']*bm
        assert row['A_text_sha256']!=row['B_text_sha256']
        for w in prices:row['score_'+str(w)]=prices[w]['cost']
        rows.append(row)
    expected={(kind,b,s,bm)for kind in HEADS for b,s in COORDS[kind] for bm in (32,64)
              if ((kind=='MHA' and bm==32)==extra)}
    assert len(rows)==len(expected) and {(r['layout'],r['B'],r['S'],r['BM'])for r in rows}==expected
    return rows


def reconcile(rows,previous):
    groups=defaultdict(dict)
    for r in rows:groups[r['layout'],r['B'],r['S']][r['BM']]=r
    assert len(groups)==9
    for (layout,b,s),items in groups.items():
        common=['Q_sha256','K_sha256','V_sha256','output_sha256','A_object_sha256','A_text_sha256','A_ir_sha256','prediction']
        for key in common:assert len({r[key]for r in items.values()})==1,(layout,b,s,key)
        order=sorted([16,*items],key=lambda w:-(1 if w==16 else items[w]['speedup_x']))
        absolute=sorted(items,key=lambda w:items[w]['B_us'])
        for r in items.values():
            overlap=layout=='GQA' and s in (512,1024)
            if overlap:
                p=f'b{b}_s{s}_prefill_{s}/'
                old=json.loads(previous[p+'result.json'])
                assert json.loads(previous[p+'build.json'])['B']['events'][0]['object']==r['A_object_sha256']
                assert old['inputs']!=[r[k+'_sha256']for k in 'QKV'] and old['outputs']['B']!=r['output_sha256']
            r.update(complete_widths=len(items)==2,indirect_best=order[0] if len(items)==2 else '',
                     indirect_rank='>'.join(map(str,order)),
                     lower_B_median=absolute[0] if len(items)==2 else '',
                     rank_hit=int(order[0]==r['predicted_best'])if len(items)==2 else '',
                     winner_measured=r['predicted_best'] in items,
                     base_drift_pct=(items[64]['A_us']/items[32]['A_us']-1)*100 if len(items)==2 else '',
                     indirect_64_over_32_x=items[64]['speedup_x']/items[32]['speedup_x'] if len(items)==2 else '',
                     earlier_same_object_new_inputs=overlap)
    return groups


def render(rows,groups):
    complete=[v for v in groups.values() if len(v)==2]
    wins=sum(r['wins'] for r in rows)
    correct=sum(v[32]['rank_hit'] for v in complete)
    order_hits=sum(v[32]['prediction']==v[32]['indirect_rank'] for v in complete)
    always64=sum(v[32]['indirect_best']==64 for v in complete)
    direct=sum((r['score_ratio']>1)==(r['speedup_x']>1) for r in rows)
    drift=max(abs(v[32]['base_drift_pct'])for v in complete)
    price=lambda v,w:1 if w==16 else v[w]['speedup_x']
    fixed=lambda w:gm(price(v,w)for v in complete)
    chosen=gm(price(v,v[32]['predicted_best'])for v in complete)
    absolute_hits=sum(v[32]['lower_B_median']==v[32]['indirect_best']for v in complete)
    lines=['# 因果 Attention 预填充分块复核','',
           f'共 {len(rows)} 组独立双臂计时，覆盖 9 个不同坐标。BM 是每个程序处理的查询行数，KV 列宽固定为 64。A 固定 BM16，B 分别固定 BM32 或 BM64。{wins}/{10*len(rows)} 个配对轮次中 B 更快。输入为随机 FP16 张量，仅测一个 Attention 内核，未运行模型权重或完整生成。这里的单内核也不代表只启用一个物理核。','',
           f'**服务估算属于事后回放。** 对 BM16 的直接比较，预测方向与实测一致 {direct}/{len(rows)}。在 {len(complete)} 个两种宽度都覆盖的坐标上，预测首选与跨会话间接排序一致 {correct}/{len(complete)}，完整三项顺序一致 {order_hits}/{len(complete)}。固定选 64 的首选命中 {always64}/{len(complete)}。归档用指定宽度直接启动，两臂决策记录均为 staged，候选菜单为空。无法用这些记录证明在线选择器获得了额外加速。','',
           '## 布局与同坐标排序','',
           'GQA、MHA、MQA 的查询头数、KV 头数、头维度分别为 32/8/128、32/32/128、71/1/64。B 为批量，S 为序列长度。列中的加速倍数都以各自会话的 BM16 为基准。顺序由快到慢，同坐标的 32 和 64 来自两次各自与 16 配对的运行。','',
           '| 布局 | B×S | 16→32 | 16→64 | 预测顺序 | 实测相对顺序 | 两会话 16 中位漂移 |',
           '|---|---:|---:|---:|---|---|---:|']
    for (kind,b,s),items in groups.items():
        r=next(iter(items.values()))
        gain=lambda w:f"{items[w]['speedup_x']:.4f}×" if w in items else '未测'
        delta=f"{r['base_drift_pct']:+.3f}%" if r['complete_widths'] else '—'
        order=r['indirect_rank'] if r['complete_widths'] else r['indirect_rank']+'（仅两项）'
        lines.append(f"| {kind} | {b}×{s} | {gain(32)} | {gain(64)} | {r['prediction']} | {order} | {delta} |")
    if len(complete)<9:
        lines.extend(['','MHA 三点只测了 BM64 对 16。B1、S128 时预测首选 32，尚无对应设备时延。所有缺少 BM32 的坐标均排除在三宽度排名和固定宽度对照之外。'])
    lines.extend(['',f'按完整坐标等权汇总，固定 32、固定 64、按估算选宽度的几何平均加速分别为 {fixed(32):.4f}×、{fixed(64):.4f}×、{chosen:.4f}×。按估算选宽度相对固定 64 的间接比值为 {chosen/fixed(64):.4f}×。这些值使用各自 BM16 归一化，未单独测量选择开销。配对增益排序与两次运行 B 臂绝对中位时延排序一致 {absolute_hits}/{len(complete)}，BM16 中位时延最大漂移为 {drift:.3f}%。','',
                  '## 逐次设备计时','',
                  'A、B 对应单次调用的中位微秒数。AB 与 BA 分别为对应顺序五轮的 A/B 几何均值。分数比按同一坐标估算成本 16 除以 B，值越大表示预计加速越高。','',
                  '| 布局 | B×S | BM | A μs | B μs | AB | BA | 最小–最大 | 分数比 |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
    for v in rows:
        lines.append('| {layout} | {B}×{S} | {BM} | {A_us:.3f} | {B_us:.3f} | {AB_x:.4f} | {BA_x:.4f} | {minimum_x:.4f}–{maximum_x:.4f} | {score_ratio:.4f} |'.format(**v))
    lines.extend(['','每臂预热 25 次，再用 8 次调用校准批量。每轮累积 NPU Event 分块至不少于 100 ms。复算以总毫秒乘 1000 除以总调用次数得到微秒，再在同轮取 A/B 并算十轮几何均值。五次 AB 和五次 BA 顺序由同一个种子生成。重复轮次不能当作独立机器会话。连续提交可能受到主机开销影响。','',
                  '## 数值和机器码','',
                  '每次测试保持相同的 Q/K/V，检查输入未改写、输出两端各 512 个元素的哨兵、有限值及计时后输出。两臂输出 SHA-256 相同，且执行脚本检查逐元素相等。参考计算用 FP64 点积，在 QK、缩放、Softmax 概率和最终输出处保留原 FP16 舍入，逐批量、逐头检查 B，绝对和相对容差均为 0.002。参考与 B 的比较使用容差，逐位一致仅指 A 与 B。归档只有输入输出摘要和检查结果，离线无法从原张量逐元素重跑参考。','',
                  f'复核了 {len(rows)*2} 份编译记录的源函数、参数、实际 grid、命令、对象 ELF、.text 及低层 IR 摘要。所有比较均使用同一个 causal_attention 源函数、同一 dcac5693… 编译器、开启 VF 且强制 staged。每组两个宽度的 .text 摘要均不同。资源检查和桥接保留检查通过，混合核的 16 个执行加权特征为空，计划的 semantic_gate 为 false，因此数值证据单独来自运行时检查。','',
                  '## 底层 IR 与调度机制','',
                  '每个对象都有两处 QK 和一处 PV 静态矩阵乘调用。实际参数与低层 IR 中的查询块步长和因果上界相符。脚本解析 Cube 侧 min(KV, OFFSET+(block+1)×BM) 后向上取整到 64 列的计算，并记录 Cube 和向量两个上界位置。CSV 的 bound_lines 是各对象 features.json.mlir 中相应行号。','',
                  '以 GQA B1×128 为例，BM16、32、64 的逻辑任务数为 256、128、64。每遍程序访问的 KV 块总数为 384、192、96，按 28 个 Cube 核估计为 10、5、3 波。三者每遍的 BM×块数都是 6144。较大查询块减少了任务数和重复访问相同 KV 块的机会，矩阵乘所覆盖的名义行数保持相同。增加 BM 也会减少可并行任务，不能由块数直接推导加速。','',
                  'D=128 时，BM16 与 32 均有 48 个静态 VF 调用点、56 个 vldsx1、48 个 vstsx1。BM64 对应 49、58、49。D=64 时三项分别为 46/56/48 和 47/58/49。BM16、32 的变换计数为 14，BM64 为 12。静态调用点增加仍可能更快，实际 UB 流量和硬件瓶颈需要额外计数器验证。','',
                  '服务估算按每块计算、局部读写和向量工作量的最大值加 125 得到单价，再考虑最长串行扫描、总工作量除以 28 和不满一波的附加代价。当前 D 和 BM 下向量项均为主导，三种单价为 509、893、1661。低分排在前面。该公式比较的是相对工作量，未标定为设备微秒。','',
                  '## 复用边界与复算','',
                  '同一坐标两次会话的 Q/K/V 哈希、输出哈希、BM16 的对象、.text 与低层 IR 摘要均已核对。两次会话有各自独立的 BM16 耗时，不能重配轮次、合并基线或把 32 与 64 描述为直接交错计时。正式比较宜在同一会话随机交错三个宽度并测量选择开销。','',
                  '更早的 attention.tar.gz 中 GQA B1×512、B4×1024 的裁剪版 BM16 对象相同，但输入和输出摘要不同。不能直接把早前因果裁剪加速与此次分块加速相乘。解码、端到端、模型质量与其他候选的速度需要各自独立的验证。','',
                  '从 vf_joint_015 运行 `py -3 -B width_test/probe_audit.py` 重建首包结果。附加 `--extra width_mha32_final.tar.gz` 同时核验新增三条 MHA 测量，重建包含 18 组的两份输出。脚本校验归档及其 .sha256、首包运行脚本和 width_policy.py 摘要。完整逐点记录见 [probe.csv](probe.csv)。',''])
    return '\n'.join(lines)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extra',type=Path,help='Additional three MHA BM32 probes, with .sha256 sidecar')
    args=parser.parse_args()
    if not __debug__:parser.error('Assertions required')
    files,key=archive(ROOT/'width_probe.tar.gz',BASE_HASH)
    source=files['candidate_plugin.py'].decode()
    fn,=[x for x in ast.parse(source).body if isinstance(x,ast.FunctionDef)and x.name=='causal_attention']
    src=sha((ast.get_source_segment(source,fn)+'\n').encode())
    rows=audit(files,key,src)
    if args.extra:
        extra,h=archive(args.extra)
        rows+=audit(extra,h,src,True)
    rows.sort(key=lambda r:(list(HEADS).index(r['layout']),r['B'],r['S'],r['BM']))
    groups=reconcile(rows,archive(ROOT/'attention.tar.gz',PREVIOUS)[0])
    csvdata=io.StringIO(newline='')
    out=csv.DictWriter(csvdata,fieldnames=rows[0],lineterminator='\n')
    out.writeheader()
    out.writerows(rows)
    markdown=render(rows,groups)
    (HERE/'probe.csv').write_bytes(csvdata.getvalue().encode('utf-8-sig'))
    (HERE/'probe.md').write_bytes(markdown.encode('utf-8'))
    print(markdown[:1700])


if __name__=='__main__':
    main()
