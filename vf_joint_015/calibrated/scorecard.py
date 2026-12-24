"""Aggregate only validated, new-device runs. Group operator and shape summaries separately."""
from pathlib import Path
from statistics import geometric_mean as gm, median
import sys,csv,json,collections
D=Path(__file__).resolve().parent/'results'/sys.argv[1]
def rows(stem):
    with (D/(stem+'.csv')).open(encoding='utf8') as src:return list(csv.DictReader(src))
audit=json.loads((D/'audit.json').read_bytes())
cases=rows('cases'); choices=rows('choices')
assert len(cases)==audit['unique_cases'] and audit['verified_pass']
def fmt(v):return f'{v:.3f}×'
def calc(group):
    keys={r['case'] for r in group}
    ch=collections.defaultdict(list)
    for row in choices:
        if row['case'] in keys:ch[row['method']].append(float(row['model_vs_rule']))
    assert len(group)==len(keys) and all(len(x)==len(group) for x in ch.values())
    x=ch['fixed']
    out=dict(n=len(group),changed=sum(r['changed_geometry']=='True'for r in group),
             n_ranked=sum(int(r['n_ranked'])>1 for r in group),
             gain3=sum(t>=1.03 for t in x),regress3=sum(t<1/1.03 for t in x),
             same=sum(t==1.0 for t in x),raw=gm(float(r['model_vs_fixed_raw'])for r in group))
    out.update({label:gm(v)for label,v in ch.items()})
    return out
groups={'all':cases}
for col in ('op','shape'):
    for tag in sorted({r[col]for r in cases}):
        groups[tag]=[r for r in cases if r[col]==tag]
groups['dev_shapes']=[r for r in cases if r['shape']in ('4x896','128x2048')]
groups['other_shapes']=[r for r in cases if r['shape']not in ('4x896','128x2048')]
groups['no_v1_device_preview']=[r for r in cases if r['shape']not in ('4x896','128x2048','1x768')]
groups['non_activation']=[r for r in cases if r['op']not in ('gelu_tanh','silu','swiglu','relu','sigmoid')]
groups['reductions']=[r for r in cases if r['op']in ('layernorm','residual_layernorm','rmsnorm_affine','groupnorm','softmax','log_softmax','sum_reduce')]
out={k:calc(g)for k,g in groups.items() if g}
(D/'strata.json').write_text(json.dumps(out,indent=2)+'\n')
a=out['all']
full=len(cases)==84 and len({r['op'] for r in cases})==14 and len({r['shape']for r in cases})==6
hdr='# VF-015 单算子' + ('完整结果' if full else '中途核对')
lines=[hdr,'',f"通过 {len(cases)}/84 组校验，共 {audit['arms']} 个计时臂、{audit['events']} 条设备计时记录。"
    f"相对固定 Staged 为 {fmt(a['fixed'])}，原始配对计时为 {fmt(a['raw'])}。"
    f"以加速比 1.03× 为界，{a['gain3']} 组加速至少 3%，{a['regress3']} 组时延增长超过 3%。"
    f"模型在 {a['n_ranked']} 组有多个合格选项，在 {a['changed']} 组更改了原有启动配置。",'',
    '表中每个数都是对照时延除以完整方案时延。大于 1 表示完整方案更快。仅合并同时满足二进制和启动签名相同的计时。按配置等权汇总，每个配置使用十轮。',
    '', '| 范围 | 数量 | 固定 Staged | 结构规则 | 最小 UB | UB 再按波次 | 固定原分块选优 | 所选分块关闭 VF | 原始 P0 |',
    '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
labels={'all':'已完成全部','dev_shapes':'两个开发形状','other_shapes':'四个未拟合形状','no_v1_device_preview':'排除早期 1×768 试跑','non_activation':'去除五个激活算子','reductions':'归约及归一化'}
for k,y in out.items():
    lines.append(f"| {labels.get(k,k)} | {y['n']} | "+' | '.join(fmt(y[t]) for t in
        ('fixed','structure','traffic','traffic_then_waves','original_tile','matched','p0'))+' |')
lines+=['','固定 Staged 只让原 VF 计划运行。结构规则依据图类型给三种激活选择 Chain，其他维持 Staged。最小 UB 在相同流量下优先原方案。UB 再按波次表示先选 UB 流量小的候选，若平局再选执行波次少的候选。后者在开发中提出。所有规则均在计时过的合法候选之间复算。','',
    f"允许事后逐组挑最快者时，还可以把模型选中方案的时间再缩短 {100*(1-a['oracle']):.2f}%。"
    f"固定 Staged 编译时间中位数为 {median(float(r['fixed_jit_ms'])for r in cases)/1000:.3f} 秒，所有 VF 候选编译时间中位数为 {median(float(r['all_vf_jit_ms']) for r in cases)/1000:.3f} 秒。"
    f"打分中位数为 {median(float(r['score_us']) for r in cases if int(r['n_ranked'])>1):.1f} 微秒。稳态结果不含这些成本。",'',
    '## 较固定 Staged 时延增长超过 3% 的配置','']
for r in cases:
    if float(r['model_vs_fixed'])<1/1.03:lines.append(f"- {r['case']} 选择 {r['model']}，时延增长 {100*(1/float(r['model_vs_fixed'])-1):.2f}%。")
lines+=['','[完整时延表](cases.csv) · [各臂特征及编译时间](arms.csv) · [逐轮数据](rounds.csv) · [对照明细](choices.csv) · [复核记录](audit.json)']
(D/'SUMMARY.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
for k in labels:
    if k in out:print(k,out[k]['n'],*(round(out[k][m],4)for m in ['fixed','structure','traffic','traffic_then_waves','matched']))
