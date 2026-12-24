"""Rebuild the exact model vs UB-with-wave-tiebreak examples from audited timing and feature rows."""
from pathlib import Path
from collections import defaultdict
from math import isclose,ceil,fsum
from statistics import geometric_mean as gm
import csv,hashlib,json
import cost
D=Path(__file__).resolve().parent/'results'/'calibrated84'
def rows(f):
    with (D/(f+'.csv')).open(encoding='utf-8-sig',newline='')as stream:return list(csv.DictReader(stream))
def traffic(r):return int(r['ub_read_bytes'])+int(r['ub_write_bytes'])
def waves(r):return ceil(int(r['tasks'])/int(r['workers']))
def explain(r):
    layout={k:int(r[k])for k in ('tasks','workers','ntiles','rows','cols')}
    f={k:int(r[k])for k in ('ub_read_bytes','ub_write_bytes','sync_count','program_count','compute_ops','cast_count','v2s_count','critical_path_alu','critical_path_sfu','reduce_count','loop_iterations','vf_calls','peak_live_vector_bytes','peak_ub_bytes')}
    result={k:v*w for k,v,w in zip(cost.NAMES,cost.encode(f,layout),cost.WEIGHTS,strict=True)if w}
    assert isclose(fsum(result.values()),float(r['cost']),rel_tol=1e-12)
    return result
def main():
    proof=json.loads((D/'audit.json').read_bytes())
    assert proof['verified_pass'] and proof['unique_cases']==84
    assert hashlib.sha256(Path(cost.__file__).read_bytes()).hexdigest()==proof['packages'][0]['decision_code']
    configs={c['case']:c for c in rows('cases')}
    arms={(a['case'],a['arm']):a for a in rows('arms')}
    tests=[x for x in rows('choices') if x['method']=='traffic_then_waves']
    assert len(tests)==len(configs)==84
    fields=[];detail=[]
    for v in tests:
        c=v['case'];q=configs[c]
        if v['same_as_model']=='True':continue
        a,b=arms[c,v['arm']],arms[c,q['model']]
        assert a['eligible']==b['eligible']=='True'
        sa,sb=explain(a),explain(b)
        changes={k:sa[k]-sb[k] for k in sa}
        assert isclose(fsum(changes.values()),float(a['cost'])-float(b['cost']),abs_tol=1e-12)
        record=dict(id=c,fit_shape=q['shape']in ('4x896','128x2048'),rule=v['arm'],chosen=q['model'])
        for prefix,r in (('rule',a),('model',b)):
            record.update({prefix+'_'+k:y for k,y in dict(UB_B=traffic(r),workers=r['workers'],waves=waves(r),
                sync=r['sync_count'],sync_per_active=float(r['sync_count'])/min(int(r['workers']),int(r['program_count'])),
                us=r['gm_us'],score=r['cost']).items()})
        record.update(paired_x=v['model_vs_rule'],wins=v['model_wins'],losses=v['rule_wins'],**changes)
        fields.append(record)
        detail.append('| '+c+' | '+('是' if record['fit_shape']else '否')+' | '+v['arm']+' → '+q['model']+
            f" | {traffic(a):,} → {traffic(b):,} | {a['workers']} → {b['workers']} | {waves(a)} → {waves(b)} | "+
            f"{float(a['gm_us']):.3f} → {float(b['gm_us']):.3f} | {float(v['model_vs_rule']):.4f}× | {v['model_wins']}/10 |")
    with (D/'decisive.csv').open('w',encoding='utf-8',newline='')as w:
        writer=csv.DictWriter(w,fieldnames=list(fields[0]));writer.writeheader();writer.writerows(fields)
    other=[x for x in tests if configs[x['case']]['shape']not in ('4x896','128x2048')]
    all_x=gm(float(x['model_vs_rule']) for x in tests)
    val_x=gm(float(x['model_vs_rule']) for x in other)
    assert len(other)==56 and len(fields)==5 and sum(int(r['wins'])for r in fields)==50
    docs=['# 代价模型在哪些配置改变了选择','',
        '对照规则使用相同候选，先取执行次数加权的 UB 读写总量最小者，平局时优先使用较少的并行执行波次。固定分块的候选和改变分块的候选都允许参与。每条规则只能在计时前通过合法性与数值检查的计划内选择。','',
        f'在 84 个配置中，规则与模型有 79 个结果相同。其余 5 个全部来自归一化，模型在这 5 组的 50 轮配对中全胜。计入所有相同方案后，等权加速为 **{all_x:.4f}×**。排除参与拟合的两个形状后，56 组等权为 **{val_x:.4f}×**。同一会话内的 10 轮仅用于检验时延稳定性。','',
        '表中箭头的左侧为 UB 与波次规则，右侧为模型选择。核数为计划可用的工作核数，波次按任务数除以该核数向上取整。UB 读写按低层 IR 和执行次数估计，未采集硬件流量计数器。','',
        '| 配置 | 拟合形状 | 方案 | UB 总量 B | 核数 | 波次 | 时延 μs | 加速比 | 胜出轮次 |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|',*detail,'',
        'LayerNorm 4×768 的两种分块均可一波完成。增大并行度让四行分别工作，每个忙核的工作量下降，即使总流量上升也值得拆分。RMSNorm 128×2048 则相反，进一步拆分会多出两波工作，估算同步数从 496 增至 3,656。模型保留原分块，避免承担额外的归约和同步开销。','',
        '这些是对选择和计时的解释。每个特征的因果效应还需要独立控制变量实验。查看[逐项打分](decisive.csv)中最后七列可复算规则分数减模型分数，正数支持模型的选择。贡献之和等于总分差，单位为模型分数。','']
    (D/'DECISIONS.md').write_text('\n'.join(docs),encoding='utf-8')
    print(len(fields),all_x,val_x)
if __name__=='__main__':main()
