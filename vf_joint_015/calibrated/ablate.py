"""Retrospective selection replay using prior development data and audited VF candidates."""
import json,math,csv,itertools
from collections import defaultdict
from statistics import geometric_mean as gm
import train,cost
from attribution import D,rows
DEV={'4x896','128x2048'}
def dump(f,g):
    with (D/(f+'.csv')).open('w',encoding='utf-8',newline='') as o:
        w=csv.DictWriter(o,fieldnames=g[0],lineterminator='\n')
        w.writeheader();w.writerows(g)
def selected(r):
    layout={k:int(r[k])for k in ('tasks','workers','ntiles','rows','cols')}
    keys='ub_read_bytes ub_write_bytes sync_count program_count compute_ops cast_count v2s_count critical_path_alu critical_path_sfu reduce_count loop_iterations vf_calls peak_live_vector_bytes peak_ub_bytes'
    return {'eligible':True,'layout':layout,'features':{k:int(r[k])for k in keys.split()}}
def main():
    assert __debug__ and json.loads((D/'audit.json').read_bytes())['verified_pass']
    data=train.load()
    fit=train.design(data)
    assert len(data)==26 and len(fit)==31 and all(k.endswith(('_4_896','_128_2048')) for k in data)
    allnames=set(cost.NAMES)
    assert tuple(train.solve(fit))==cost.WEIGHTS
    # Mask the design before fitting, so retained coefficients can re-adjust.
    def weights(active,exclude=None):
        sub=[(k,x,y,tuple(a if name in active else 0 for a,name in zip(v,cost.NAMES)),target,weight)
             for k,x,y,v,target,weight in fit if not exclude or k.rsplit('_',2)[0]!=exclude]
        return train.solve(sub)
    masks={'full':allnames,'ub_only':{'total_ub'},'no_ub':allnames-{'ub_work','total_ub','ub_pressure'},
           'no_core_terms':{'total_ub','ub_pressure','control_fanout','live_vector'},
           'no_sync_loop':allnames-{'sync','loops','statistic_round_trips','serial_tiles'},
           'no_narrow':allnames-{'narrow_dispatch'},'no_total':allnames-{'total_ub'}}
    cache={name:weights(active)for name,active in masks.items()}
    cases=rows('cases')
    for op in sorted(set(c['op']for c in cases)):
        cache['exclude_'+op]=weights(allnames,op)
    dump('refit_weights',[dict(model=k,**dict(zip(cost.NAMES,v)))for k,v in cache.items()])
    groups=defaultdict(dict)
    for r in rows('arms'):groups[r['case']][r['arm']]=r
    out=[]
    for c in cases:
        arms=groups[c['case']]
        valid={k:selected(v)for k,v in arms.items()if v['eligible']=='True'}
        assert len(valid)==int(c['n_ranked'])
        def canon(k):return arms[k]['canonical']
        def time(k):return float(arms[canon(k)]['gm_us'])
        assert math.isclose(time('fixed')/time(c['model']),float(c['model_vs_fixed']),rel_tol=1e-10)
        for method in [*masks,'exclude_op']:
            w=cache[method if method!='exclude_op' else 'exclude_'+c['op']]
            arm,_=cost.decide(valid,w)
            if method=='full':assert arm==c['model']
            out.append(dict(case=c['case'],op=c['op'],shape=c['shape'],dev=c['shape']in DEV,
                            method=method,pick=arm,full=c['model'],different=canon(arm)!=canon(c['model']),
                            full_over_method=time(arm)/time(c['model']),method_over_fixed=time('fixed')/time(arm),
                            full_over_oracle=min(time(k)for k in valid)/time(c['model'])))
    dump('refit_cases',out)
    # Give fixed-priority selection access to test labels for an optimistic comparator.
    kinds=sorted({v['arm'] for arms in groups.values() for v in arms.values()if v['eligible']=='True'})
    assert kinds==['fixed','parallel','pre','structure']
    orders=list(itertools.permutations(kinds))
    def factor(c,order):
        arms=groups[c['case']]
        pick=next(k for k in order if k in arms and arms[k]['eligible']=='True')
        latency=lambda k:float(arms[arms[k]['canonical']]['gm_us'])
        return latency(pick)/latency(c['model'])
    static=[]
    for key in ['all','held_shapes']+sorted({c['op']for c in cases}):
        g=cases if key=='all'else [c for c in cases if (c['shape']not in DEV if key=='held_shapes'else c['op']==key)]
        for order in orders:
            ratios=[factor(c,order)for c in g]
            static.append(dict(subset=key,priority=' > '.join(order),cases=len(g),model_over_priority=gm(ratios),
                model_wins=sum(v>1 for v in ratios),different=sum(v!=1 for v in ratios)))
    dump('static_orders',static)
    best=lambda key:min((x for x in static if x['subset']==key),key=lambda x:x['model_over_priority'])
    full=best('all')
    byop=gm(best(key)['model_over_priority']for key in {c['op']for c in cases})
    names=['完整特征','仅 UB 总量','去掉三项 UB 特征','仅留总 UB、UB 压力、VF 总调用项与向量活跃量',
           '去掉同步、循环和两项归约串行代价','去掉窄块发射项','去掉 UB 总量','按算子留一重拟合']
    note=['# 单算子代价模型的特征消融','',
      '在同一开发包的 26 个配置、31 个候选对上按原正则项和阈值重新拟合。所有候选时延取自冻结后的 84 组实测，只用于评价选择，未用于重拟合。消融分组属于事后诊断。没有改动部署权重或原始试验。','',
      '表中第三和第五列为完整模型相对该行消融的加速比，大于 1 表示完整模型更快。未拟合形状排除了 4×896 与 128×2048。每条策略只能从相同的已验证候选中选取。','',
      '| 训练时保留的特征或处理 | 相对固定 Staged | 完整模型相对该项 | 选择不同组数 | 未拟合 56 组的相对值 |',
      '|---|---:|---:|---:|---:|']
    for method,label in zip([*masks,'exclude_op'],names,strict=True):
        g=[r for r in out if r['method']==method]
        assert len(g)==84
        desc=[gm(r['method_over_fixed']for r in g),gm(r['full_over_method']for r in g),
              sum(r['different']for r in g),gm(r['full_over_method']for r in g if not r['dev'])]
        note.append('| '+label+' | {:.4f}× | {:.4f}× | {} | {:.4f}× |'.format(*desc))
    note+=['','仅 UB 总量的消融仍保留分数差不足 0.02 时选择原方案的保护逻辑，与直接按 UB 排序的手工规则有区别。按算子留一时，每次删除同名算子的所有开发记录。不同算子可共享内核，不能据此推断新图的泛化能力。','',
           '消融中其余权重允许重新分配。删除某项后若选择不变，只能说明这组选项上的排序可以由其他特征复现。','',
           '[逐点重放](refit_cases.csv) · [各项权重](refit_weights.csv) · [同候选规则比较](DECISIONS.md)']
    note+=['','## 固定候选优先级能替代多少选择','',
           '为给静态方法一个有利的对照，在已知测试计时的情况下，枚举 fixed、structure、pre、parallel 四种候选标签的 24 种排列。对每个输入，按同一优先级选第一个可执行方案。每个标签使用该算子实际提供的分块，允许在没有该候选时跳过。所有选择都复用同轮合法实测，未重新计时。','',
           f"在全部 84 组上，事后最优的固定顺序为 \x60{full['priority']}\x60，代价模型相对它为 **{full['model_over_priority']:.4f}×**。两者有 {full['different']} 组选择的归一化时延不同，模型赢了其中 {full['model_wins']} 组。允许每种算子各自事后挑一个顺序后，模型相对这组固定策略为 {byop:.4f}×。仅看未拟合的 56 组，在该子集上另选最优固定顺序，模型相对它为 {best('held_shapes')['model_over_priority']:.4f}×。",'',
           '这个对照衡量动态选型相对固定候选优先级的价值。允许使用输入特征的“最小 UB 再看波次”规则更强。[全部固定顺序](static_orders.csv)']
    (D/'ABLATION.md').write_text('\n'.join(note)+'\n',encoding='utf8')
    print('\n'.join(note[8:16]))
if __name__=='__main__':main()
