"""VF-015 second iteration. Monotone ranking features and calibrated deployment."""
from math import ceil, log1p, fsum, isfinite
NAMES=('ub_work','alu_work','reduction_span','loops','sync','vf_entries','grid_issue','serial_tiles',
       'statistic_round_trips','live_vector','ub_pressure','total_ub','control_fanout','narrow_dispatch')
def encode(f,g):
    # Per-core service uses ceil(tasks/cores) to charge the tail wave to the bottleneck core.
    wave=ceil(g['tasks']/g['workers'])
    effective=g['tasks']/wave
    ub=f['ub_read_bytes']+f['ub_write_bytes']
    trips=wave*g['ntiles']
    sync=f['sync_count']/min(g['workers'],f['program_count'])
    ops=f['compute_ops']+2*f['cast_count']+4*f['v2s_count']
    critical=f['critical_path_alu']+4*f['critical_path_sfu']
    # Additional barriers matter most for a loop carrying a statistic across tiles.
    stats=wave if f['reduce_count'] else 0
    descriptors=(ub/(256*effective),ops/effective,critical*trips,f['loop_iterations']/effective,
        sync,f['vf_calls']/effective,min(g['tasks'],g['workers'])/8,trips,stats,
        max(0,f['peak_live_vector_bytes']/4096-1),max(0,f['peak_ub_bytes']/196608-1),
        ub/65536, f['vf_calls']/56, min(g['tasks'],g['workers'])/(g['rows']*g['cols']/64))
    assert len(descriptors)==len(NAMES) and all(isfinite(x) and x>=0 for x in descriptors)
    return tuple(map(log1p,descriptors))
def decide(records,weights):
    scores={};vectors={}
    for name,r in records.items():
        if not r['eligible']:continue
        vectors[name]=encode(r['features'],r['layout'])
        scores[name]=fsum(v*w for v,w in zip(vectors[name],weights,strict=True))
    priority=['fixed','structure','pre','parallel','wide','compact']
    if not scores:return 'fixed',scores
    best=min(scores,key=lambda x:(scores[x],priority.index(x)))
    if 'fixed' in scores and scores['fixed']-scores[best]<0.02:best='fixed'
    return best,scores

WEIGHTS=(0.226718453855544, 0.0, 0.0, 0.029362722162978663, 0.18567117764634425, 0.0, 0.0, 0.0, 0.3060309009462471, 0.0, 0.060051954446534835, 0.4236361990000244, 0.0, 0.18291157177222891)

def select(records):
    model,scores=decide(records,WEIGHTS)
    def traffic(name):
        f=records[name]['features']
        return f['ub_read_bytes']+f['ub_write_bytes']
    canonical=['fixed','structure','pre','parallel','wide','compact']
    return dict(model=model,costs={k:dict(cost=scores[k],traffic=traffic(k)) for k in scores},
        traffic=min(scores,key=lambda k:(traffic(k),canonical.index(k))) if scores else 'fixed',
        reason='frozen ridge with two percent log margin' if scores else 'no verified features')
