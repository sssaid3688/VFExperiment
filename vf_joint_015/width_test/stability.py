"""Within-session sensitivity for measured VF-015 schedules, no pairing across sessions."""
import csv,sys
from pathlib import Path
from math import isclose
import numpy as np
D=Path(__file__).resolve().parent
ROOT=D.parent
def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(path,data):
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=data[0],lineterminator='\n');w.writeheader();w.writerows(data)
def gm(v,axis=None):return np.exp(np.mean(np.log(v),axis=axis))
def drop(x):return (1-1/x)*100
def compare(src,arms):
    rng=np.random.default_rng(15028)
    cases=rows(src/'cases.csv');pairs=rows(src/'pairs.csv')
    assert len(cases)==18 and len(pairs)==180 and len({c['id'] for c in cases})==18
    # Bootstrap only the observed rounds. Fix the requests and the 5+5 sequence allocation.
    x,y=arms
    ratios=[];values=[]
    for c in cases:
        g=[r for r in pairs if r['id']==c['id']]
        assert len(g)==10 and all(sum(p['order']==k for p in g)==5 for k in (arms,arms[::-1]))
        assert int(c['equal_pairs'])==10
        g=sorted(g,key=lambda p:(p['order']!=arms,int(p['index'])))
        a=np.array([[[float(p[f'{k}_{metric}_ms'])for metric in ('total','ttft','decode')]for k in arms]for p in g])
        assert (a>0).all() and np.allclose(a[:,:,0],a[:,:,1]+a[:,:,2],rtol=0,atol=1e-5)
        q=a[:,0,:]/a[:,1,:]
        assert isclose(np.median(q[:,0]),float(c['normalized_x']),abs_tol=1.e-9)
        if arms=='RC':assert int(c['decode_changes'])==0
        ratios.append(q);values.append(a)
    q=np.array(ratios);a=np.array(values)
    boot=np.empty((len(cases),10000))
    for i in range(len(cases)):
        at=rng.integers(0,5,(10000,10));at[:,5:]+=5
        boot[i]=np.median(q[i,:,0][at],axis=1)
    out=[]
    for label,idx in [('all',list(range(18))),('excluding_b16',[i for i,r in enumerate(cases)if r['B']!='16'])]+[
            (f'b{b}',[i for i,r in enumerate(cases)if r['B']==str(b)])for b in [1,4,16]]:
        r=q[idx];v=a[idx]
        typical=np.median(r,axis=1)
        overall=gm(typical,axis=0)
        lower,upper=np.percentile(drop(gm(boot[idx],axis=0)),[2.5,97.5])
        order=[drop(gm(np.median(r[:,j:j+5,0],axis=1)))for j in (0,5)]
        out.append(dict(arms=arms,subset=label,cases=len(idx),pairs=len(idx)*10,
            drop_pct=drop(overall[0]),ttft_pct=drop(overall[1]),decode_pct=drop(overall[2]),
            bootstrap_lo=lower,bootstrap_hi=upper,first_control_pct=order[0],first_candidate_pct=order[1],
            leave_one_out_min=min(drop(gm(np.delete(typical[:,0],i)))for i in range(len(idx))),
            leave_one_out_max=max(drop(gm(np.delete(typical[:,0],i)))for i in range(len(idx))),
            summed_ms_drop_pct=100*(1-v[:,:,1,0].sum()/v[:,:,0,0].sum()),
            cases_over_3_pct=int(np.sum(drop(typical[:,0])>=3)),wins=int(np.sum(r[:,:,0]>1))))
    return out
def main(tag,width=None):
    data=compare(ROOT/'e2e_results'/tag,'AB')+compare(ROOT/'e2e_rule'/tag,'RB')
    if width:
        data+=compare(D/width,'RC')
        write(D/width/'stability.csv',data)
    for r in data:
        if r['subset']=='all':
            print(r['arms'],'total, TTFT, decode, repeat range, orders',*(round(r[k],3)for k in
                ('drop_pct','ttft_pct','decode_pct','bootstrap_lo','bootstrap_hi','first_control_pct','first_candidate_pct')))
if __name__=='__main__':main(*sys.argv[1:])
