"""Train on two designated development shapes only. Not a test-set accuracy estimate."""
import hashlib,itertools,json,math,statistics
from pathlib import Path
from model import encode,decide,NAMES
D=Path(__file__).resolve().parent
source=D/'calibration.json'
def load():
    data=source.read_bytes()
    if hashlib.sha256(data).hexdigest()!='96150c78ce4d9bbfa832fa04dd2a7e392d9e3d6202c4c62583a8ebb39253186d':
        raise ValueError('Calibration data changed')
    return json.loads(data)

def design(data):
    rows=[]
    for k,(rec,t) in sorted(data.items()):
        v={x:encode(u['features'],u['layout'])for x,u in rec.items()if u['eligible']}
        pairs=list(itertools.combinations(sorted(v),2))
        for x,y in pairs:
            d=tuple(a-b for a,b in zip(v[x],v[y]))
            ratio=statistics.median(math.log(a/b) for a,b in zip(t[x],t[y]))
            rows.append((k,x,y,d,ratio,1/len(pairs)))
    return rows
def solve(rows,reg=0.2):
    # Coordinate descent for nonnegative ridge with equal total weight per launch.
    w=[0.]*len(NAMES)
    for epoch in range(10000):
        prev=w[:]
        for j in range(len(w)):
            num=0.;den=reg
            for _,_,_,v,y,s in rows:
                r=y-math.fsum(vi*wi for vi,wi in zip(v,w))+v[j]*w[j]
                num+=s*v[j]*r
                den+=s*v[j]*v[j]
            w[j]=max(0.,num/den)
        if max(abs(x-y) for x,y in zip(w,prev))<1e-11:break
    assert epoch<9999
    return w
if __name__=='__main__':
    data=load();rows=design(data)
    w=solve(rows)
    print(len(rows),dict(zip(NAMES,w)))
    replay=[]
    for k,(r,t)in sorted(data.items()):
        if len(t)<3:continue
        a,s=decide(r,w)
        oracle=min(s,key=lambda x:statistics.geometric_mean(t[x]))
        ratio=statistics.geometric_mean(t[a])/statistics.geometric_mean(t[oracle])
        print(k,a,oracle,round(ratio,3))
        replay.append(dict(configuration=k,pick=a,oracle=oracle,extra=ratio,scores=s))
    from cost import WEIGHTS
    if len(data)!=26 or len(rows)!=31 or not all(math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-11) for a,b in zip(w,WEIGHTS,strict=True)):
        raise RuntimeError('Training replay differs from the frozen model')
    print('Reproduced all 14 coefficients from 31 pairs. No deployment files modified.')
