"""VF-015-C: issued attention rows are costed per task under the original service equation."""
from math import ceil
def choose(b,s,hq,hk,d,cap):
    assert s>1 and s<=cap and d in (64,128) and hq%hk==0
    menu=[]
    for bm in (16,32,64):
        blocks=ceil(s/bm)
        tasks=b*hq*blocks
        tiles=ceil(s/64)
        repeats=sum(ceil(min(s,(i+1)*bm)/64)for i in range(blocks))
        cube=3*bm*64*d/4096
        ub=(3*64*d*2+bm*64*4*8+bm*d*4)/256
        vector=2*bm*(9+3*ceil(64/64))
        per=max(cube,ub,vector)+125
        work=tasks*repeats/blocks*per
        span=tiles*per
        waves=ceil(tasks/28)
        cost=max(span,work/28)+0.35*span*(waves-tasks/28)
        menu.append(dict(bm=bm,blocks=blocks,tasks=tasks,per=per,tiles=tiles,repeats=repeats,
                         work=work,span=span,waves=waves,cost=cost))
    bm=min(menu,key=lambda r:r['cost'])['bm']
    return dict(bm=bm,bn=64,menu=menu)
