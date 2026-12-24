"""Generate source-compatible grids/tiles. The cost model only receives numeric work descriptors."""
from math import ceil
def variants(op,m,n,ref):
    opts=ref['options']; grid=ref['grid']; size=m*n
    flat=op in ('silu','gelu_tanh','sigmoid','relu')
    def layout(change):
        x={**opts,**change}
        g=change.get('grid',grid)
        if flat:
            rows=1;cols=x.get('BLOCK_SIZE',x.get('tile_size'))
            tasks=ceil(size/cols);ntiles=1
        else:
            rows=x.get('BLOCK_SIZE_M',x.get('BLOCK_M',x.get('BLOCK_ROWS',1)))
            cols=x.get('BLOCK_SIZE_N',x.get('BLOCK_N',x.get('BLOCK_COLS',x.get('TILE_N',n))))
            tasks=ceil(m/rows);ntiles=ceil(n/cols)
        return dict(tasks=tasks,workers=min(56,g[0]),rows=rows,cols=cols,ntiles=ntiles)
    specs={}
    def add(name,plan,override):
        d=dict(plan=plan,override=override,layout=layout(override))
        if d not in specs.values():specs[name]=d
    add('p0','p0',{})
    add('fixed','staged',{})
    static='chain' if op in ('gelu_tanh','silu','swiglu') else 'staged'
    add('structure',static,{})
    if op=='softmax' and n<=1024:
        add('pre','reduce-pre',{})
    def alt(**kw):
        if all(grid==v if k=='grid' else opts[k]==v for k,v in kw.items()):return
        add('parallel',static,kw)
    if flat:
        if op in ('silu','gelu_tanh'):
            tile=256 if size<=56*256 else 2048
            c=min(56,ceil(size/tile))
            if op=='silu': alt(BLOCK_SIZE=tile,TASKS=ceil(size/tile),grid=[c,1,1])
            else: alt(BLOCK_SIZE=tile,grid=[c])
        else:
            tile=128 if size<=56*128 else 4096
            alt(tile_size=tile,grid=[ceil(size/tile),1,1])
    elif op in ('swiglu','rmsnorm_affine','layernorm','residual_layernorm'):
        alt(BLOCK_SIZE_M=1,grid=[min(m,56)])
    elif op=='log_softmax':
        alt(BLOCK_M=2,grid=[ceil(m/2),1])
    elif op=='softmax' and n>1024:
        alt(BLOCK_COLS=min(n,2048))
    elif op=='sum_reduce' and n<1024 and n%64==0:
        alt(TILE_N=n)
    return specs
