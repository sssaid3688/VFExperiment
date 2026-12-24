"""Independent, pure-Python replay of the VF015 service estimate. No archive code execution."""
from math import ceil,prod
import struct,hashlib,json
def digest(data):return hashlib.sha256(data).hexdigest()
def identity(d):return json.dumps({k:d[k]for k in ('kernel','args','grid')},sort_keys=True)
def raw_text(data):
    """Digest raw ELF .text bytes. Device proof.text instead hashes formatted readelf output."""
    assert data[:6]==b'\x7fELF\x02\x01'
    hdr=struct.unpack_from('<16sHHIQQQIHHHHHH',data)
    start,stride,count,strtab=hdr[6],hdr[11],hdr[12],hdr[13]
    assert stride>=64 and 0<strtab<count and start+stride*count<=len(data)
    rows=[struct.unpack_from('<IIQQQQIIQQ',data,start+i*stride)for i in range(count)]
    off,size=rows[strtab][4:6]; names=data[off:off+size]
    matches=[s for s in rows if names[s[0]:].split(b'\0',1)[0]==b'.text']
    assert len(matches)==1
    off,size=matches[0][4:6];assert size>0 and off+size<=len(data)
    return digest(data[off:off+size])
def replay(d,allowed):
    x=d['original'];k=x['kernel'];args=x['args'][:];grid=x['grid'];tag='staged';ev={}
    if k=='attention_kernel' and args[12:15]==[16,64,False] and args[8]in (64,128):
        b,s,hq,hk,dim,cap,offset,kv=args[4:12]
        assert hq%hk==0 and s+offset==kv
        choices=['staged']+[x for x in ('group','causal','causal32')if x in allowed and (s==1)==(x=='group')]
        menu=[]
        for name in choices:
            width=32 if name=='causal32'else 16
            packed=name=='group';prune=name.startswith('causal')
            blocks=ceil((hq//hk if packed else s)/width)
            tasks=b*(hk if packed else hq)*blocks
            tiles=ceil((cap if s==1 else s)/64)
            scans=sum(ceil(min(s,(t+1)*width)/64)for t in range(blocks))if prune else tiles*blocks
            # Preserve floating-point order of the published estimate.
            unit=125+max(3*width*64*dim/4096,(384*dim+2048*width+4*width*dim)/256,24*width)
            loads=tasks*scans/blocks*unit; span=unit*tiles
            cost=max(span,loads/28)+0.35*span*(ceil(tasks/28)-tasks/28)
            menu.append(dict(tag=name,bm=width,tiles=tiles,tasks=tasks,serial=span,work=loads,cost=cost))
        chosen=min(menu,key=lambda v:v['cost']); tag=chosen['tag'];args[12]=chosen['bm']
        ev=dict(menu=menu,criterion='predicted critical wave time',columns=64)
        if tag=='group':
            k='grouped_decode';grid=[b,hk,ceil((hq//hk)/args[12])]
        if tag.startswith('causal'):
            k='causal_attention';grid=[b,hq,ceil(s/args[12])]
    elif k in ('act_fwd','vector_kernel') and 'vector'in allowed:
        flat=k=='act_fwd'; cols=args[2]if flat else args[4];rows=1 if flat else args[3]//cols
        if not flat and (('guard-short-row' in allowed and rows<56) or
                         ('guard-row-tail' in allowed and cols%args[-1]!=0)):
            assert d['tag']=='staged' and identity(x)==identity(d) and d['evidence']=={}
            return
        menu=[]
        for tile in sorted({args[-1],256,512,1024,2048,4096}):
            tasks=rows*ceil(cols/tile);wave=80+(tile//64)*(12 if flat else 4)
            cost=max(wave,wave*tasks/56)+0.35*wave*(ceil(tasks/56)-tasks/56)
            menu.append(dict(tile=tile,cost=cost))
        t=min(menu,key=lambda v:v['cost'])['tile']
        tag='vector';args[-1]=t;ev=dict(menu=menu)
        grid=[ceil(cols/t),1,1]if flat else [rows,ceil(cols/t),1]
    assert (d['tag'],d['kernel'],d['grid'],d['args'],d['evidence'])==(tag,k,grid,args,ev),(k,tag,d)
def routes(logical,physical,decisions,cut,arm,menu,events):
    assert len(logical)==len(physical)==2*cut
    dmap={}
    if decisions is not None:
        assert list(dict.fromkeys(identity(x) for x in logical))==[identity(t['original'])for t in decisions]
        for t in decisions:
            if arm=='B':replay(t,menu)
            else:assert t['tag']=='staged'and identity(t)==identity(t['original'])and not t['evidence']
            dmap[identity(t['original'])]=t
    used=set()
    for j,(src,out) in enumerate(zip(logical,physical)):
        key=identity(src);t=dmap.get(key)
        assert not src.get('params')and not out.get('params')
        if t:
            if key not in used:
                assert t['phase']==('prefill' if j<cut else 'decode')
                used.add(key)
            assert identity(t)==identity(out)
            ev=[v for v in events if v['object']==out['binary'] and v['kernel']==t['kernel']
                       and v['ctx']['source_sha256']==t['source']]
            assert ev
            if all(v['grid']!=t['grid']for v in ev):
                # The row count is a launch argument to the grid. Normalizers specialize only on width/epsilon.
                assert t['kernel']in ('rms_fwd','ln_fwd')and identity(src)==identity(t)and t['grid'][1:]==[1,1]
                assert prod(t['args'][0][:-1])==t['grid'][0]
        else:assert arm=='A' and decisions is None and identity(src)==identity(out)
    return dmap
