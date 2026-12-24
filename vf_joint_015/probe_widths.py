"""Generate a query-block ablation with a fixed causal upper bound, order of K/V blocks and rounding."""
from pathlib import Path
src=Path(__file__).resolve().parent
s=(src/'e2e_port'/'attention15.py').read_text(encoding='utf8')
def edit(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,b)
edit('Isolated attention tests on the four VF011 Mistral coordinates. No model execution.','Isolated causal attention with different query-block heights. No model execution.')
edit('import adapter15 as a','import adapter15 as a\nimport candidate_plugin as plugin\nheight=int(sys.argv[2]);assert height in (32,64)')
edit("prefix='attention-'+sys.argv[1]","prefix='width-'+str(height)+'-'+sys.argv[1]")
edit("        e.launch(k.attention_kernel,(b,32,math.ceil(s/16)),args)","""        bm=16 if p=='A' else height
        args=(*args[:12],bm,*args[13:])
        e.launch(plugin.causal_attention,(b,32,math.ceil(s/bm)),args)""")
edit("    assert rec['A']['logical']==rec['B']['logical']","""    assert rec['A']['logical'][0]['args'][:12]==rec['B']['logical'][0]['args'][:12]
    assert all(r['events'][0]['kernel']=='causal_attention'for r in rec.values())""")
edit("    for b,s0 in ((1,512),(4,1024)):\n        case(b,s0,1,s0+127)","    for b,s0 in ((1,512),(4,1024),(1,128)):")
(src/'probe_attention.py').write_bytes(s.encode('utf8'))
