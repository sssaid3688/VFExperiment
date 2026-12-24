from pathlib import Path
import json
from model_runtime.registry import cases
ROOT=Path(__file__).resolve().parent
PROFILES={p:dict(enable_vf_fusion=p=="B",vf_fusion_mode="ub-aware-max-parallel",vf_merge_level=0,enable_auto_vectorize_v2=True) for p in "AB"}
CAPS={p:[1,0] for p in PROFILES}
def models():return cases()
def save(path,obj):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False));tmp.replace(path)
