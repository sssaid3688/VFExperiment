"""Reject framework arithmetic while permitting allocation, views and exact copies."""
from torch.utils._python_dispatch import TorchDispatchMode

class OnlyTriton(TorchDispatchMode):
 def __init__(self,counter):super().__init__();self.counter=counter
 def __torch_dispatch__(self,func,types,args=(),kwargs=None):
  kwargs=kwargs or {};name=str(func)
  exact_transfers=name.startswith(('aten.to.','aten._to_copy.','aten.copy_.'))
  if exact_transfers:
   bound={a.name:v for a,v in zip(func._schema.arguments,args)};bound.update(kwargs)
   source=bound.get('self');dtype=bound.get('dtype')
   other=bound.get('other')
   if other is not None and hasattr(other,'dtype'):dtype=other.dtype
   if dtype is not None and dtype!=source.dtype:raise RuntimeError('DEVICE_DTYPE_ARITHMETIC_FORBIDDEN '+name)
   if name.startswith('aten.copy_.'):
    source_tensor=bound.get('src')
    if source_tensor is None or source_tensor.dtype!=source.dtype or source_tensor.shape!=source.shape:raise RuntimeError('NONEXACT_COPY_FORBIDDEN '+name)
  else:
   allowed=['aten.empty','aten.empty_like','aten.empty_strided','aten.view','aten._unsafe_view','aten.alias','aten.detach','aten.as_strided']
   if not any(name.startswith(n+'.') or name==n for n in allowed):raise RuntimeError('DEVICE_ARITHMETIC_FALLBACK_FORBIDDEN '+name)
  self.counter[name]=self.counter.get(name,0)+1
  return func(*args,**kwargs)
