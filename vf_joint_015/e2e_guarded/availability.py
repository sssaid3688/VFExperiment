"""Cooperative process admission on Linux. No management CLI queries."""
import os,time
from pathlib import Path
class Busy(Exception):pass
def admission_status(dev):
 # Check only for concurrent local benchmark/measurement workers on this device.
 workers=[]; seen=0
 for p in Path('/proc').iterdir():
  if not p.name.isdecimal() or int(p.name) in (os.getpid(),os.getppid()):continue
  try:
   if p.stat().st_uid!=os.getuid():continue
   argv=(p/'cmdline').read_bytes().split(bytes([0]))
   if not argv or not Path(os.fsdecode(argv[0])).name.startswith('python'):continue
   if not any(Path(os.fsdecode(x)).name in {'measure.py','worker.py','device_entry.py'}for x in argv[1:5]):continue
   seen+=1
   env=dict(s.split(b'=',1)for s in (p/'environ').read_bytes().split(bytes([0]))
            if s.startswith((b'VF_DEVICE_ID=',b'ASCEND_RT_VISIBLE_DEVICES=',b'DEVICE=')))
   devices=env.get(b'ASCEND_RT_VISIBLE_DEVICES',env.get(b'VF_DEVICE_ID',env.get(b'DEVICE',b'')))
   if str(dev).encode() in devices.split(b','):workers.append(int(p.name))
  except (PermissionError,FileNotFoundError,ProcessLookupError):continue
 admission=dict(device=dev,time=time.time(),pid=os.getpid(),locks=2,visible_sibling_workers=seen,conflicts=workers)
 if workers:raise Busy(admission)
 return admission
