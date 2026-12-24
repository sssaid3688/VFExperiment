#!/bin/bash
set -eu
here=$(cd "$(dirname "$0")" && pwd -P)
: "${VF015_MAIN:?Set the absolute path of the approved main campaign}"
: "${VF015_RULE_PINS:?Set the absolute path of the reviewed pin manifest}"
export VF015_MAIN VF015_RULE_PINS
pin_name=$(basename "$VF015_RULE_PINS" .json)
export VF015_OUT="${VF015_RULE_OUT:-$here/runs/$pin_name}"
export VF015_SCHEDULE="$VF015_MAIN/frozen_schedule.json"
export DEVICE=1
if [ "$#" -ne 1 ]; then echo "One model key is required" >&2;exit 2;fi
@VF_VENV@/bin/python -B - "$here" "$1" <<'PY'
import sys,os
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from rule_common import admit,filesystem,PINS,digest
main=Path(os.environ['VF015_MAIN']).resolve()
out=Path(os.environ['VF015_OUT']).resolve()
assert all(Path(os.environ[k]).is_absolute() for k in ('VF015_RULE_PINS','VF015_OUT','VF015_MAIN'))
assert main not in (out,*out.parents)
assert digest(main/'env015.sh')==PINS['source']['env015.sh']
assert len(admit(filesystem(main/'runs'),sys.argv[2])['results'])==3
PY
exec bash "$VF015_MAIN/env015.sh" "$here/run_rule.py" "$1"
