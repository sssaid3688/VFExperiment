#!/bin/bash
set -eu
umask 077
here=$(cd "$(dirname "$0")" && pwd -P)
: "${VF015_MAIN:?Set the absolute path of the matching main campaign}"
: "${VF015_RULE_PINS:?Set the absolute path of its reviewed manifest}"
export VF015_MAIN VF015_RULE_PINS
export VF015_RULE_DIR="${VF015_RULE_DIR:-$here/../e2e_rule}"
export VF015_OUT="${VF015_WIDTH_OUT:-$here/runs}"
export VF015_SCHEDULE="$VF015_MAIN/frozen_schedule.json"
export DEVICE=1
if [ "$#" -lt 1 ]; then echo "run_width.sh MODEL [REQUEST_ID ...]" >&2;exit 2;fi
@VF_VENV@/bin/python -B "$here/run_width.py" --admit "$@"
exec bash "$VF015_MAIN/env015.sh" "$here/run_width.py" "$@"
