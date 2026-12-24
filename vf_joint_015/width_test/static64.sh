#!/bin/bash
set -eu
umask 077
here=$(cd "$(dirname "$0")" && pwd -P)
: "${VF015_MAIN:?Set the approved service-2 campaign path}"
: "${VF015_RULE_PINS:?Set the service-2 manifest path}"
export VF015_MAIN VF015_RULE_PINS
export VF015_RULE_DIR="${VF015_RULE_DIR:-$here/../e2e_rule}"
export VF015_WIDTH_OUT="${VF015_WIDTH_OUT:-$here/timed}"
export VF015_OUT="${VF015_STATIC_OUT:-$here/static64}"
export VF015_SCHEDULE="$VF015_MAIN/frozen_schedule.json" DEVICE=1
if [ "$#" -ne 1 ]; then echo "static64.sh MODEL" >&2;exit 2;fi
@VF_VENV@/bin/python -B "$here/static64.py" --admit "$1"
exec bash "$VF015_MAIN/env015.sh" "$here/static64.py" "$1"
