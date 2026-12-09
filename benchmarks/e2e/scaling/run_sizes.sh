#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Growth item 3b: run R and scTidy concurrently (2 single-threaded processes) for the given sizes, in order.
# usage: run_sizes.sh PYTHON RSCRIPT R_SCRIPTS_DIR SCALING_DIR SIZE [SIZE ...]
#   (e.g. ... 10000; ... 25000 50000 100000 200000); absolute paths; SCALING_DIR holds subsets/ (build_subsets.py),
#   runs/ and logs/.
# Before 100k/200k: stop if `free -g` available memory < 150 GB.
# SEED (env, default 1): seed 1 writes runs/n<size>/{r,py}; any other seed writes runs/n<size>/{r,py}_seed<SEED>
# (10k seed baseline, amendment 2026-11-29).
set -u
USAGE="usage: run_sizes.sh PYTHON RSCRIPT R_SCRIPTS_DIR SCALING_DIR SIZE [SIZE ...]"
case "${1:-}" in -h|--help) echo "$USAGE"; exit 0;; esac
[ $# -ge 5 ] || { echo "$USAGE" >&2; exit 2; }
PY=$1; RS=$2; RSCRIPTS=$3; B=$4; shift 4; SC=$(cd "$(dirname "$0")" && pwd)
SEED=${SEED:-1}; if [ "$SEED" = 1 ]; then SFX=""; else SFX="_seed$SEED"; fi
mkdir -p $B/logs
for n in "$@"; do
  if [ "$n" -ge 100000 ]; then
    avail=$(free -g | awk '/^Mem:/ {print $7}')
    echo "n$n free -g available ${avail} GB"
    if [ "$avail" -lt 150 ]; then echo "STOP: available memory ${avail} GB < 150 GB before n$n"; exit 2; fi
  fi
  D=$B/subsets/n$n
  mkdir -p $B/runs/n$n
  echo "n$n seed $SEED start $(date +%FT%T)"
  $PY -I -B $SC/run_one.py R  $D $B/runs/n$n/r$SFX  $SEED $B/runs/n$n/ext_r$SFX.json  $B/logs/n${n}_r$SFX.log $PY $RS $RSCRIPTS > /dev/null 2>&1 &
  pr=$!
  $PY -I -B $SC/run_one.py Py $D $B/runs/n$n/py$SFX $SEED $B/runs/n$n/ext_py$SFX.json $B/logs/n${n}_py$SFX.log $PY $RS $RSCRIPTS > /dev/null 2>&1 &
  pp=$!
  wait $pr; echo "n$n R runner exit $?"; wait $pp; echo "n$n Py runner exit $?"
  cat $B/runs/n$n/ext_r$SFX.json $B/runs/n$n/ext_py$SFX.json 2>/dev/null | grep -E '"(exit_code|wall_s|child_maxrss_gib)"' | tr -d '\n'; echo
  echo "n$n end $(date +%FT%T)"
done
