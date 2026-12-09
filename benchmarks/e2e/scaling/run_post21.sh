#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Batch 21 rerun (2026-11-30): scTidy after scDblFinder doNorm + Brent threshold; R seed 1 unchanged.
# Three chains, each single-threaded (<= 3 concurrent processes): A = Py seed 1 all sizes (timing table),
# B = R seed 2 n100000 then Py seed 2 n100000, C = Py seed 2 n200000 then n10000.
# usage: run_post21.sh PYTHON RSCRIPT R_SCRIPTS_DIR SCALING_DIR   (absolute paths; SCALING_DIR as for run_sizes.sh)
set -u
USAGE="usage: run_post21.sh PYTHON RSCRIPT R_SCRIPTS_DIR SCALING_DIR"
case "${1:-}" in -h|--help) echo "$USAGE"; exit 0;; esac
[ $# -eq 4 ] || { echo "$USAGE" >&2; exit 2; }
PY=$1; RS=$2; RSCRIPTS=$3; B=$4; SC=$(cd "$(dirname "$0")" && pwd)
one() { # route n seed
  local sfx=""; [ "$3" != 1 ] && sfx="_seed$3"; local r=$(echo $1 | tr 'A-Z' 'a-z'); [ $r = r ] || r=py
  $PY -I -B $SC/run_one.py $1 $B/subsets/n$2 $B/runs/n$2/$r$sfx $3 $B/runs/n$2/ext_$r$sfx.json $B/logs/n$2_$r$sfx.log $PY $RS $RSCRIPTS > /dev/null 2>&1
  echo "$1 n$2 seed$3 exit $? $(date +%FT%T)" >> $B/logs/run_post21_status.txt
}
( for n in 10000 25000 50000 100000 200000; do one Py $n 1; done ) &
( one R 100000 2; one Py 100000 2 ) &
( one Py 200000 2; one Py 10000 2 ) &
wait; echo "ALL DONE $(date +%FT%T)" >> $B/logs/run_post21_status.txt
