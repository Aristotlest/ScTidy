#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Main controller: rerun the D3 ScTidy route (5 seeds) after batch 20 (exact QP + L1 + R RNG replay); R runs unchanged.
# usage: run_d3_py_post20.sh PYTHON VIS_DIR WORK_DIR   (absolute paths; WORK_DIR as for run_d3.sh)
set -u
USAGE="usage: run_d3_py_post20.sh PYTHON VIS_DIR WORK_DIR"
case "${1:-}" in -h|--help) echo "$USAGE"; exit 0;; esac
[ $# -eq 3 ] || { echo "$USAGE" >&2; exit 2; }
PY=$1; VIS=$2; E=$3; SC=$(cd "$(dirname "$0")" && pwd)
REF=$E/d3_full/reference
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
cd /tmp
for s in 1 2 3 4 5; do
  ( st=$(date +%s); $PY -I -B $SC/d3_full_py.py $VIS $REF $E/d3_full/py_s$s $s --full-diag > $E/logs/d3_full_py_post20_s$s.log 2>&1; echo "py_s$s exit $? wall $(( $(date +%s)-st ))s" >> $E/logs/d3_post20_status.txt ) &
done
wait
$PY -I -B $SC/d3_evaluate.py $E/d3_full $E/d3_full/evaluation > $E/logs/d3_evaluate_post20.log 2>&1; echo "evaluate exit $?" >> $E/logs/d3_post20_status.txt
