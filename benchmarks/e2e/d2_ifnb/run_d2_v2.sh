#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# D2 v2 (post-fix) Python runs, Stage A v2 and evaluation. R runs are the v1 ones (symlinked).
# usage: run_d2_v2.sh PYTHON DATA_DIR WORK_DIR   (absolute paths)
#   DATA_DIR = GSE96583 batch-2 files; WORK_DIR holds d2_full/ (v1 R runs r_s1..5), d2_full_v2/ (r_s1..5 linked to the
#   v1 R runs before this script is started) and logs/.
set -u
USAGE="usage: run_d2_v2.sh PYTHON DATA_DIR WORK_DIR"
case "${1:-}" in -h|--help) echo "$USAGE"; exit 0;; esac
[ $# -eq 3 ] || { echo "$USAGE" >&2; exit 2; }
PY=$1; DATA=$2; E=$3; SC=$(cd "$(dirname "$0")" && pwd)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd /tmp
for s in 1 2 3 4 5; do
  ( st=$(date +%s); $PY -I -B $SC/d2_full_py_v2.py $DATA $E/d2_full_v2/py_s$s $s $E/d2_full/r_s1 > $E/logs/d2_full_v2_py_s$s.log 2>&1; echo "py_s$s exit $? wall $(( $(date +%s)-st ))s" ) &
done
( $PY -I -B $SC/d2_stageA_v2.py $DATA $E/d2_full/r_s1 $E/d2_full_v2/stageA_s1 > $E/logs/d2_stageA_v2.log 2>&1; echo "stageA_v2 exit $?" ) &
wait
$PY -I -B $SC/d2_evaluate.py $E/d2_full_v2 $E/d2_full_v2/evaluation > $E/logs/d2_evaluate_v2.log 2>&1; echo "evaluate_v2 exit $?"
