#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# D3 run driver. usage: run_d3.sh PYTHON RSCRIPT R_SCRIPTS_DIR VIS_DIR WORK_DIR "SEEDS"   (e.g. "1" or "2 3 4 5")
#   absolute paths; WORK_DIR holds d3_full/ (d3_full/reference from d3_build_reference.py) and logs/.
# R and Py seeds run concurrently as single-threaded processes (2 per seed; <= 24 cores in total).
set -u
USAGE="usage: run_d3.sh PYTHON RSCRIPT R_SCRIPTS_DIR VIS_DIR WORK_DIR SEEDS"
case "${1:-}" in -h|--help) echo "$USAGE"; exit 0;; esac
[ $# -eq 6 ] || { echo "$USAGE" >&2; exit 2; }
PY=$1; RS=$2; RSCRIPTS=$3; VIS=$4; E=$5; SEEDS=$6; SC=$(cd "$(dirname "$0")" && pwd)
REF=$E/d3_full/reference
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RCPP_PARALLEL_NUM_THREADS=1 MPLBACKEND=Agg
cd /tmp
for s in $SEEDS; do
  ( st=$(date +%s%N); $RS --vanilla $SC/d3_full_r.R $VIS $REF $E/d3_full/r_s$s $s $RSCRIPTS > $E/logs/d3_full_r_s$s.log 2>&1; ec=$?; echo "r_s$s exit $ec wall_ms $(( ($(date +%s%N) - st) / 1000000 ))" ) &
  ( st=$(date +%s%N); $PY -I -B $SC/d3_full_py.py $VIS $REF $E/d3_full/py_s$s $s --full-diag > $E/logs/d3_full_py_s$s.log 2>&1; ec=$?; echo "py_s$s exit $ec wall_ms $(( ($(date +%s%N) - st) / 1000000 ))" ) &
done
wait
