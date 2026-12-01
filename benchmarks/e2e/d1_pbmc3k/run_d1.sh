#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# D1 (PBMC3k) full run: R seeds 2-5 (seed 1 already run by the same script) and Py seeds 1-5 concurrently
# (9 single-threaded processes, <= 12 cores), then Stage A on each R seed (5 processes), then evaluation.
# usage: run_d1.sh PYTHON RSCRIPT R_SCRIPTS_DIR DATA_DIR WORK_DIR   (absolute paths)
#   DATA_DIR = 10x filtered_gene_bc_matrices/hg19; WORK_DIR holds d1_full/ (d1_full/r_s1 must exist) and logs/.
set -u
USAGE="usage: run_d1.sh PYTHON RSCRIPT R_SCRIPTS_DIR DATA_DIR WORK_DIR"
case "${1:-}" in -h|--help) echo "$USAGE"; exit 0;; esac
[ $# -eq 5 ] || { echo "$USAGE" >&2; exit 2; }
PY=$1; RS=$2; RSCRIPTS=$3; DATA=$4; E=$5; SC=$(cd "$(dirname "$0")" && pwd)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RCPP_PARALLEL_NUM_THREADS=1 MPLBACKEND=Agg
cd /tmp
test -f $E/d1_full/r_s1/r_session.txt || { echo "r_s1 missing"; exit 1; }
for s in 2 3 4 5; do
  ( st=$(date +%s%N); $RS --vanilla $SC/d1_full_r.R $DATA $E/d1_full/r_s$s $s $RSCRIPTS > $E/logs/d1_full_r_s$s.log 2>&1; ec=$?; echo "r_s$s exit $ec wall_ms $(( ($(date +%s%N) - st) / 1000000 ))" ) &
done
for s in 1 2 3 4 5; do
  ( st=$(date +%s%N); $PY -I -B $SC/d1_full_py.py $DATA $E/d1_full/py_s$s $s $E/d1_full/r_s1 > $E/logs/d1_full_py_s$s.log 2>&1; ec=$?; echo "py_s$s exit $ec wall_ms $(( ($(date +%s%N) - st) / 1000000 ))" ) &
done
wait
for s in 1 2 3 4 5; do
  ( $PY -I -B $SC/d1_stageA.py $DATA $E/d1_full/r_s$s $E/d1_full/stageA_s$s > $E/logs/d1_stageA_s$s.log 2>&1; echo "stageA_s$s exit $?" ) &
done
wait
$PY -I -B $SC/d1_evaluate.py $E/d1_full $E/d1_full/evaluation > $E/logs/d1_evaluate.log 2>&1; echo "evaluate exit $?"
