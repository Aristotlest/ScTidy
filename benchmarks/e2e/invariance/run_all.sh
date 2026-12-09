#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Item 5: invariance of scTidy outputs across execution conditions (PBMC3k D1 route + UMAP). ≤24 cores total.
# usage: run_all.sh PYTHON DATA_DIR WORK_DIR   (absolute paths; DATA_DIR = PBMC3k filtered_gene_bc_matrices/hg19;
#   WORK_DIR receives out/, logs/ and cache/)
USAGE="usage: run_all.sh PYTHON DATA_DIR WORK_DIR"
case "${1:-}" in -h|--help) echo "$USAGE"; exit 0;; esac
[ $# -eq 3 ] || { echo "$USAGE" >&2; exit 2; }
PY=$1; DATA=$2; I=$3; SC=$(cd "$(dirname "$0")" && pwd)
mkdir -p $I/out $I/logs $I/cache; cd /tmp
T1="OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1"
T8="OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 NUMBA_NUM_THREADS=8"
run() { lab=$1; shift; env INV_LABEL=$lab "$@" $PY -B $SC/run_route.py $DATA $I/out/$lab.json ${COND:-plain} ${REPS:-1} > $I/logs/$lab.log 2>&1; echo "$lab rc=$?" >> $I/logs/status.txt; }
# Phase 1 (parallel, 1+8+1+1+1 threads): fresh caches, distinct conditions
COND=plain REPS=3 run base_t1_cold_rep3 $T1 NUMBA_CACHE_DIR=$I/cache/base PYTHONHASHSEED=0 &
run threads8_cold $T8 NUMBA_CACHE_DIR=$I/cache/t8 PYTHONHASHSEED=0 &
run hashseed12345_cold $T1 NUMBA_CACHE_DIR=$I/cache/hs PYTHONHASHSEED=12345 &
COND=trigger run fastmath_trigger_cold $T1 NUMBA_CACHE_DIR=$I/cache/trig PYTHONHASHSEED=0 &
wait
# Phase 2: warm cache (reuse base cache), and 24 threads alone
run base_t1_warm $T1 NUMBA_CACHE_DIR=$I/cache/base PYTHONHASHSEED=0 &
COND=trigger run fastmath_trigger_warm $T1 NUMBA_CACHE_DIR=$I/cache/base PYTHONHASHSEED=0 &
wait
run threads24_cold OPENBLAS_NUM_THREADS=24 OMP_NUM_THREADS=24 MKL_NUM_THREADS=24 NUMBA_NUM_THREADS=24 NUMBA_CACHE_DIR=$I/cache/t24 PYTHONHASHSEED=0
echo ALLDONE >> $I/logs/status.txt
