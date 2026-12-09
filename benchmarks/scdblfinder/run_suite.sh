#!/usr/bin/env bash
set -euo pipefail
: "${BENCH_DATA:?set extracted-data directory}"
: "${BENCH_RESULTS:?set private results directory}"
: "${BENCH_SNAPSHOT:?set pre-score snapshot directory}"
: "${BENCH_PROJECT:?set scTidy checkout directory}"
: "${BENCH_PYTHON:?set existing squidpy_an Python executable}"
: "${BENCH_RSCRIPT:?set existing env1119 Rscript executable}"
: "${BENCH_PYTHONPATH:=}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
run(){ "$BENCH_PYTHON" "$BENCH_PROJECT/benchmarks/scdblfinder/runner.py" --dataset "$1" --seed "$2" --data "$BENCH_DATA" --results "$BENCH_RESULTS" --snapshot "$BENCH_SNAPSHOT" --project "$BENCH_PROJECT" --python "$BENCH_PYTHON" --rscript "$BENCH_RSCRIPT" --pythonpath "$BENCH_PYTHONPATH"; }
for d in pbmc-1A-dm pbmc-1B-dm pbmc-1C-dm pbmc-ch hm-6k; do run "$d" 42; done
for d in pbmc-1A-dm pbmc-1B-dm pbmc-1C-dm hm-6k; do for seed in 17 2026; do run "$d" "$seed"; done; done
