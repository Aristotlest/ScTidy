#!/usr/bin/env bash
# Full-pipeline scDblFinder 1.28.0 (R) vs scTidy comparison on synthetic data.
# Usage: run_all.sh WORK_DIR [JOBS]. WORK_DIR receives data/, runs/, logs/.
# RSCRIPT / PYTHON select the interpreters (defaults: $SCTIDY_RSCRIPT, the R 4.6.2
# reference Rscript, and `python` of the scTidy environment). Single-threaded BLAS/OpenMP; JOBS parallel runs (default 12).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); repo=$(cd "$here/../../.." && pwd)
work=${1:?work dir}; jobs=${2:-12}
RSCRIPT=${RSCRIPT:-${SCTIDY_RSCRIPT:?set SCTIDY_RSCRIPT (or RSCRIPT) to the R reference Rscript}}
PYTHON=${PYTHON:-python}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH="$repo"
mkdir -p "$work/data" "$work/runs" "$work/logs"
[ -f "$work/data/S3/scenario.json" ] || "$RSCRIPT" --vanilla "$here/simulate.R" "$work/data"
for s in S1 S2 S3; do for m in random cluster; do for seed in 1 2 3 4 5; do
  echo "r $s $m $seed"; echo "py $s $m $seed"
done; done; done | xargs -P "$jobs" -L 1 bash -c '
  side=$0; s=$1; m=$2; seed=$3; stem="'"$work"'/runs/${side}_${s}_${m}_s${seed}"
  if [ "$side" = r ]; then "'"$RSCRIPT"'" --vanilla "'"$here"'/run_r.R" "'"$work"'/data/$s" $m $seed "$stem.csv"
  else "'"$PYTHON"'" -B "'"$here"'/run_py.py" "'"$work"'/data/$s" $m $seed "$stem.csv"; fi \
    > "'"$work"'/logs/${side}_${s}_${m}_s${seed}.log" 2>&1 || { echo "FAILED $side $s $m $seed"; exit 255; }'
"$PYTHON" -B "$here/compare.py" "$work/data" "$work/runs" "$here/comparison.json" "$here/comparison.md"
