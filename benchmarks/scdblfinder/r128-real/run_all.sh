#!/usr/bin/env bash
# Usage: run_all.sh WORK_DIR [JOBS]. Extracts the 16 benchmark RDS files, runs R and ScTidy (seeds 1-5), compares.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); repo=$(cd "$here/../../.." && pwd)
work=${1:?work dir}; jobs=${2:-20}
SRC=${SRC:?set SRC to the directory of extracted scDblFinder benchmark .rds files}
RSCRIPT=${RSCRIPT:-${SCTIDY_RSCRIPT:?set SCTIDY_RSCRIPT (or RSCRIPT) to the R reference Rscript}}
PYTHON=${PYTHON:-python}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH="$repo"
mkdir -p "$work/data" "$work/runs" "$work/logs"
for f in "$SRC"/*.rds; do id=$(basename "$f" .rds)
  [ -f "$work/data/$id/labels.tsv" ] || "$RSCRIPT" --vanilla "$here/../extract_rds.R" "$f" "$work/data/$id" "$id"; done
for f in "$SRC"/*.rds; do id=$(basename "$f" .rds); for seed in 1 2 3 4 5; do echo "r $id $seed"; echo "py $id $seed"; done; done |
  xargs -P "$jobs" -L 1 bash -c '
  side=$0; id=$1; seed=$2; stem="'"$work"'/runs/${side}_${id}_s${seed}"
  [ -f "$stem.json" ] && exit 0
  if [ "$side" = r ]; then "'"$RSCRIPT"'" --vanilla "'"$here"'/run_r.R" "'"$work"'/data/$id" $seed "$stem.csv"
  else "'"$PYTHON"'" -B "'"$here"'/run_py.py" "'"$work"'/data/$id" $seed "$stem.csv"; fi \
    > "'"$work"'/logs/${side}_${id}_s${seed}.log" 2>&1 || { echo "FAILED $side $id $seed"; exit 255; }'
"$PYTHON" -B "$here/compare.py" "$work/data" "$work/runs" "$here/comparison.json" "$here/comparison.md"
