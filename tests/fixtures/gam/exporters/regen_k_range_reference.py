"""Regenerate ``run-20261112-k-range/oracle/reference.csv`` with the installed R/mgcv.

The archived ``docs/validation/gam/run-20261112-k-range/oracle/reference.R``
reads ``input.csv`` with ``read.csv``, whose decimal parser returns a value one
ulp away from the correctly rounded float64 for some ``uneven`` x values.  This
driver instead parses ``input.csv``/``grid.csv`` with
``float_precision='round_trip'`` (the float64 values the CSV text encodes, as
stored in ``tests/data/gam_high_k_r_reference.json``) and fits them through
``gam_cs_refit.R`` (raw float64 transfer, echo-checked bit for bit by
``export_gam_references.run_r``).  The mgcv call is that of the archived
``reference.R``: ``gam(y ~ s(x, bs = "cs", k = k), method = "REML")`` with
default control, ``mp = ncol(totalPenaltySpace(...)$Z)``.  The R-written
``reference.csv`` (same columns and ``%.17g`` format) is copied to ``--out``;
``input.csv`` and ``grid.csv`` are never written.

Usage::

    python -B regen_k_range_reference.py --rscript RSCRIPT --work DIR --out PATH
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd

from export_gam_references import KRANGE, run_r


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--rscript', required=True)
    ap.add_argument('--work', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    inp = pd.read_csv(KRANGE / 'input.csv', float_precision='round_trip')
    grid = pd.read_csv(KRANGE / 'grid.csv', float_precision='round_trip')
    cases = []
    for cid in inp['id'].unique():
        d, g = inp[inp['id'] == cid], grid[grid['id'] == cid]
        if d['k'].nunique() != 1 or g.empty:
            raise RuntimeError(f'{cid}: malformed k-range input')
        cases.append(dict(id=cid, k=int(d['k'].iloc[0]), x=d['x'].to_numpy(), y=d['y'].to_numpy(),
                          grid=g['x'].to_numpy(), epsilon=None, penalty=False))
    if list(grid['id'].unique()) != [c['id'] for c in cases]:
        raise RuntimeError('grid.csv case order differs from input.csv')
    _, _, versions = run_r(cases, a.work, a.rscript)
    shutil.copyfile(a.work / 'reference.csv', a.out)
    print(f'{len(cases)} cases written to {a.out}')
    print('\n'.join(versions))


if __name__ == '__main__':
    main()
