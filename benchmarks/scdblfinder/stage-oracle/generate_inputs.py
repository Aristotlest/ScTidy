#!/usr/bin/env python
# SPDX-License-Identifier: GPL-3.0-or-later
"""Generate fixed deterministic-stage oracle inputs for scDblFinder 1.28.0.

Writes, under the fixture dir:
  * cxds_counts.csv   -- dense genes x cells counts (R orientation), header = cell ids
  * cxds_meta.json    -- {nreal, ntop}
  * threshold_input.json -- fixed score vector, type, include, ths grid, cases

These exact inputs are what the matching Python test feeds _cxds / _threshold,
and what exporter.R feeds cxds2 / .optimThreshold, so differences are numeric.
Run from the repo root with the sctidy interpreter.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def main(outdir):
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)

    # --- cxds input: a small dense-ish counts matrix with pair structure. ---
    # cells x genes in Python; we save genes x cells for R. First `nreal`
    # columns are "real", the rest artificial doublets (sums of real pairs),
    # so the merged matrix is realistic for cxds marginal estimation.
    rng = np.random.default_rng(20261120)
    n_genes, nreal, n_art = 60, 40, 10
    ntop = 500  # larger than n_genes so no HVG trimming -> pure pair stats
    # dense-ish so pNonZero can exceed 0.5 on part of the runs; keep moderate.
    real = rng.poisson(0.6, size=(nreal, n_genes)).astype(float)
    # ensure some genes co-occur to give nontrivial pair statistics
    real[:, 1] = real[:, 0]
    real[:20, 5] = 2.0
    # artificial = sums of random real pairs
    ai = rng.integers(0, nreal, n_art)
    bi = rng.integers(0, nreal, n_art)
    art = real[ai] + real[bi]
    cells_x_genes = np.vstack([real, art])            # (nreal+n_art, n_genes)
    ncells = cells_x_genes.shape[0]
    cell_ids = [f'c{i}' for i in range(ncells)]
    gene_ids = [f'g{j}' for j in range(n_genes)]
    # R orientation: genes x cells
    df = pd.DataFrame(cells_x_genes.T, index=gene_ids, columns=cell_ids)
    df.to_csv(out / 'cxds_counts.csv')
    (out / 'cxds_meta.json').write_text(json.dumps({'nreal': nreal, 'ntop': ntop}))

    # --- threshold input: a fixed score vector with real/doublet labels. ---
    # Build scores that separate somewhat but overlap, so FNR/FPR are nonzero.
    t_nreal, t_nart = 30, 20
    s_real = np.clip(rng.beta(2, 6, t_nreal), 0, 1)        # mostly low
    s_art = np.clip(rng.beta(6, 2, t_nart), 0, 1)          # mostly high
    scores = np.r_[s_real, s_art]
    types = ['real'] * t_nreal + ['doublet'] * t_nart
    include = [True] * t_nreal + [False] * t_nart          # include real only, like training FPR set
    # a shared threshold grid: 0, all unique scores, and just above the max
    grid = np.unique(np.r_[0.0, np.round(scores, 10)]).tolist()
    # 1.28.0 default dbr.sd = 0.5*dbr + 0.025; dbr.importance scales the deviation term
    # (1, then halved each training iteration).
    cases = [
        {'name': 'dbr05_s05', 'dbr': 0.05, 'dbr_sd': 0.5 * 0.05 + 0.025, 'stringency': 0.5, 'importance': 1.0},
        {'name': 'dbr05_s07', 'dbr': 0.05, 'dbr_sd': 0.5 * 0.05 + 0.025, 'stringency': 0.7, 'importance': 1.0},
        {'name': 'dbr10_s05', 'dbr': 0.10, 'dbr_sd': 0.5 * 0.10 + 0.025, 'stringency': 0.5, 'importance': 1.0},
        {'name': 'dbr10_s07_i05', 'dbr': 0.10, 'dbr_sd': 0.5 * 0.10 + 0.025, 'stringency': 0.7, 'importance': 0.5},
        {'name': 'dbr30_s07_i025', 'dbr': 0.30, 'dbr_sd': 0.5 * 0.30 + 0.025, 'stringency': 0.7, 'importance': 0.25},
    ]
    (out / 'threshold_input.json').write_text(json.dumps({
        'score': [float(x) for x in scores],
        'type': types, 'include': include,
        'ths_grid': [float(x) for x in grid],
        'cases': cases,
    }))
    print('generated cxds + threshold inputs in', out)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else '.')
