"""One ScTidy run_scdblfinder() run on a comparison scenario.

Args: scenario_dir mode(random|cluster) seed out_csv. Mirrors run_r.R: the
expected rate is the planted rate, everything else is the ScTidy default.
"""
import json
import sys
import time
import warnings
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import io

from sctidy.sc_doublets import run_scdblfinder


def main(scenario_dir, mode, seed, out):
    d = Path(scenario_dir)
    s = json.loads((d / 'scenario.json').read_text())
    cells = pd.read_csv(d / 'cells.csv', index_col='cell')
    x = io.mmread(d / 'counts.mtx').T.tocsr().astype(np.float64)
    genes = (d / 'genes.txt').read_text().split()
    obs = pd.DataFrame({'library': 'L1', 'cluster': cells['cluster'].astype(str)}, index=cells.index)
    a = ad.AnnData(x, obs=obs, var=pd.DataFrame(index=genes))
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        res = run_scdblfinder(a, source='X', library_column='library', expected_doublet_rate=float(s['rate']),
                              clusters_column='cluster' if mode == 'cluster' else None, random_seed=int(seed))
    elapsed = time.perf_counter() - start
    o = res.obs
    pd.DataFrame({'cell': o.index, 'score': o['scDblFinder_score'].map(lambda v: f'{v:.17g}'),
                  'class': o['scDblFinder_class'].astype(str)}).to_csv(out, index=False)
    record = res.uns['sctidy']['scdblfinder']
    lib = record['libraries']['0']
    meta = dict(algorithm_version=record['algorithm_version'], dependencies=record['dependencies'],
                seed=int(seed), mode=mode, dbr=float(s['rate']), elapsed_s=elapsed,
                threshold=lib['threshold'], reason=lib['reason'], library_seed=lib['seed'],
                training_mode=lib['audit']['training_mode'],
                warnings=sorted({str(w.message) for w in caught}),
                assessed=bool(o['scDblFinder_score'].notna().all()))
    Path(out).with_suffix('.json').write_text(json.dumps(meta, indent=1, default=str))


if __name__ == '__main__':
    main(*sys.argv[1:5])
