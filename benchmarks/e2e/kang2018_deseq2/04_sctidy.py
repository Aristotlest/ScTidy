# SPDX-License-Identifier: GPL-3.0-or-later
"""Step 3: scTidy route on the shared pseudobulk table.

run_pseudobulk_de(method='pydeseq2', min_count=1, min_samples=1, alpha=0.1) and method='edger_qlf'
(min_count=1), for design_mode 'independent' (~stim; biological_unit = pseudobulk sample id, i.e. the
published-style unpaired model) and 'subject_fixed_effect' (~ind + stim).
Usage: python -I -B 04_sctidy.py <data_dir> <out_dir>
"""
import resource
import sys
import time
from pathlib import Path

if sys.argv[1:2] in (['-h'], ['--help']) or len(sys.argv) - 1 != 2:  # usage guard (repository copy)
    print(__doc__)
    sys.exit(0 if sys.argv[1:2] in (['-h'], ['--help']) else 2)
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

import sctidy
from sctidy.stats.differential_expression import run_pseudobulk_de

dd, od = sys.argv[1], sys.argv[2]
t0 = time.time()
cnt = pd.read_csv(f'{dd}/pseudobulk_counts.tsv.gz', sep='\t', index_col=0)
smp = pd.read_csv(f'{dd}/pseudobulk_samples.tsv', sep='\t', dtype=str)
assert list(cnt.columns) == smp['column'].tolist()
obs = smp.rename(columns={'cell_type': 'group'}).set_index('column', drop=False)
obs.index.name = None
pb = ad.AnnData(X=sparse.csr_matrix(cnt.to_numpy(dtype=np.int64).T), obs=obs[['group', 'sample_id', 'ind', 'stim']].copy(),
                var=pd.DataFrame(index=cnt.index.astype(str).rename(None)))

routes = {
    'S_stim': dict(design_mode='independent', biological_unit='sample_id', method='pydeseq2'),
    'S_indstim': dict(design_mode='subject_fixed_effect', biological_unit='ind', method='pydeseq2'),
    'SE_stim': dict(design_mode='independent', biological_unit='sample_id', method='edger_qlf'),
    'SE_indstim': dict(design_mode='subject_fixed_effect', biological_unit='ind', method='edger_qlf'),
}
for name, kw in routes.items():
    tr = time.time()
    out = []
    for ct in pb.obs['group'].unique():
        extra = dict(min_count=1, min_samples=1, alpha=0.1) if kw['method'] == 'pydeseq2' else dict(min_count=1)
        r = run_pseudobulk_de(pb, source='X', group=ct, condition='stim', biological_unit=kw['biological_unit'],
                              reference='ctrl', contrast='stim', design_mode=kw['design_mode'],
                              sample_column='sample_id', groupby='group', method=kw['method'], **extra)
        r = r.rename(columns={'feature_id': 'ensembl'})
        r['cell_type'] = ct
        out.append(r)
    res = pd.concat(out, ignore_index=True)
    res.to_csv(f'{od}/{name}.tsv.gz', sep='\t', index=False, compression={'method': 'gzip', 'mtime': 0})
    print(name, 'rows', len(res), 'passed', int(res.passed_filter.sum()), 'secs', round(time.time() - tr, 1), flush=True)
print('sctidy', getattr(sctidy, '__version__', 'unknown'))
print('PEAK_RSS_MB', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
print('WALL_S', round(time.time() - t0, 1))
