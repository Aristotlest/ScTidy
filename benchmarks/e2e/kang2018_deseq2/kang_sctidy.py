# SPDX-License-Identifier: GPL-3.0-or-later
"""Batch 19 (adapted from batch 18): scTidy route with the native DESeq2 1.54.0 port on Kang 2018.

Same call as paper/kang2018_repro/scripts/04_sctidy.py route S_stim (design_mode='independent',
biological_unit='sample_id', method='pydeseq2' (now the native port), min_count=1, min_samples=1, alpha=0.1).
The PyDESeq2 DeseqStats spy of batch 18 is replaced by a spy on sctidy._vendor.deseq2.deseq2_wald that keeps
per cell type diagnostics: trend type/coefficients, prior, L-BFGS-B (fitNbinomGLMsOptim) rows, Cook refit
genes, size factors, gene-wise / fitted / final dispersions, and the HBA1/HBA2 rows.
Inputs are read-only from the paper directory; outputs go to <out_dir>.
Usage: python -I -B kang_sctidy.py <data_dir> <out_dir>
"""
import json
import resource
import sys
import time
import warnings
from pathlib import Path

if sys.argv[1:2] in (['-h'], ['--help']) or len(sys.argv) - 1 != 2:  # usage guard (repository copy)
    print(__doc__)
    sys.exit(0 if sys.argv[1:2] in (['-h'], ['--help']) else 2)
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repository checkout; -I drops PYTHONPATH

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from unittest.mock import patch

import sctidy._vendor.deseq2 as deseq2_pkg
from sctidy._vendor.deseq2 import _core
from sctidy.stats.differential_expression import run_pseudobulk_de

HB = {'ENSG00000206172': 'HBA1', 'ENSG00000188536': 'HBA2'}
dd, od = sys.argv[1], sys.argv[2]
t0 = time.time()
cnt = pd.read_csv(f'{dd}/pseudobulk_counts.tsv.gz', sep='\t', index_col=0)
smp = pd.read_csv(f'{dd}/pseudobulk_samples.tsv', sep='\t', dtype=str)
assert list(cnt.columns) == smp['column'].tolist()
obs = smp.rename(columns={'cell_type': 'group'}).set_index('column', drop=False)
obs.index.name = None
pb = ad.AnnData(X=sparse.csr_matrix(cnt.to_numpy(dtype=np.int64).T), obs=obs[['group', 'sample_id', 'ind', 'stim']].copy(),
                var=pd.DataFrame(index=cnt.index.astype(str).rename(None)))

seen = []


def spy(*args, **kwargs):
    o = _core.deseq2_wald(*args, **kwargs)
    seen.append(o)
    return o


out, info, disp, hb = [], [], [], []
with patch.object(deseq2_pkg, 'deseq2_wald', spy):
    for ct in pb.obs['group'].unique():
        seen.clear()
        t1 = time.time()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            r = run_pseudobulk_de(pb, source='X', group=ct, condition='stim', biological_unit='sample_id',
                                  reference='ctrl', contrast='stim', design_mode='independent',
                                  sample_column='sample_id', groupby='group', method='pydeseq2',
                                  min_count=1, min_samples=1, alpha=0.1)
        assert len(seen) == 1
        o = seen[0]
        G = o['genes']
        ids = r.feature_id[r.passed_filter].to_numpy()
        optim = {k: [str(ids[i]) for i in v] for k, v in o['optim'].items()}
        info.append({'cell_type': ct, 'n_genes': int(len(ids)), 'seconds': round(time.time() - t1, 2),
                     'backend': r.attrs['backend'], 'cooks_two_group_heuristic': r.attrs['cooks_two_group_heuristic'],
                     'dispersion_trend': r.attrs['dispersion_trend'], 'dispersion_prior': r.attrs['dispersion_prior'],
                     'size_factors': o['size_factors'].tolist(),
                     'optim_rows': {k: len(v) for k, v in optim.items()}, 'optim_genes': optim,
                     'n_replaced_genes': int(np.sum(G['replace'])), 'n_refit': len(o['refit_genes']),
                     'n_cooks_outlier': int(np.sum(G['cooks_outlier'])),
                     'filter': {k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else None) for k, v in o['filter'].items()},
                     'warnings': sorted({str(w.message)[:160] for w in caught})})
        disp.append(pd.DataFrame({'cell_type': ct, 'ensembl': ids, 'baseMean': o['results']['baseMean'],
                                  'dispGeneEst': G['disp_gene_est'], 'dispFit': G['disp_fit'],
                                  'dispersion': G['dispersion'], 'betaIter': G['beta_iter']}))
        r = r.rename(columns={'feature_id': 'ensembl'})
        r['cell_type'] = ct
        out.append(r)
        for g, name in HB.items():
            row = r.loc[r.ensembl == g]
            if len(row):
                hb.append({'cell_type': ct, 'ensembl': g, 'symbol': name,
                           **{k: float(row.iloc[0][k]) for k in ('baseMean', 'log2FoldChange', 'lfcSE', 'pvalue', 'padj')},
                           'optim': [k for k, v in optim.items() if g in v]})
        print(ct, 'genes', len(ids), 'optim', info[-1]['optim_rows'], 'refit', info[-1]['n_refit'],
              'trend', info[-1]['dispersion_trend']['type'], 'sec', info[-1]['seconds'], flush=True)
res = pd.concat(out, ignore_index=True)
res.to_csv(f'{od}/sctidy/S_stim.tsv.gz', sep='\t', index=False, compression={'method': 'gzip', 'mtime': 0})
pd.concat(disp, ignore_index=True).to_csv(f'{od}/py_disp_stim.tsv.gz', sep='\t', index=False,
                                           compression={'method': 'gzip', 'mtime': 0})
pd.DataFrame(hb).to_csv(f'{od}/hba_rows.tsv', sep='\t', index=False)
with open(f'{od}/py_info_stim.json', 'w') as fh:
    json.dump(info, fh, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
print('S_stim rows', len(res), 'passed', int(res.passed_filter.sum()))
print('LBFGSB_ROWS_TOTAL', {k: sum(i['optim_rows'][k] for i in info) for k in info[0]['optim_rows']})
print('PEAK_RSS_MB', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
print('WALL_S', round(time.time() - t0, 1))
