# SPDX-License-Identifier: GPL-3.0-or-later
"""Doublet ground-truth evaluation vs demuxlet (Kang batch2; demuxlet sees inter-donor doublets only, so recall is
bounded for both tools). usage: python -I -B dbl_truth_eval.py TRUTH_DIR
Truth: demuxlet 'doublet' = 1, 'singlet' = 0, 'ambs' excluded from accuracy metrics (kept as input cells).
Pre-specified equivalence criterion (fixed 2026-11-28 before results were inspected): per library, the median
AUROC and median AUPRC of the scTidy port over seeds 1-5 each lie within 0.01 of R scDblFinder's medians.
Writes TRUTH_DIR/evaluation.json."""
import sys, json, itertools
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, precision_score, recall_score, f1_score, cohen_kappa_score
if sys.argv[1:2] in (['-h'], ['--help']) or len(sys.argv) - 1 != 1:  # usage guard (repository copy)
    print(__doc__)
    sys.exit(0 if sys.argv[1:2] in (['-h'], ['--help']) else 2)
T = Path(sys.argv[1]); S = range(1, 6); TOL = 0.01
summ = lambda v: dict(median=float(np.median(v)), min=float(min(v)), max=float(max(v)), values=[float(x) for x in v])
out = dict(criterion=f'|median(Py) - median(R)| <= {TOL} for AUROC and AUPRC, per library', libraries={})
for lib in ('ctrl', 'stim'):
    r = pd.read_csv(T / f'r_{lib}.csv', index_col=0, float_precision='round_trip')
    p = pd.read_csv(T / f'py_{lib}.csv', index_col=0, float_precision='round_trip')
    assert (r.index == p.index).all() and (r['demuxlet'] == p['demuxlet']).all()
    ev = r['demuxlet'] != 'ambs'; y = (r.loc[ev, 'demuxlet'] == 'doublet').astype(int).to_numpy()
    res = dict(n_cells=len(r), n_evaluated=int(ev.sum()), n_demuxlet_doublet=int(y.sum()), n_ambs=int((~ev).sum()))
    for tag, df in (('R', r), ('Py', p)):
        m = {k: [] for k in ('auroc', 'auprc', 'precision', 'recall', 'f1', 'n_called')}
        for s in S:
            sc = df.loc[ev, f'score_s{s}'].to_numpy(); cl = (df.loc[ev, f'class_s{s}'] == 'doublet').astype(int).to_numpy()
            m['auroc'].append(roc_auc_score(y, sc)); m['auprc'].append(average_precision_score(y, sc))
            m['precision'].append(precision_score(y, cl)); m['recall'].append(recall_score(y, cl)); m['f1'].append(f1_score(y, cl))
            m['n_called'].append(int((df[f'class_s{s}'] == 'doublet').sum()))
        res[tag] = {k: summ(v) for k, v in m.items()}
    kap = lambda A, B, pairs: summ([cohen_kappa_score(A[f'class_s{i}'], B[f'class_s{j}']) for i, j in pairs])
    res['kappa'] = dict(R_within=kap(r, r, itertools.combinations(S, 2)), Py_within=kap(p, p, itertools.combinations(S, 2)),
                        Py_vs_R=kap(p, r, itertools.product(S, S)))
    res['equivalent'] = {k: abs(res['Py'][k]['median'] - res['R'][k]['median']) <= TOL for k in ('auroc', 'auprc')}
    out['libraries'][lib] = res
out['passed'] = all(all(v['equivalent'].values()) for v in out['libraries'].values())
json.dump(out, open(T / 'evaluation.json', 'w'), indent=1)
for lib, v in out['libraries'].items():
    print(lib, {t: {k: round(v[t][k]['median'], 4) for k in ('auroc', 'auprc', 'precision', 'recall', 'f1')} for t in ('R', 'Py')},
          {k: round(x['median'], 4) for k, x in v['kappa'].items()}, v['equivalent'])
print('passed', out['passed'])
