"""Compare scDblFinder 1.28.0 (R) and ScTidy runs; criteria fixed before any run.

Args: data_dir runs_dir out_json out_md. For each scenario x mode with seeds
1..5 on both sides (all on real cells; truth is used only for AUROC/AP):

  A1  median Spearman(Py_i, R_j)      >= min Spearman(R_j, R_k) - 0.05
  A2  median Cohen kappa(Py_i, R_j)   >= min kappa(R_j, R_k)    - 0.10
  A3  mean AUROC(Py)                  >= mean AUROC(R)           - 0.02
  A4  no R run raised "A training iteration failed"; every Python run assessed

Seed-to-seed R variation is the reference: the port is not expected to be
bitwise (different RNG streams, irlba vs ARPACK, xgboost builds), only to sit
inside R's own run-to-run spread.
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, cohen_kappa_score, roc_auc_score

SEEDS = range(1, 6)
MODES = ('random', 'cluster')


def load(runs, side, scen, mode, seed):
    stem = runs / f'{side}_{scen}_{mode}_s{seed}'
    t = pd.read_csv(stem.with_suffix('.csv'), index_col='cell')
    return t, json.loads(stem.with_suffix('.json').read_text())


def main(data, runs, out_json, out_md):
    data, runs = Path(data), Path(runs)
    rows, overall = [], True
    for scen in sorted(p.name for p in data.iterdir() if (p / 'scenario.json').exists()):
        truth = pd.read_csv(data / scen / 'cells.csv', index_col='cell')['truth'].eq('doublet')
        for mode in MODES:
            side = {k: [load(runs, k, scen, mode, s) for s in SEEDS] for k in ('r', 'py')}
            for k in side:
                for t, _ in side[k]:
                    assert t.index.equals(truth.index)
            sc = {k: [t['score'].to_numpy(float) for t, _ in v] for k, v in side.items()}
            cl = {k: [t['class'].eq('doublet').to_numpy() for t, _ in v] for k, v in side.items()}
            rr = list(itertools.combinations(range(len(SEEDS)), 2))
            pr = list(itertools.product(range(len(SEEDS)), repeat=2))
            rho_rr = [spearmanr(sc['r'][i], sc['r'][j])[0] for i, j in rr]
            rho_pr = [spearmanr(sc['py'][i], sc['r'][j])[0] for i, j in pr]
            kap_rr = [cohen_kappa_score(cl['r'][i], cl['r'][j]) for i, j in rr]
            kap_pr = [cohen_kappa_score(cl['py'][i], cl['r'][j]) for i, j in pr]
            auc = {k: [roc_auc_score(truth, v) for v in sc[k]] for k in sc}
            ap = {k: [average_precision_score(truth, v) for v in sc[k]] for k in sc}
            ncall = {k: [int(v.sum()) for v in cl[k]] for k in cl}
            fallback = [m['training_fallback'] for _, m in side['r']]
            assessed = [m['assessed'] and m['reason'] == 'assessed' for _, m in side['py']]
            crit = dict(
                A1=bool(np.median(rho_pr) >= min(rho_rr) - .05),
                A2=bool(np.median(kap_pr) >= min(kap_rr) - .10),
                A3=bool(np.mean(auc['py']) >= np.mean(auc['r']) - .02),
                A4=bool(not any(fallback) and all(assessed)))
            overall &= all(crit.values())
            rows.append(dict(
                scenario=scen, mode=mode, n=int(len(truth)), doublets=int(truth.sum()),
                rho_RR_min=min(rho_rr), rho_RR_median=float(np.median(rho_rr)), rho_PyR_median=float(np.median(rho_pr)),
                kappa_RR_min=min(kap_rr), kappa_RR_median=float(np.median(kap_rr)), kappa_PyR_median=float(np.median(kap_pr)),
                auroc_R=float(np.mean(auc['r'])), auroc_Py=float(np.mean(auc['py'])),
                ap_R=float(np.mean(ap['r'])), ap_Py=float(np.mean(ap['py'])),
                called_R=ncall['r'], called_Py=ncall['py'],
                r_fallback=fallback, py_assessed=assessed,
                r_warnings=sorted({w for _, m in side['r'] for w in m['warnings']}),
                sec_R=float(np.mean([m['elapsed_s'] for _, m in side['r']])),
                sec_Py=float(np.mean([m['elapsed_s'] for _, m in side['py']])),
                criteria=crit))
    _, r0 = side['r'][0]
    _, p0 = side['py'][0]
    result = dict(R=dict(scDblFinder=r0['scDblFinder_version'], xgboost=r0['xgboost_version'], R=r0['R_version']),
                  Python=dict(algorithm_version=p0['algorithm_version'], **p0['dependencies']),
                  seeds=list(SEEDS), criteria_pass=bool(overall), rows=rows)
    Path(out_json).write_text(json.dumps(result, indent=1))
    head = ('| scenario | mode | cells / doublets | Spearman R-R min / Py-R median | kappa R-R min / Py-R median '
            '| AUROC R / Py | AP R / Py | called R / Py (mean) | A1 A2 A3 A4 |')
    lines = [head, '|' + '---|' * 9]
    for r in rows:
        c = ' '.join('pass' if r['criteria'][k] else 'FAIL' for k in ('A1', 'A2', 'A3', 'A4'))
        lines.append(f"| {r['scenario']} | {r['mode']} | {r['n']} / {r['doublets']} | "
                     f"{r['rho_RR_min']:.3f} / {r['rho_PyR_median']:.3f} | {r['kappa_RR_min']:.3f} / {r['kappa_PyR_median']:.3f} | "
                     f"{r['auroc_R']:.4f} / {r['auroc_Py']:.4f} | {r['ap_R']:.3f} / {r['ap_Py']:.3f} | "
                     f"{np.mean(r['called_R']):.0f} / {np.mean(r['called_Py']):.0f} | {c} |")
    Path(out_md).write_text('\n'.join(lines) + f"\n\nAll criteria pass: {overall}\n")
    print('\n'.join(lines)); print('criteria_pass', overall)


if __name__ == '__main__':
    main(*sys.argv[1:5])
