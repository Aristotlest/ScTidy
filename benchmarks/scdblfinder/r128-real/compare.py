"""Compare scDblFinder 1.28.0 (R) and ScTidy on real benchmarks; criteria A1-A4 fixed before runs
(same as ../r128-comparison). Args: data_dir runs_dir out_json out_md."""
import itertools, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, cohen_kappa_score, roc_auc_score

SEEDS = range(1, 6)


def load(runs, side, ds, seed):
    stem = runs / f'{side}_{ds}_s{seed}'
    return pd.read_csv(stem.with_suffix('.csv'), index_col='cell'), json.loads(stem.with_suffix('.json').read_text())


def main(data, runs, out_json, out_md):
    data, runs = Path(data), Path(runs)
    rows, overall = [], True
    for ds in sorted(p.name for p in data.iterdir() if (p / 'labels.tsv').exists()):
        lab = pd.read_csv(data / ds / 'labels.tsv', sep='\t', index_col='cell_id', keep_default_na=False)
        side = {k: [load(runs, k, ds, s) for s in SEEDS] for k in ('r', 'py')}
        for k in side:
            for t, _ in side[k]:
                assert t.index.astype(str).equals(lab.index.astype(str)), (ds, k)
        known = lab['truth'].isin(['singlet', 'doublet']).to_numpy(); truth = lab['truth'].eq('doublet').to_numpy()[known]
        sc = {k: [t['score'].to_numpy(float) for t, _ in v] for k, v in side.items()}
        cl = {k: [t['class'].eq('doublet').to_numpy() for t, _ in v] for k, v in side.items()}
        rr = list(itertools.combinations(range(len(SEEDS)), 2)); pr = list(itertools.product(range(len(SEEDS)), repeat=2))
        rho_rr = [spearmanr(sc['r'][i], sc['r'][j])[0] for i, j in rr]
        rho_pr = [spearmanr(sc['py'][i], sc['r'][j])[0] for i, j in pr]
        kap_rr = [cohen_kappa_score(cl['r'][i], cl['r'][j]) for i, j in rr]
        kap_pr = [cohen_kappa_score(cl['py'][i], cl['r'][j]) for i, j in pr]
        auc = {k: [roc_auc_score(truth, v[known]) for v in sc[k]] for k in sc}
        ap = {k: [average_precision_score(truth, v[known]) for v in sc[k]] for k in sc}
        ncall = {k: [int(v.sum()) for v in cl[k]] for k in cl}
        fallback = [m['training_fallback'] for _, m in side['r']]
        assessed = [m['assessed'] and m['reason'] == 'assessed' for _, m in side['py']]
        crit = dict(A1=bool(np.median(rho_pr) >= min(rho_rr) - .05), A2=bool(np.median(kap_pr) >= min(kap_rr) - .10),
                    A3=bool(np.mean(auc['py']) >= np.mean(auc['r']) - .02), A4=bool(not any(fallback) and all(assessed)))
        overall &= all(crit.values())
        rows.append(dict(dataset=ds, cells=int(len(lab)), labelled=int(known.sum()), doublets=int(truth.sum()),
                         spearman_rr_min=min(rho_rr), spearman_rr_median=float(np.median(rho_rr)),
                         spearman_pr_median=float(np.median(rho_pr)), kappa_rr_min=min(kap_rr),
                         kappa_rr_median=float(np.median(kap_rr)), kappa_pr_median=float(np.median(kap_pr)),
                         auroc_r=float(np.mean(auc['r'])), auroc_py=float(np.mean(auc['py'])),
                         ap_r=float(np.mean(ap['r'])), ap_py=float(np.mean(ap['py'])),
                         called_r=float(np.mean(ncall['r'])), called_py=float(np.mean(ncall['py'])),
                         r_fallback_runs=int(sum(fallback)), elapsed_r_s=float(np.mean([m['elapsed_s'] for _, m in side['r']])),
                         elapsed_py_s=float(np.mean([m['elapsed_s'] for _, m in side['py']])), **crit))
    meta = dict(r=side['r'][0][1], py={k: side['py'][0][1][k] for k in ('algorithm_version', 'dependencies')})
    Path(out_json).write_text(json.dumps(dict(overall_pass=overall, rows=rows, versions=meta), indent=1, default=str))
    f = lambda v: f'{v:.3f}'
    lines = ['| dataset | cells (labelled) / doublets | Spearman R-R min / Py-R median | kappa R-R min / Py-R median | AUROC R / Py | AP R / Py | called R / Py | A1 A2 A3 A4 |',
             '|---|---|---|---|---|---|---|---|']
    for r in rows:
        lines.append(f"| {r['dataset']} | {r['cells']} ({r['labelled']}) / {r['doublets']} | {f(r['spearman_rr_min'])} / {f(r['spearman_pr_median'])} | "
                     f"{f(r['kappa_rr_min'])} / {f(r['kappa_pr_median'])} | {r['auroc_r']:.4f} / {r['auroc_py']:.4f} | {f(r['ap_r'])} / {f(r['ap_py'])} | "
                     f"{r['called_r']:.0f} / {r['called_py']:.0f} | {' '.join('pass' if r[c] else 'FAIL' for c in ('A1','A2','A3','A4'))} |")
    lines.append(f"\nOverall: {'PASS' if overall else 'FAIL'} ({sum(all(r[c] for c in ('A1','A2','A3','A4')) for r in rows)}/{len(rows)} datasets)")
    Path(out_md).write_text('\n'.join(lines) + '\n'); print('\n'.join(lines))


if __name__ == '__main__':
    main(*sys.argv[1:5])
