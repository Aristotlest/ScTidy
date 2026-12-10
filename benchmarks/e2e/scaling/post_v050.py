# SPDX-License-Identifier: GPL-3.0-or-later
"""Post-processing of the 0.5.0 Fig. 4 rerun (scTidy workflow 'seurat_default' vs the November R runs).

usage: python -I -B post_v050.py SCALING_DIR
SCALING_DIR holds runs/n<size>/{py,r,py_seed2,r_seed2}/ and receives results/.
1. evaluate.main(SCALING_DIR): scaling_table.csv, stage_seconds.csv, scaling_summary.json, seed_baseline_n10000.csv.
2. seed baselines at 100k and 200k (R1/R2 vs Py1/Py2), as seed_baseline_n200000.py did for the November runs.
3. leiden_sctidy.csv: the extra igraph Leiden clustering of the scTidy default workflow ('sctidy'), run on the
   same SNN graph after total_compute and timed separately. Per run: Leiden seconds, Leiden-vs-Louvain ARI
   (same run, same graph) and Leiden-vs-R-Louvain ARI (same seed) at each resolution, and cluster counts.
"""
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import adjusted_rand_score as ari

if sys.argv[1:2] in (['-h'], ['--help']) or len(sys.argv) - 1 != 1:  # usage guard (repository copy)
    print(__doc__)
    sys.exit(0 if sys.argv[1:2] in (['-h'], ['--help']) else 2)
S = Path(__file__).resolve().parent
B = Path(sys.argv[1])
sys.path.insert(0, str(S))
import evaluate  # noqa: E402

RES = evaluate.RES


def leiden_rows():
    rows = []
    for R in sorted((B / 'runs').glob('n*'), key=lambda p: int(p.name[1:])):
        n = int(R.name[1:])
        for py, r in (('py', 'r'), ('py_seed2', 'r_seed2')):
            if not (R / py / 'py_session.json').exists():
                continue
            ps = json.loads((R / py / 'py_session.json').read_text())
            pc = pd.read_csv(R / py / 'cells.csv', index_col='cell')
            rc = evaluate.load_side(R / r, 'R') if (R / r / 'cells.csv').exists() else None
            row = dict(cells_subset=n, run=py, seed=ps['seed'], cells_retained=ps['cells_retained'],
                       leiden_s=ps['seconds']['leiden_sctidy'], louvain_s=ps['seconds']['louvain'],
                       total_compute_s=ps['seconds']['total_compute'],
                       modules_unchanged=ps['sctidy_modules_unchanged_during_run'],
                       git_commit=ps['git']['commit'][:7], git_dirty=ps['git']['dirty_sctidy'])
            common = pc.index.intersection(rc.index) if rc is not None else None
            for res in RES:
                lei, lou = pc[f'leiden_res_{res}'].astype(str), pc[f'res_{res}'].astype(str)
                row[f'ari_leiden_louvain_res{res}'] = float(ari(lou, lei))
                row[f'n_leiden_res{res}'] = int(lei.nunique())
                row[f'n_louvain_res{res}'] = int(lou.nunique())
                if rc is not None:
                    row[f'ari_leiden_vs_R_res{res}'] = float(ari(rc.loc[common, f'res_{res}'].astype(str),
                                                                 lei.loc[common]))
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    evaluate.main(B)
    out = B / 'results'
    for n in (100000, 200000):
        sb, _ = evaluate.seed_baseline(B, n=n)
        if sb is None:
            print(f'seed baseline n={n}: runs missing')
            continue
        sb.to_csv(out / f'seed_baseline_n{n}.csv', index=False)
        print(sb.to_string(index=False))
    lt = leiden_rows()
    lt.to_csv(out / 'leiden_sctidy.csv', index=False)
    cols = ['cells_subset', 'run', 'leiden_s', 'louvain_s', 'total_compute_s', 'modules_unchanged', 'git_dirty']
    print(lt[cols].to_string(index=False))
    a = lt[[c for c in lt if c.startswith('ari_leiden_louvain')]]
    print('Leiden vs Louvain ARI: min %.3f median %.3f max %.3f' % (a.min().min(), a.stack().median(), a.max().max()))


if __name__ == '__main__':
    main()
