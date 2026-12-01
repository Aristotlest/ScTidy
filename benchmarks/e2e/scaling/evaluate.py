# SPDX-License-Identifier: GPL-3.0-or-later
"""Growth item 3b evaluation: per-size resources and R-vs-ScTidy agreement, log-log slopes, table and figure.

usage: python -I -B evaluate.py SCALING_DIR
Reads runs/n<size>/{r,py,ext_r.json,ext_py.json}; writes results/scaling_summary.json, results/scaling_table.csv,
results/stage_seconds.csv and figures/scaling_time_memory.{png,pdf}. No pass/fail thresholds.
Agreement (each on the runs' own outputs): input cell/feature sets and mito gene lists equal; Jaccard of cell sets
after doublet removal; HVG overlap; ARI per resolution on common cells; marker top-50 Jaccard at res 0.5 after
Hungarian matching of each side's own res-0.5 clusters on common cells (d1_evaluate.marker_overlap method).
Amendment 2026-11-29: the explicit doublet rate (dbr) of each run is reported; failed runs are recorded with exit
code, external max RSS and the log tail; 10k seed baseline (runs/n10000/{r,py}_seed2): ARI per resolution for
R1-vs-R2, Py1-vs-Py2, R1-vs-Py1 and R2-vs-Py2 on common cells -> results/seed_baseline_n10000.csv.
"""
import sys
import json, re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score as ari

RES = [round(0.1 * i, 1) for i in range(1, 10)]
STAGES = ['read', 'doublets_pctmt', 'normalize', 'hvg', 'scale', 'pca', 'snn', 'louvain', 'umap', 'markers']


def top_markers(m, n=50):
    m = m[m['p_val_adj'] < 0.05].sort_values(['cluster', 'p_val', 'avg_log2FC'], ascending=[True, True, False])
    return {str(c): g.head(n) for c, g in m.groupby('cluster', sort=False)}


def marker_overlap(lr, lp, mr, mp):
    common = lr.index.intersection(lp.index)
    ct = pd.crosstab(lr.loc[common], lp.loc[common])
    r_, c_ = linear_sum_assignment(-ct.to_numpy())
    tr, tp = top_markers(mr), top_markers(mp)
    jac = []
    for i, j in zip(r_, c_):
        a, b = str(ct.index[i]), str(ct.columns[j])
        if a in tr and b in tp:
            sa, sb = set(tr[a]['g']), set(tp[b]['g'])
            jac.append(len(sa & sb) / len(sa | sb))
    return dict(median=float(np.median(jac)) if jac else float('nan'), min=float(np.min(jac)) if jac else float('nan'),
                n_matched_pairs=len(jac), n_clusters_R=int(lr.nunique()), n_clusters_Py=int(lp.nunique()))


def r_session(p):
    d, tm = {}, {}
    for l in p.read_text().splitlines():
        if l.startswith('time '):
            _, k, v = l.split(' '); tm[k] = float(v)
        elif l.startswith('VmHWM'):
            d['vmhwm_gib'] = int(re.findall(r'\d+', l)[0]) / 1024 ** 2
        else:
            k, _, v = l.partition(' '); d[k] = v
    d['seconds'] = tm
    return d


def load_side(d, route):
    """cells.csv of one run with cluster columns renamed to res_<r> on both routes."""
    c = pd.read_csv(d / 'cells.csv', index_col='cell')
    if route == 'R':
        c = c.rename(columns={f'RNA_snn_res.{r}': f'res_{r}' for r in RES})
    return c


def pair_metrics(a, b):
    ca, cb = set(a.index), set(b.index)
    common = a.index.intersection(b.index)
    out = dict(n_a=len(ca), n_b=len(cb), common=len(common), cell_set_jaccard=len(ca & cb) / len(ca | cb))
    for r in RES:
        out[f'ari_res{r}'] = float(ari(a.loc[common, f'res_{r}'].astype(str), b.loc[common, f'res_{r}'].astype(str)))
    return out


def seed_baseline(B, n=10000):
    R = B / 'runs' / f'n{n}'
    paths = {'R1': (R / 'r', 'R', 'r_session.txt'), 'R2': (R / 'r_seed2', 'R', 'r_session.txt'),
             'Py1': (R / 'py', 'Py', 'py_session.json'), 'Py2': (R / 'py_seed2', 'Py', 'py_session.json')}
    if not all((d / f).exists() for d, _, f in paths.values()):
        return None, None
    c = {k: load_side(d, rt) for k, (d, rt, _) in paths.items()}
    hv = {k: (d / 'hvg.txt').read_text().split() for k, (d, _, _) in paths.items()}
    rows = []
    for a, b in (('R1', 'R2'), ('Py1', 'Py2'), ('R1', 'Py1'), ('R2', 'Py2')):
        m = pair_metrics(c[a], c[b])
        m['hvg_overlap'] = len(set(hv[a]) & set(hv[b]))
        rows.append(dict(cells_subset=n, comparison=f'{a}_vs_{b}', **m))
    res = dict(rows=rows, n_clusters={k: {str(r): int(v[f'res_{r}'].nunique()) for r in RES} for k, v in c.items()})
    s2 = {}
    rs = r_session(R / 'r_seed2' / 'r_session.txt')
    s2['R2'] = dict(cells_retained=int(rs['cells_retained']), total_compute_s=rs['seconds']['total_compute'],
                    vmhwm_gib=round(rs['vmhwm_gib'], 3), dbr=float(rs['dbr']), seed=int(rs['seed']))
    ps = json.loads((R / 'py_seed2' / 'py_session.json').read_text())
    s2['Py2'] = dict(cells_retained=ps['cells_retained'], total_compute_s=ps['seconds']['total_compute'],
                     peak_rss_gib=ps['peak_rss_gib'], dbr=ps['dbr'], seed=ps['seed'],
                     sctidy_modules_unchanged_during_run=ps['sctidy_modules_unchanged_during_run'],
                     sctidy_module_sha256_16=ps['sctidy_module_sha256_16'])
    res['seed2_runs'] = s2
    return pd.DataFrame(rows), res


def failure(R, k, log):
    e = json.loads((R / f'ext_{k}.json').read_text()) if (R / f'ext_{k}.json').exists() else None
    tail = log.read_text().splitlines()[-15:] if log.exists() else []
    return dict(ext=e, log=str(log), log_tail=tail)


def slope(x, y):
    x, y = np.log10(np.asarray(x, float)), np.log10(np.asarray(y, float))
    b, a = np.polyfit(x, y, 1)
    return float(b)


def main(B):
    sizes = sorted(int(p.name[1:]) for p in (B / 'runs').glob('n*') if p.is_dir() and re.fullmatch(r'n\d+', p.name))
    rows, stage_rows, summary = [], [], dict(sizes=sizes, per_size={})
    for n in sizes:
        R = B / 'runs' / f'n{n}'
        s = dict()
        ext = {k: json.loads((R / f'ext_{k}.json').read_text()) if (R / f'ext_{k}.json').exists() else None
               for k in ('r', 'py')}
        ok_r = (R / 'r' / 'r_session.txt').exists(); ok_p = (R / 'py' / 'py_session.json').exists()
        s['ext'] = ext; s['completed'] = dict(R=ok_r, Py=ok_p)
        if ok_r:
            rs = r_session(R / 'r' / 'r_session.txt')
            s['R'] = dict(input_cells=int(rs['input_cells']), cells_retained=int(rs['cells_retained']),
                          startup_s=float(rs['startup_s']), seconds=rs['seconds'],
                          vmhwm_gib=round(rs['vmhwm_gib'], 3), ext_maxrss_gib=ext['r']['child_maxrss_gib'],
                          ext_wall_s=ext['r']['wall_s'], dbr=float(rs['dbr']),
                          dbr_seen_at_scDblFinder_entry=rs['dbr_seen_at_scDblFinder_entry'])
            rows.append(dict(cells_subset=n, route='R', dbr=s['R']['dbr'], input_cells=s['R']['input_cells'],
                             cells_after_doublets=s['R']['cells_retained'],
                             total_compute_s=rs['seconds']['total_compute'], startup_s=s['R']['startup_s'],
                             peak_rss_gib_internal=s['R']['vmhwm_gib'], peak_rss_gib_external=ext['r']['child_maxrss_gib'],
                             external_wall_s=ext['r']['wall_s']))
            for k in STAGES:
                stage_rows.append(dict(cells_subset=n, route='R', stage=k, seconds=rs['seconds'].get(k)))
        if ok_p:
            ps = json.loads((R / 'py' / 'py_session.json').read_text())
            s['Py'] = dict(input_cells=ps['input_cells'], cells_retained=ps['cells_retained'], startup_s=ps['startup_s'],
                           seconds=ps['seconds'], peak_rss_gib=ps['peak_rss_gib'],
                           peak_rss_gib_after_stage=ps['peak_rss_gib_after_stage'],
                           ext_maxrss_gib=ext['py']['child_maxrss_gib'], ext_wall_s=ext['py']['wall_s'],
                           sctidy_modules_unchanged_during_run=ps['sctidy_modules_unchanged_during_run'],
                           sctidy_module_sha256_16=ps['sctidy_module_sha256_16'], dbr=ps['dbr'],
                           scdblfinder_rate=ps['scdblfinder_rate'])
            rows.append(dict(cells_subset=n, route='ScTidy', dbr=ps['dbr'], input_cells=ps['input_cells'],
                             cells_after_doublets=ps['cells_retained'], total_compute_s=ps['seconds']['total_compute'],
                             startup_s=ps['startup_s'], peak_rss_gib_internal=ps['peak_rss_gib'],
                             peak_rss_gib_external=ext['py']['child_maxrss_gib'], external_wall_s=ext['py']['wall_s']))
            for k in STAGES:
                stage_rows.append(dict(cells_subset=n, route='ScTidy', stage=k, seconds=ps['seconds'].get(k)))
        if not ok_r:
            s['R_failure'] = failure(R, 'r', B / 'logs' / f'n{n}_r.log')
        if not ok_p:
            s['Py_failure'] = failure(R, 'py', B / 'logs' / f'n{n}_py.log')
        if ok_r and ok_p:
            rd, pd_ = R / 'r', R / 'py'
            ag = {}
            rd_lines = lambda p: p.read_text().split()
            ag['input_cells_equal'] = rd_lines(rd / 'input_cells.txt') == rd_lines(pd_ / 'input_cells.txt')
            ag['input_features_equal'] = rd_lines(rd / 'input_features.txt') == rd_lines(pd_ / 'input_features.txt')
            ag['mito_genes_equal'] = rd_lines(rd / 'mito_genes.txt') == rd_lines(pd_ / 'mito_genes.txt')
            ag['n_mito_genes'] = len(rd_lines(rd / 'mito_genes.txt'))
            rc = pd.read_csv(rd / 'cells.csv', index_col='cell'); pc = pd.read_csv(pd_ / 'cells.csv', index_col='cell')
            cr, cp = set(rc.index), set(pc.index)
            ag['cells_after_doublets'] = dict(R=len(cr), Py=len(cp), common=len(cr & cp),
                                              jaccard=len(cr & cp) / len(cr | cp))
            hr, hp = rd_lines(rd / 'hvg.txt'), rd_lines(pd_ / 'hvg.txt')
            ag['hvg'] = dict(n_R=len(hr), n_Py=len(hp), overlap=len(set(hr) & set(hp)),
                             jaccard=len(set(hr) & set(hp)) / len(set(hr) | set(hp)))
            common = rc.index.intersection(pc.index)
            ag['ari'] = {str(r): float(ari(rc.loc[common, f'RNA_snn_res.{r}'].astype(str),
                                           pc.loc[common, f'res_{r}'].astype(str))) for r in RES}
            ag['n_clusters'] = {str(r): dict(R=int(rc[f'RNA_snn_res.{r}'].nunique()), Py=int(pc[f'res_{r}'].nunique()))
                                for r in RES}
            mr = pd.read_csv(rd / 'markers_res0.5.csv').rename(columns={'gene': 'g'})
            mp = pd.read_csv(pd_ / 'markers_res0.5.csv').rename(columns={'gene_id': 'g'})
            ag['markers_res0.5_top50_jaccard'] = marker_overlap(rc['RNA_snn_res.0.5'].astype(str),
                                                                pc['res_0.5'].astype(str), mr, mp)
            s['agreement'] = ag
            for row in rows[-2:]:
                row['ari_res0.5'] = ag['ari']['0.5']
                row['cell_set_jaccard'] = ag['cells_after_doublets']['jaccard']
                row['hvg_overlap'] = ag['hvg']['overlap']
                row['marker_top50_jaccard_median'] = ag['markers_res0.5_top50_jaccard']['median']
        summary['per_size'][f'n{n}'] = s
    tab = pd.DataFrame(rows)
    out = B / 'results'; out.mkdir(exist_ok=True); (B / 'figures').mkdir(exist_ok=True)
    tab.to_csv(out / 'scaling_table.csv', index=False)
    pd.DataFrame(stage_rows).to_csv(out / 'stage_seconds.csv', index=False)
    slopes = {}
    for route in ('R', 'ScTidy'):
        t = tab[tab.route == route]
        if len(t) >= 2:
            slopes[route] = dict(n_points=len(t),
                                 time_vs_cells=slope(t.cells_after_doublets, t.total_compute_s),
                                 peak_rss_internal_vs_cells=slope(t.cells_after_doublets, t.peak_rss_gib_internal),
                                 peak_rss_external_vs_cells=slope(t.cells_after_doublets, t.peak_rss_gib_external),
                                 x='cells after doublet removal (log10); total_compute_s excludes start-up and output writing')
    summary['loglog_slopes'] = slopes
    sb, sbd = seed_baseline(B)
    if sb is not None:
        sb.to_csv(out / 'seed_baseline_n10000.csv', index=False)
        summary['seed_baseline_n10000'] = sbd
    with open(out / 'scaling_summary.json', 'w') as f:
        json.dump(summary, f, indent=1, default=str)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), constrained_layout=True)
    style = {'R': dict(color='#4C72B0', marker='o', label='R (Seurat 6)'),
             'ScTidy': dict(color='#DD8452', marker='s', label='ScTidy')}
    for ax, col, lab in ((axes[0], 'total_compute_s', 'Wall time (s)'),
                         (axes[1], 'peak_rss_gib_internal', 'Peak RSS (GiB)')):
        for route, st in style.items():
            t = tab[tab.route == route].sort_values('cells_after_doublets')
            if len(t):
                b = slopes.get(route, {}).get('time_vs_cells' if col == 'total_compute_s' else 'peak_rss_internal_vs_cells')
                lbl = st['label'] + (f' (slope {b:.2f})' if b is not None else '')
                ax.plot(t.cells_after_doublets, t[col], color=st['color'], marker=st['marker'], label=lbl, lw=1.5, ms=5)
        ax.set_xscale('log'); ax.set_yscale('log')
        ax.set_xlabel('Cells after doublet removal'); ax.set_ylabel(lab)
        ax.grid(True, which='both', lw=0.3, alpha=0.5); ax.legend(frameon=False, fontsize=8)
    axes[0].set_title('a  Runtime (single thread)', loc='left', fontsize=10)
    axes[1].set_title('b  Peak memory', loc='left', fontsize=10)
    for ext in ('png', 'pdf'):
        fig.savefig(B / 'figures' / f'scaling_time_memory.{ext}', dpi=300)
    print(tab.to_string(index=False)); print(json.dumps(slopes, indent=1))
    if sb is not None:
        print(sb.to_string(index=False))


if __name__ == '__main__':
    if sys.argv[1:2] in (['-h'], ['--help']) or len(sys.argv) - 1 != 1:  # usage guard (repository copy)
        print(__doc__)
        sys.exit(0 if sys.argv[1:2] in (['-h'], ['--help']) else 2)
    main(Path(sys.argv[1]))
