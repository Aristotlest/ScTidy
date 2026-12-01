# SPDX-License-Identifier: GPL-3.0-or-later
"""D2 free-run evaluation against SCOPE v2 criteria (rules fixed before results were read).

usage: python -I -B d2_evaluate.py D2_DIR OUT_PREFIX
D2_DIR holds r_s{1..5}/ (d2_full_r.R) and py_s{1..5}/ (d2_full_py.py). Writes OUT_PREFIX.json.

Labelings. R reference set = 15: user workflow (Annoy kNN, irlba PCA) 'R_main', exact-kNN variant
'R_rann', exact-PCA variant 'R_exactpca', seeds 1-5 each. Py = 5 seeds. Cell sets differ after each
run's own scDblFinder, so every pairwise comparison uses the intersection of the two runs' cells.
Criterion B (primary resolution 0.5): median ARI(Py_i, R_main_j) over the 25 pairs >= min pairwise ARI
within the R reference set (105 pairs); if that min is >= 0.99 the floor is 0.90 instead.
Also reported (no pass/fail): every resolution, NMI, Py vs all 15 R labelings, ARI vs the published
Kang cell types, doublet-call agreement, PCA subspace, harmony kNN overlap, free-run marker overlap.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import itertools, json, re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score as ari, normalized_mutual_info_score as nmi, cohen_kappa_score
from sklearn.neighbors import NearestNeighbors

RES = [round(0.1 * i, 1) for i in range(1, 10)]
SEEDS = range(1, 6)


def load(D):
    runs, emb, mk, meta = {}, {}, {}, {}
    for s in SEEDS:
        r = pd.read_csv(D / f'r_s{s}' / 'cells.csv', index_col='cell')
        for tag, pre in (('R_main', 'RNA_snn_res.'), ('R_rann', 'rann_snn_res.'), ('R_exactpca', 'ex_snn_res.')):
            runs[f'{tag}_s{s}'] = r[[f'{pre}{x}' for x in RES]].set_axis([str(x) for x in RES], axis=1).astype(str)
        emb[f'R_main_s{s}'] = pd.read_csv(D / f'r_s{s}' / 'harmony.csv', index_col=0)
        emb[f'R_exactpca_s{s}'] = pd.read_csv(D / f'r_s{s}' / 'harmony_exactpca.csv', index_col=0)
        emb[f'Rpca_s{s}'] = pd.read_csv(D / f'r_s{s}' / 'pca.csv', index_col=0)
        mk[f'R_main_s{s}'] = pd.read_csv(D / f'r_s{s}' / 'markers_res0.5.csv').rename(columns={'gene': 'g'})
        meta[f'R_s{s}'] = dict(cells=set(r.index), cell_type=r['cell_type'])
        p = pd.read_csv(D / f'py_s{s}' / 'cells.csv', index_col='cell')
        runs[f'Py_s{s}'] = p[[f'res_{x}' for x in RES]].set_axis([str(x) for x in RES], axis=1).astype(str)
        emb[f'Py_s{s}'] = pd.read_csv(D / f'py_s{s}' / 'harmony.csv', index_col=0)
        emb[f'Pypca_s{s}'] = pd.read_csv(D / f'py_s{s}' / 'pca.csv', index_col=0)
        mk[f'Py_s{s}'] = pd.read_csv(D / f'py_s{s}' / 'markers_res0.5.csv').rename(columns={'gene_id': 'g'})
        meta[f'Py_s{s}'] = dict(cells=set(p.index), cell_type=p['cell_type'])
    return runs, emb, mk, meta


def grp(n):
    return re.sub(r'_s\d+$', '', n)


def pair_scores(runs, a, b, res):
    common = runs[a].index.intersection(runs[b].index)
    x, y = runs[a].loc[common, res], runs[b].loc[common, res]
    return ari(x, y), nmi(x, y), len(common)


def summ(v):
    v = np.asarray(v, float)
    return dict(n=int(v.size), median=float(np.median(v)), min=float(v.min()), max=float(v.max()))


def knn_sets(e, cells, k=20, dims=30):
    x = e.loc[cells].to_numpy()[:, :dims]
    return NearestNeighbors(n_neighbors=k).fit(x).kneighbors(x, return_distance=False)


def knn_jaccard(i1, i2):
    return float(np.mean([len(set(a) & set(b)) / len(set(a) | set(b)) for a, b in zip(i1, i2)]))


def cancor_mean(x, y, k=30):
    qx, _ = np.linalg.qr(x[:, :k] - x[:, :k].mean(0)); qy, _ = np.linalg.qr(y[:, :k] - y[:, :k].mean(0))
    return float(np.mean(np.clip(np.linalg.svd(qx.T @ qy, compute_uv=False), 0, 1)))


def top_markers(m, n=50):
    m = m[m['p_val_adj'] < 0.05].sort_values(['cluster', 'p_val', 'avg_log2FC'], ascending=[True, True, False])
    return {str(c): g for c, g in m.groupby('cluster', sort=False)}


def marker_overlap(runs, mk, a, b):
    """Hungarian-match res-0.5 clusters on common cells; per matched pair top-50 Jaccard and logFC Spearman."""
    common = runs[a].index.intersection(runs[b].index)
    ct = pd.crosstab(runs[a].loc[common, '0.5'], runs[b].loc[common, '0.5'])
    r_, c_ = linear_sum_assignment(-ct.to_numpy())
    ta, tb = top_markers(mk[a]), top_markers(mk[b])
    jac, rho = [], []
    for i, j in zip(r_, c_):
        ca, cb = str(ct.index[i]), str(ct.columns[j])
        if ca not in ta or cb not in tb:
            continue
        ga, gb = ta[ca].head(50), tb[cb].head(50)
        sa, sb = set(ga['g']), set(gb['g'])
        jac.append(len(sa & sb) / len(sa | sb))
        sh = ga.merge(gb, on='g')
        if len(sh) >= 5:
            rho.append(spearmanr(sh['avg_log2FC_x'], sh['avg_log2FC_y']).statistic)
    return float(np.median(jac)), float(np.median(rho)) if rho else float('nan')


def main(D, prefix):
    runs, emb, mk, meta = load(D)
    names = list(runs)
    rref = [n for n in names if n.startswith('R_')]
    rmain = [n for n in names if n.startswith('R_main')]
    py = [n for n in names if n.startswith('Py')]
    out = dict(resolution_primary=0.5, n_cells={n: int(len(runs[n])) for n in names},
               n_clusters_res05={n: int(runs[n]['0.5'].nunique()) for n in names})
    per_res = {}
    for res in [str(x) for x in RES]:
        rr = [pair_scores(runs, a, b, res) for a, b in itertools.combinations(rref, 2)]
        pm = [pair_scores(runs, a, b, res) for a in py for b in rmain]
        pa = [pair_scores(runs, a, b, res) for a in py for b in rref]
        pp = [pair_scores(runs, a, b, res) for a, b in itertools.combinations(py, 2)]
        rmm = [pair_scores(runs, a, b, res) for a, b in itertools.combinations(rmain, 2)]
        rref_min = min(x[0] for x in rr)
        thr = 0.90 if rref_min >= 0.99 else rref_min
        med = float(np.median([x[0] for x in pm]))
        per_res[res] = dict(
            ari_R_reference=summ([x[0] for x in rr]), ari_R_main_within=summ([x[0] for x in rmm]),
            ari_Py_vs_R_main=summ([x[0] for x in pm]), ari_Py_vs_R_reference=summ([x[0] for x in pa]),
            ari_Py_within=summ([x[0] for x in pp]),
            nmi_R_reference=summ([x[1] for x in rr]), nmi_Py_vs_R_main=summ([x[1] for x in pm]),
            common_cells_Py_vs_R_main=summ([x[2] for x in pm]),
            criterion_B=dict(threshold=thr, floor_used=rref_min >= 0.99, median_ari_Py_vs_R_main=med, passed=med >= thr))
    out['clustering'] = per_res
    out['criterion_B_primary'] = per_res['0.5']['criterion_B']
    out['ari_vs_published_cell_type_res05'] = {
        n: float(ari(runs[n]['0.5'], meta[('Py_' if n.startswith('Py') else 'R_') + n[-2:]]['cell_type'].loc[runs[n].index]))
        for n in names}

    # Doublet calls: removed sets within the shared input.
    inp = set((D / 'r_s1' / 'input_cells.txt').read_text().split())
    allc = sorted(inp)

    def removed(tag):
        kept = meta[tag]['cells']
        return np.array([c not in kept for c in allc])
    rtags = [f'R_s{s}' for s in SEEDS]; ptags = [f'Py_s{s}' for s in SEEDS]
    kap = lambda a, b: cohen_kappa_score(removed(a), removed(b))
    out['doublets'] = dict(
        n_removed={t: int(removed(t).sum()) for t in rtags + ptags},
        kappa_R_within=summ([kap(a, b) for a, b in itertools.combinations(rtags, 2)]),
        kappa_Py_vs_R=summ([kap(a, b) for a in ptags for b in rtags]),
        kappa_Py_within=summ([kap(a, b) for a, b in itertools.combinations(ptags, 2)]))

    # PCA subspace and harmony kNN overlap (common cells).
    def pairs_metric(fn, A, B, same=False):
        it = itertools.combinations(A, 2) if same else itertools.product(A, B)
        vals = []
        for a, b in it:
            common = emb[a].index.intersection(emb[b].index)
            vals.append(fn(a, b, common))
        return summ(vals)
    cc = lambda a, b, c: cancor_mean(emb[a].loc[c].to_numpy(), emb[b].loc[c].to_numpy())
    kj = lambda a, b, c: knn_jaccard(knn_sets(emb[a], c), knn_sets(emb[b], c))
    rp, pp_ = [f'Rpca_s{s}' for s in SEEDS], [f'Pypca_s{s}' for s in SEEDS]
    rh, ph = [f'R_main_s{s}' for s in SEEDS], [f'Py_s{s}' for s in SEEDS]
    out['pca_cancor30'] = dict(R_within=pairs_metric(cc, rp, None, True), Py_vs_R=pairs_metric(cc, pp_, rp))
    out['harmony_knn_jaccard_k20_30d'] = dict(
        R_within=pairs_metric(kj, rh, None, True), Py_vs_R=pairs_metric(kj, ph, rh),
        R_main_vs_R_exactpca_same_seed=summ([kj(f'R_main_s{s}', f'R_exactpca_s{s}',
                                                emb[f'R_main_s{s}'].index) for s in SEEDS]))

    mo = lambda pairs: [marker_overlap(runs, mk, a, b) for a, b in pairs]
    rr = mo(itertools.combinations(rmain, 2)); pr = mo([(a, b) for a in py for b in rmain])
    out['markers_free_run_res05'] = dict(
        top50_jaccard_R_within=summ([x[0] for x in rr]), top50_jaccard_Py_vs_R=summ([x[0] for x in pr]),
        logfc_spearman_R_within=summ([x[1] for x in rr]), logfc_spearman_Py_vs_R=summ([x[1] for x in pr]))
    res = {}
    for s in SEEDS:
        txt = (D / f'r_s{s}' / 'r_session.txt').read_text().splitlines()
        res[f'R_s{s}'] = [l for l in txt if l.startswith(('time', 'VmHWM'))]
        res[f'Py_s{s}'] = {k: v for k, v in json.loads((D / f'py_s{s}' / 'py_session.json').read_text()).items()
                           if k in ('seconds', 'peak_rss_gb')}
    out['resources'] = res
    with open(prefix + '.json', 'x') as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: out[k] for k in ('criterion_B_primary', 'doublets', 'pca_cancor30',
                                          'harmony_knn_jaccard_k20_30d', 'markers_free_run_res05')}, indent=1))


if __name__ == '__main__':
    if sys.argv[1:2] in (['-h'], ['--help']) or len(sys.argv) - 1 != 2:  # usage guard (repository copy)
        print(__doc__)
        sys.exit(0 if sys.argv[1:2] in (['-h'], ['--help']) else 2)
    main(Path(sys.argv[1]), sys.argv[2])
