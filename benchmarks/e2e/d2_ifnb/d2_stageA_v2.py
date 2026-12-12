# SPDX-License-Identifier: GPL-3.0-or-later
"""D2 Stage A v2 (post-fix): as d2_stageA.py (v1) but with the Seurat LogNormalize (Seurat route),
select_highly_variable(batch_combine='seurat'), exact CSV float parsing (round_trip) and an extra A3 check
that the consensus rule applied to R's own per-layer ranks reproduces R's HVG order. v1 output is kept.
scTidy 0.5.0 API: every object is set to the workflow 'seurat_default' (Seurat route, Seurat defaults).

v1 description: D2 Stage A (deterministic stages) and conditional analyses on the R run's own cells.

usage: python -I -B d2_stageA_v2.py DATA_DIR R_RUN_DIR OUT_DIR
Given the cells R retained (after its scDblFinder), recompute with scTidy and compare to R:
  A1 pct_mt; A2 LogNormalize values (300 fixed cells, all features); A3 per-sample vst standardized
  variance (rtol 1e-9) and the consensus HVG list (set and order); A4 ScaleData (regress pct_mt,
  scale.max 10) on R's HVGs for the 300 cells (atol 1e-10).
Conditional analyses (inputs fixed to R's):
  C1 FindAllMarkers port on R's resolution-0.5 labels vs R FindAllMarkers (rtol 1e-12);
  C2 SNN/Louvain port on R's harmony embedding: exact kNN (nn_method='rann') vs R nn.method='rann' clusters
     ('C2_snn_on_R_harmony') and Annoy kNN (default) vs R's default clusters ('C2_annoy_snn_on_R_harmony');
  C3 PCA (Seurat route) on scTidy scale.data vs R irlba / prcomp PCA: mean canonical correlation, 30 PCs.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import json
from pathlib import Path
import numpy as np
import pandas as pd
import anndata as ad
import scipy.sparse

RES = [round(0.1 * i, 1) for i in range(1, 10)]


def rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = np.abs(a - b); m = np.maximum(np.abs(a), np.abs(b))
    return float(np.max(np.where(m > 0, d / np.where(m > 0, m, 1), 0))) if a.size else 0.0


def cancor_mean(x, y, k=30):
    qx, _ = np.linalg.qr(x[:, :k] - x[:, :k].mean(0)); qy, _ = np.linalg.qr(y[:, :k] - y[:, :k].mean(0))
    return float(np.mean(np.clip(np.linalg.svd(qx.T @ qy, compute_uv=False), 0, 1)))


def main(D, R, OUT):
    from d2_full_py import read_input
    from sctidy.workflows.samples_workflow import set_workflow
    from sctidy.qc.metrics import add_qc_metrics
    from sctidy.pp.scanpy_workflow import normalize_log1p, select_highly_variable, scale_data
    from sctidy.pp.dimensionality import run_pca
    from sctidy.pp.dimensionality import build_neighbors
    from sctidy.clustering.graph_clusters import find_clusters
    from sctidy.annotation.markers import find_all_markers
    OUT.mkdir(parents=True, exist_ok=False)
    out = {}
    rc = pd.read_csv(R / 'cells.csv', index_col='cell')
    a = set_workflow(read_input(D), 'seurat_default')
    assert rc.index.isin(a.obs_names).all()
    a = a[rc.index].copy()
    a.obs['sample'] = a.obs['stim'].astype(str)

    a = add_qc_metrics(a, source='layer:counts', species='human')
    out['A1_pct_mt'] = dict(max_abs=float(np.max(np.abs(a.obs['pct_mt'].to_numpy() - rc['pct_mt'].to_numpy()))),
                            all_zero_in_R=bool((rc['pct_mt'] == 0).all()))

    a = normalize_log1p(a, source='layer:counts', target_sum=1e4, layer='lognorm')
    sc_cells = (R / 'stageA_cells.txt').read_text().split()
    rd = pd.read_csv(R / 'stageA_data.csv', dtype={'value': float}, float_precision='round_trip')
    sub = a[sc_cells].layers['lognorm'].tocoo()
    py = pd.DataFrame({'feature': a.var_names[sub.col], 'cell': np.array(sc_cells)[sub.row], 'py': sub.data})
    py = py[py.py != 0]
    m = rd.merge(py, on=['feature', 'cell'], how='outer', indicator=True)
    both = m[m._merge == 'both']
    out['A2_lognormalize'] = dict(n_R_nonzero=int(len(rd)), n_py_nonzero=int(len(py)),
                                  pattern_equal=bool((m._merge == 'both').all()),
                                  max_rel=rel(both.value, both.py),
                                  bitwise_equal=bool((both.value.to_numpy() == both.py.to_numpy()).all()))

    # A3: per-sample vst (R layers) and consensus.
    hvf = pd.read_csv(R / 'hvf.csv', index_col=0, float_precision='round_trip')
    a3 = {}
    for s in ('ctrl', 'stim'):
        col = [c for c in hvf.columns if c.endswith('variance.standardized') and s in c]
        assert len(col) == 1, (s, list(hvf.columns))
        b = select_highly_variable(a[a.obs['sample'] == s].copy(), source='layer:counts', n_top_genes=2000)
        rv = hvf.loc[b.var_names, col[0]].to_numpy(); pv = b.var['variances_norm'].to_numpy()
        ok = np.isfinite(rv) & np.isfinite(pv)
        rr = hvf.loc[b.var_names, col[0].replace('variance.standardized', 'rank')]
        a3[s] = dict(r_column=col[0], max_rel=rel(rv[ok], pv[ok]), n_compared=int(ok.sum()),
                     top2000_set_equal=set(b.var_names[b.var['highly_variable']]) == set(rr.index[rr.notna()]))
    r_hvg = (R / 'hvg.txt').read_text().split()
    b = select_highly_variable(a, source='layer:counts', n_top_genes=2000, batch_column='sample',
                               batch_combine='seurat')
    v = b.var.loc[b.var['highly_variable']]
    py_hvg = list(v.sort_values('highly_variable_rank').index)
    a3['consensus'] = dict(set_equal=set(py_hvg) == set(r_hvg), n_only_R=len(set(r_hvg) - set(py_hvg)),
                           n_only_py=len(set(py_hvg) - set(r_hvg)), order_equal=py_hvg == r_hvg,
                           n_order_mismatch=int(sum(x != y for x, y in zip(py_hvg, r_hvg))),
                           only_R=sorted(set(r_hvg) - set(py_hvg))[:20], only_py=sorted(set(py_hvg) - set(r_hvg))[:20])
    from sctidy.pp.scanpy_workflow import _seurat_consensus_order
    rk = [c for c in hvf.columns if c.endswith('_rank') and c.startswith('vf_vst_counts.')]
    pos = np.vstack([hvf[c].fillna(0).to_numpy(np.int64) for c in rk])
    rule = list(hvf.index[_seurat_consensus_order(np.asarray(hvf.index, dtype=object), pos, 2000)])
    a3['consensus_rule_on_R_layer_ranks'] = dict(order_equal=rule == r_hvg, rank_columns=rk)
    out['A3_vst'] = a3

    a.var['r_hvg'] = a.var_names.isin(r_hvg)
    a = scale_data(a, source='layer:lognorm', layer='scaled', vars_to_regress=['pct_mt'],
                   max_value=10, mask_var='r_hvg', allow_dense=True, max_dense_bytes=8_000_000_000)
    rs = pd.read_csv(R / 'stageA_scale.csv', index_col=0)
    rs.columns = [c.strip() for c in rs.columns]
    rs = rs.loc[r_hvg, sc_cells].astype(float)
    L = a[sc_cells, r_hvg].layers['scaled']  # CSR over all features (scale_data mask_var layout) or dense
    L = L.toarray() if scipy.sparse.issparse(L) else np.asarray(L)
    ps = pd.DataFrame(L.T, index=r_hvg, columns=sc_cells)
    out['A4_scaledata'] = dict(max_abs=float(np.max(np.abs(ps.to_numpy() - rs.to_numpy()))), shape=list(rs.shape))

    # C1: FindAllMarkers port on R labels.
    lab = rc['RNA_snn_res.0.5'].astype(int)
    a.obs['r_res05'] = pd.Categorical(lab.astype(str), categories=[str(x) for x in sorted(lab.unique())])
    mk = find_all_markers(a, source='layer:lognorm', groupby='r_res05', logfc_threshold=0.1, min_pct=0.1,
                          only_pos=True, max_cells_per_ident=2000, random_seed=42)
    # scTidy >= v0.1.0 names marker columns p_value/avg_log2_fc/adjusted_p_value; export with the Seurat
    # column names used by the R side and by the frozen evidence files (values unchanged).
    mk = mk.rename(columns={'p_value': 'p_val', 'avg_log2_fc': 'avg_log2FC', 'adjusted_p_value': 'p_val_adj'})
    mk.to_csv(OUT / 'markers_py_on_R_labels.csv', index=False)
    rm = pd.read_csv(R / 'markers_res0.5.csv', float_precision='round_trip')
    rm['cluster'] = rm['cluster'].astype(str); mk['cluster'] = mk['cluster'].astype(str)
    j = rm.merge(mk, left_on=['cluster', 'gene'], right_on=['cluster', 'gene_id'], how='outer', indicator=True)
    jb = j[j._merge == 'both']
    out['C1_markers_on_R_labels'] = dict(
        n_R=int(len(rm)), n_py=int(len(mk)), n_only_R=int((j._merge == 'left_only').sum()),
        n_only_py=int((j._merge == 'right_only').sum()), max_rel_p_val=rel(jb.p_val_x, jb.p_val_y),
        max_rel_avg_log2FC=rel(jb.avg_log2FC_x, jb.avg_log2FC_y),
        max_abs_pct1=float(np.max(np.abs(jb['pct.1'] - jb['pct_1']))), max_abs_pct2=float(np.max(np.abs(jb['pct.2'] - jb['pct_2']))))

    # C2: SNN/Louvain port on R's harmony embedding vs R rann clusters (seed from the R run).
    seed = int([l for l in (R / 'r_session.txt').read_text().splitlines() if l.startswith('seed ')][0].split()[1])
    h = pd.read_csv(R / 'harmony.csv', index_col=0).loc[rc.index]
    c = ad.AnnData(np.zeros((h.shape[0], 1), np.float32), obs=pd.DataFrame(index=h.index))
    c.obsm['X_harmony'] = h.to_numpy()
    c = set_workflow(c, 'seurat_default')
    from sklearn.metrics import adjusted_rand_score as ari
    for key, nn, rpre in (('C2_snn_on_R_harmony', 'rann', 'rann_snn_res.'),
                          ('C2_annoy_snn_on_R_harmony', 'annoy', 'RNA_snn_res.')):
        g = build_neighbors(c, reduction='harmony', dims=30, n_neighbors=20, nn_method=nn)
        g = find_clusters(g, resolutions=RES, random_seed=seed)
        c2 = {}
        for r in RES:
            p = g.obs[f'seurat_louvain_res_{str(r).replace(".", "_")}'].astype(int).to_numpy()
            q = rc[f'{rpre}{r}'].astype(int).to_numpy()
            c2[str(r)] = dict(labels_identical=bool((p == q).all()), ari=float(ari(p, q)))
        out[key] = c2

    # C3: PCA subspace.
    a = run_pca(a, source='layer:scaled', n_comps=50, mask_var='r_hvg', key_added='pca', random_seed=seed)
    x = a.obsm['X_pca']
    out['C3_pca_cancor30'] = dict(
        vs_R_irlba=cancor_mean(x, pd.read_csv(R / 'pca.csv', index_col=0).loc[rc.index].to_numpy()),
        vs_R_prcomp=cancor_mean(x, pd.read_csv(R / 'pca_exact.csv', index_col=0).loc[rc.index].to_numpy()),
        R_irlba_vs_R_prcomp=cancor_mean(pd.read_csv(R / 'pca.csv', index_col=0).loc[rc.index].to_numpy(),
                                        pd.read_csv(R / 'pca_exact.csv', index_col=0).loc[rc.index].to_numpy()))
    with open(OUT / 'stageA.json', 'x') as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    if sys.argv[1:2] in (['-h'], ['--help']) or len(sys.argv) - 1 != 3:  # usage guard (repository copy)
        print(__doc__)
        sys.exit(0 if sys.argv[1:2] in (['-h'], ['--help']) else 2)
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
