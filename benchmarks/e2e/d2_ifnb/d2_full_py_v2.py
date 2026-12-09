# SPDX-License-Identifier: GPL-3.0-or-later
"""D2 full route v2 (post-fix), scTidy side. Identical to d2_full_py.py (v1) except two opt-in Seurat-exact
options added after the v1 Stage A diagnosis: normalize_log1p(flavor='seurat') and
select_highly_variable(batch_combine='seurat'); presto p-values below 1e-308 are no longer flushed to 0.
v1 results are kept unchanged in d2_full/.

Original v1 description: the Python counterpart of d2_full_r.R, one seed per call.

usage: python -I -B d2_full_py_v2.py DATA_DIR OUT_DIR SEED R_RUN_DIR
Input construction matches d2_full_r.R (demuxlet singlets; Seurat CreateSeuratObject filter
min.features=200 then min.cells=3); the resulting cell/feature sets are asserted equal to the R
run's input_*.txt (R_RUN_DIR, any seed). Then, per the user's workflow:
scDblFinder port per sample (n_components=50, min_cells=100) -> remove doublets -> pct_mt (^MT-)
-> LogNormalize (1e4) -> vst HVG 2000 per sample + consensus (seurat_v3, batch_column=sample)
-> Seurat ScaleData regressing pct_mt (scale.max 10) -> PCA 50 -> harmonypy with the Seurat
HarmonyIntegration settings (lambda 1, max.iter.cluster 20, epsilon.cluster 1e-5, epsilon.harmony 0.01)
-> Seurat SNN (harmony dims 1:30, k=20, exact kNN) -> Louvain 0.1-0.9 -> FindAllMarkers port at 0.5
with find_all_cluster_markers.R defaults.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repository checkout (sctidy is not installed); -I drops PYTHONPATH
import gzip, json, resource, time
from pathlib import Path
import anndata as ad
import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse as sp

RES = [round(0.1 * i, 1) for i in range(1, 10)]


def r_make_unique(names, sep='.'):
    """R base::make.unique: later duplicates get sep + smallest unused counter (per name)."""
    existing, seen, cnt, out = set(names), set(), {}, list(names)
    for i, n in enumerate(names):
        if n in seen:
            k = cnt.get(n, 1)
            while f'{n}{sep}{k}' in existing:
                k += 1
            out[i] = f'{n}{sep}{k}'; existing.add(out[i]); cnt[n] = k + 1
        else:
            seen.add(n)
    return out


def read_input(D):
    genes = pd.read_csv(D / 'GSE96583_batch2.genes.tsv.gz', sep='\t', header=None, keep_default_na=False)[1].astype(str).tolist()
    genes = np.array(r_make_unique(genes))
    mats, names = [], []
    for s, mtx, bc in (('ctrl', 'GSM2560248_2.1.mtx.gz', 'GSM2560248_barcodes.tsv.gz'),
                       ('stim', 'GSM2560249_2.2.mtx.gz', 'GSM2560249_barcodes.tsv.gz')):
        with gzip.open(D / mtx) as f:
            m = sp.csr_matrix(scipy.io.mmread(f).T)  # cells x genes
        b = [l.strip() for l in gzip.open(D / bc, 'rt')]
        assert m.shape == (len(b), len(genes))
        mats.append(m); names += [f'{s}_{x}' for x in b]
    x = sp.vstack(mats).tocsr()
    ann = pd.read_csv(D / 'GSE96583_batch2.total.tsne.df.tsv.gz', sep='\t')
    assert len(ann) == x.shape[0] and (ann['stim'].to_numpy() == np.array([n.split('_')[0] for n in names])).all()
    keep = (ann['multiplets'] == 'singlet').to_numpy()
    x = x[keep]; obs = pd.DataFrame({'stim': ann['stim'].to_numpy()[keep], 'cell_type': ann['cell'].to_numpy()[keep],
                                     'ind': ann['ind'].to_numpy()[keep]}, index=np.array(names)[keep])
    var = pd.Index(genes).str.replace('_', '-')  # Seurat replaces "_" in feature names with "-"
    # CreateSeuratObject: cells with >= 200 detected features, then features detected in >= 3 of them.
    cell_ok = np.diff(x.indptr) >= 200
    x = x[cell_ok]; obs = obs.iloc[cell_ok]
    gene_ok = np.bincount(x.indices, minlength=x.shape[1]) >= 3
    x = x[:, gene_ok].tocsr(); var = var[gene_ok]
    a = ad.AnnData(x.astype(np.float32), obs=obs, var=pd.DataFrame(index=var))
    a.layers['counts'] = a.X.copy()
    a.obs['sample'] = a.obs['stim'].astype(str)
    return a


def main(D, OUT, SEED, RDIR):
    from sctidy.sc_doublets import run_scdblfinder, remove_doublets
    from sctidy.sc_qc import add_qc_metrics
    from sctidy.scanpy_workflow import normalize_log1p, select_highly_variable, scale_data
    from sctidy.dimensionality import run_pca
    from sctidy.sc_integration import run_harmony
    from sctidy.dimensionality import build_neighbors, find_clusters
    from sctidy.sc_markers import find_all_markers
    OUT.mkdir(parents=True, exist_ok=False)
    tm = {}; t = time.time()
    a = read_input(D)
    r_cells = (RDIR / 'input_cells.txt').read_text().split(); r_feat = (RDIR / 'input_features.txt').read_text().split()
    input_check = dict(cells_equal=list(a.obs_names) == r_cells, features_equal=list(a.var_names) == r_feat,
                       n_cells=a.n_obs, n_features=a.n_vars)
    assert input_check['cells_equal'] and input_check['features_equal'], input_check
    tm['read'] = time.time() - t

    t = time.time()
    a = run_scdblfinder(a, source='layer:counts', library_column='sample', n_components=50, min_cells=100, random_seed=SEED)
    dbl = a.obs[['scDblFinder_score', 'scDblFinder_class']].copy()
    a = remove_doublets(a, method='scdblfinder', unassessed='keep')
    tm['scdblfinder'] = time.time() - t

    t = time.time()
    a = add_qc_metrics(a, source='layer:counts', species='human')
    a = normalize_log1p(a, source='layer:counts', target_sum=1e4, layer='lognorm', flavor='seurat')
    a = select_highly_variable(a, source='layer:counts', flavor='seurat_v3', n_top_genes=2000, batch_column='sample',
                               batch_combine='seurat')
    hvg_mask = a.var['highly_variable'].to_numpy()
    order = a.var.loc[hvg_mask].sort_values(['highly_variable_nbatches', 'highly_variable_rank'],
                                            ascending=[False, True]).index
    a = scale_data(a, source='layer:lognorm', layer='scaled', flavor='seurat', vars_to_regress=['pct_mt'],
                   max_value=10, mask_var='highly_variable', allow_dense=True, max_dense_bytes=8_000_000_000)
    tm['normalize_hvg_scale'] = time.time() - t
    t = time.time()
    a = run_pca(a, source='layer:scaled', n_comps=50, mask_var='highly_variable', key_added='pca', random_seed=SEED)
    tm['pca'] = time.time() - t
    t = time.time()
    a = run_harmony(a, batch_column='sample', reduction='pca', key_added='X_harmony', random_seed=SEED,
                    lamb=1.0, max_iter_kmeans=20, epsilon_cluster=1e-5, epsilon_harmony=0.01)
    tm['harmony'] = time.time() - t
    t = time.time()
    a = build_neighbors(a, method='seurat', reduction='harmony', dims=30, n_neighbors=20)
    a = find_clusters(a, method='seurat', resolutions=RES, random_seed=SEED)
    tm['clustering'] = time.time() - t
    cl_cols = {f'res_{r}': f'seurat_louvain_res_{str(r).replace(".", "_")}' for r in RES}
    t = time.time()
    mk = find_all_markers(a, source='layer:lognorm', groupby=cl_cols['res_0.5'], logfc_threshold=0.1, min_pct=0.1,
                          only_pos=True, max_cells_per_ident=2000, random_seed=42)
    tm['markers'] = time.time() - t

    hvg = [g for g in order]
    (OUT / 'hvg.txt').write_text('\n'.join(hvg) + '\n')
    a.var.loc[:, [c for c in a.var.columns if c.startswith(('highly_variable', 'variances', 'means'))]].to_csv(OUT / 'hvf.csv')
    pcs = [f'PC_{i}' for i in range(1, 51)]
    pd.DataFrame(a.obsm['X_pca'], index=a.obs_names, columns=pcs).to_csv(OUT / 'pca.csv')
    pd.DataFrame(a.obsm['X_harmony'], index=a.obs_names, columns=[f'harmony_{i}' for i in range(1, 51)]).to_csv(OUT / 'harmony.csv')
    cells = a.obs[['sample', 'stim', 'cell_type', 'pct_mt', 'scDblFinder_score']].copy()
    for k, c in cl_cols.items():
        cells[k] = a.obs[c].astype(str)
    cells.index.name = 'cell'; cells.to_csv(OUT / 'cells.csv')
    dbl.index.name = 'cell'; dbl.to_csv(OUT / 'doublets_all.csv')
    # scTidy >= v0.1.0 names marker columns p_value/avg_log2_fc/adjusted_p_value; export with the Seurat
    # column names used by the R side and by the frozen evidence files (values unchanged).
    mk = mk.rename(columns={'p_value': 'p_val', 'avg_log2_fc': 'avg_log2FC', 'adjusted_p_value': 'p_val_adj'})
    mk.to_csv(OUT / 'markers_res0.5.csv', index=False)
    peak_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2
    import sctidy, harmonypy, scanpy
    json.dump(dict(route='v2 (flavor=seurat, batch_combine=seurat)', seed=SEED, input_check=input_check, cells_retained=int(a.n_obs),
                   doublets_called=int((dbl['scDblFinder_class'] == 'doublet').sum()),
                   seconds={k: round(v, 1) for k, v in tm.items()}, peak_rss_gb=round(peak_gb, 2),
                   versions=dict(harmonypy=getattr(harmonypy, '__version__', 'unknown'), scanpy=scanpy.__version__,
                                 anndata=ad.__version__, numpy=np.__version__)),
              open(OUT / 'py_session.json', 'x'), indent=1)
    print('Py done seed', SEED, a.n_obs, 'cells')


if __name__ == '__main__':
    if sys.argv[1:2] in (['-h'], ['--help']) or len(sys.argv) - 1 != 4:  # usage guard (repository copy)
        print(__doc__)
        sys.exit(0 if sys.argv[1:2] in (['-h'], ['--help']) else 2)
    main(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4]))
