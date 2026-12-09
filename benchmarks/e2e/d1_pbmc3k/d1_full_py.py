# SPDX-License-Identifier: GPL-3.0-or-later
"""D1 full route, scTidy side (PBMC3k, single sample, no integration). One seed per call.

usage: python -I -B d1_full_py.py DATA_DIR OUT_DIR SEED R_RUN_DIR
Template: d2_full_py_v3.py minus Harmony (single sample), with the same v2 Seurat-exact options
(normalize_log1p(flavor='seurat'), Seurat ScaleData port, presto p-value fix in find_all_markers).
Input matches d1_full_r.R (Read10X gene symbols made unique, "_" -> "-", CreateSeuratObject
min.features = 200 then min.cells = 3); cell/feature sets are asserted equal to the R run's input_*.txt.
Then: scDblFinder port (n_components = 50, min_cells = 100) -> remove doublets -> pct_mt (^MT-)
-> LogNormalize (1e4) -> vst HVG 2000 (seurat_v3, one layer) -> Seurat ScaleData regressing pct_mt
(scale.max 10) -> PCA 50 (ARPACK) -> Seurat SNN (pca dims 1:30, k = 20, exact kNN) -> Louvain 0.1-0.9
-> FindAllMarkers port at 0.5 with find_all_cluster_markers.R defaults.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repository checkout (sctidy is not installed); -I drops PYTHONPATH
import hashlib, json, resource, time
from pathlib import Path
import anndata as ad
import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse as sp

RES = [round(0.1 * i, 1) for i in range(1, 10)]
SCTIDY_MODULES = ['sc_doublets', '_scdblfinder', 'sc_qc', 'scanpy_workflow', 'dimensionality',
                  'sc_snn_clustering', 'sc_markers']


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
    """Seurat Read10X(gene.column = 2) + CreateSeuratObject(min.cells = 3, min.features = 200)."""
    genes = pd.read_csv(D / 'genes.tsv', sep='\t', header=None, keep_default_na=False)[1].astype(str).tolist()
    genes = np.array(r_make_unique(genes))
    bc = [l.strip() for l in open(D / 'barcodes.tsv')]
    x = sp.csr_matrix(scipy.io.mmread(D / 'matrix.mtx').T)  # cells x genes
    assert x.shape == (len(bc), len(genes))
    var = pd.Index(genes).str.replace('_', '-')  # Seurat replaces "_" in feature names with "-"
    cell_ok = np.diff(x.indptr) >= 200
    x = x[cell_ok]; obs = pd.DataFrame(index=np.array(bc)[cell_ok])
    gene_ok = np.bincount(x.indices, minlength=x.shape[1]) >= 3
    x = x[:, gene_ok].tocsr(); var = var[gene_ok]
    a = ad.AnnData(x.astype(np.float32), obs=obs, var=pd.DataFrame(index=var))
    a.layers['counts'] = a.X.copy()
    a.obs['sample'] = 'pbmc3k'
    return a


def sctidy_fingerprint():
    root = Path(__file__).resolve().parents[3] / 'sctidy'
    return {m: hashlib.sha256((root / f'{m}.py').read_bytes()).hexdigest()[:16] for m in SCTIDY_MODULES
            if (root / f'{m}.py').exists()}


def main(D, OUT, SEED, RDIR):
    fp_start = sctidy_fingerprint()
    from sctidy.sc_doublets import run_scdblfinder, remove_doublets
    from sctidy.sc_qc import add_qc_metrics
    from sctidy.scanpy_workflow import normalize_log1p, select_highly_variable, scale_data
    from sctidy.dimensionality import run_pca
    from sctidy.dimensionality import build_neighbors, find_clusters
    from sctidy.sc_markers import find_all_markers
    OUT.mkdir(parents=True, exist_ok=False)
    tm = {}; t0 = t = time.time()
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
    a = select_highly_variable(a, source='layer:counts', flavor='seurat_v3', n_top_genes=2000)
    hvg_mask = a.var['highly_variable'].to_numpy()
    order = a.var.loc[hvg_mask].sort_values('highly_variable_rank', kind='stable').index
    a = scale_data(a, source='layer:lognorm', layer='scaled', flavor='seurat', vars_to_regress=['pct_mt'],
                   max_value=10, mask_var='highly_variable', allow_dense=True, max_dense_bytes=8_000_000_000)
    tm['normalize_hvg_scale'] = time.time() - t
    t = time.time()
    a = run_pca(a, source='layer:scaled', n_comps=50, mask_var='highly_variable', key_added='pca', random_seed=SEED)
    tm['pca'] = time.time() - t
    t = time.time()
    a = build_neighbors(a, method='seurat', reduction='pca', dims=30, n_neighbors=20)
    a = find_clusters(a, method='seurat', resolutions=RES, random_seed=SEED)
    tm['clustering'] = time.time() - t
    cl_cols = {f'res_{r}': f'seurat_louvain_res_{str(r).replace(".", "_")}' for r in RES}
    t = time.time()
    mk = find_all_markers(a, source='layer:lognorm', groupby=cl_cols['res_0.5'], logfc_threshold=0.1, min_pct=0.1,
                          only_pos=True, max_cells_per_ident=2000, random_seed=42)
    tm['markers'] = time.time() - t
    tm['total_after_imports'] = time.time() - t0

    (OUT / 'hvg.txt').write_text('\n'.join(order) + '\n')
    a.var.loc[:, [c for c in a.var.columns if c.startswith(('highly_variable', 'variances', 'means'))]].to_csv(OUT / 'hvf.csv')
    pd.DataFrame(a.obsm['X_pca'], index=a.obs_names, columns=[f'PC_{i}' for i in range(1, 51)]).to_csv(OUT / 'pca.csv')
    cells = a.obs[['sample', 'pct_mt', 'scDblFinder_score']].copy()
    for k, c in cl_cols.items():
        cells[k] = a.obs[c].astype(str)
    cells.index.name = 'cell'; cells.to_csv(OUT / 'cells.csv')
    dbl.index.name = 'cell'; dbl.to_csv(OUT / 'doublets_all.csv')
    # scTidy >= v0.1.0 names marker columns p_value/avg_log2_fc/adjusted_p_value; export with the Seurat
    # column names used by the R side and by the frozen evidence files (values unchanged).
    mk = mk.rename(columns={'p_value': 'p_val', 'avg_log2_fc': 'avg_log2FC', 'adjusted_p_value': 'p_val_adj'})
    mk.to_csv(OUT / 'markers_res0.5.csv', index=False)
    peak_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2
    import scanpy, sklearn, scipy
    fp_end = sctidy_fingerprint()
    json.dump(dict(route='D1 (d2_full_py_v3 minus Harmony; single sample)', seed=SEED, input_check=input_check,
                   cells_retained=int(a.n_obs), doublets_called=int((dbl['scDblFinder_class'] == 'doublet').sum()),
                   seconds={k: round(v, 2) for k, v in tm.items()}, peak_rss_gb=round(peak_gb, 3),
                   sctidy_module_sha256_16=fp_start, sctidy_modules_unchanged_during_run=fp_start == fp_end,
                   versions=dict(python=sys.version.split()[0], scanpy=scanpy.__version__, anndata=ad.__version__,
                                 numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__)),
              open(OUT / 'py_session.json', 'x'), indent=1)
    print('Py done seed', SEED, a.n_obs, 'cells')


if __name__ == '__main__':
    if sys.argv[1:2] in (['-h'], ['--help']) or len(sys.argv) - 1 != 4:  # usage guard (repository copy)
        print(__doc__)
        sys.exit(0 if sys.argv[1:2] in (['-h'], ['--help']) else 2)
    main(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4]))
