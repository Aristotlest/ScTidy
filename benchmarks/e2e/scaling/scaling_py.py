# SPDX-License-Identifier: GPL-3.0-or-later
"""Growth item 3b scaling route, scTidy side (single sample, no integration). One seed per call.

usage: python -I -B scaling_py.py DATA_DIR OUT_DIR SEED LAUNCH_EPOCH
DATA_DIR = subsets/n<size>/ (matrix.mtx.gz, genes.tsv.gz, barcodes.tsv.gz). LAUNCH_EPOCH = wall time (s) at which the
runner started this process (start-up time is reported separately).
Template d1_full_py.py (v2 Seurat-exact options) with: gz MTX input, mouse QC patterns (species='mouse', ^mt-),
scTidy UMAP as in invariance/run_route.py, per-stage peak RSS. The input cell/feature sets and the mito gene list
are compared with the R run afterwards by evaluate.py (the two routes run concurrently).
"""
import sys
from pathlib import Path
if sys.argv[1:2] in (['-h'], ['--help']) or not 3 <= len(sys.argv) - 1 <= 4:  # usage guard (repository copy)
    print(__doc__)
    sys.exit(0 if sys.argv[1:2] in (['-h'], ['--help']) else 2)
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repository checkout (sctidy is not installed); -I drops PYTHONPATH
import gzip, hashlib, json, re, resource, time
from pathlib import Path

LAUNCH = float(sys.argv[4]) if len(sys.argv) > 4 else time.time()
import anndata as ad
import numpy as np
import pandas as pd
import scipy.io
import scipy.io._fast_matrix_market as fmm
import scipy.sparse as sp
from threadpoolctl import threadpool_limits

fmm.PARALLELISM = 1  # single-threaded Matrix Market reader
RES = [round(0.1 * i, 1) for i in range(1, 10)]
DBR = 0.0788  # Amendment 2026-11-29: explicit expected doublet rate for every size (one sample)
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
    """Seurat ReadMtx(feature.column = 2) + CreateSeuratObject(min.cells = 3, min.features = 200)."""
    genes = pd.read_csv(D / 'genes.tsv.gz', sep='\t', header=None, keep_default_na=False)[1].astype(str).tolist()
    genes = np.array(r_make_unique(genes))
    with gzip.open(D / 'barcodes.tsv.gz', 'rt') as f:
        bc = [l.strip() for l in f]
    x = sp.csr_matrix(scipy.io.mmread(D / 'matrix.mtx.gz').T)  # cells x genes
    assert x.shape == (len(bc), len(genes))
    var = pd.Index(genes).str.replace('_', '-')  # Seurat replaces "_" in feature names with "-"
    cell_ok = np.diff(x.indptr) >= 200
    x = x[cell_ok]; obs = pd.DataFrame(index=np.array(bc)[cell_ok])
    gene_ok = np.bincount(x.indices, minlength=x.shape[1]) >= 3
    x = x[:, gene_ok].tocsr(); var = var[gene_ok]
    a = ad.AnnData(x.astype(np.float32), obs=obs, var=pd.DataFrame(index=var))
    a.layers['counts'] = a.X.copy()
    a.obs['sample'] = 'neurons'
    return a


def sctidy_fingerprint():
    root = Path(__file__).resolve().parents[3] / 'sctidy'
    return {m: hashlib.sha256((root / f'{m}.py').read_bytes()).hexdigest()[:16] for m in SCTIDY_MODULES
            if (root / f'{m}.py').exists()}


def rss_gib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2


def main(D, OUT, SEED):
    fp_start = sctidy_fingerprint()
    from sctidy.sc_doublets import run_scdblfinder, remove_doublets
    from sctidy.sc_qc import add_qc_metrics
    from sctidy.scanpy_workflow import normalize_log1p, select_highly_variable, scale_data
    from sctidy.dimensionality import run_pca, build_neighbors, run_scanpy_umap
    from sctidy.dimensionality import build_neighbors, find_clusters
    from sctidy.sc_markers import find_all_markers
    import scanpy, sklearn, scipy, xgboost, umap, pynndescent, numba  # noqa: F401  (load before the clock starts)
    OUT.mkdir(parents=True, exist_ok=False)
    tm, peak = {}, {}
    t_ready = time.time()

    def stage(name, t):
        tm[name] = time.time() - t; peak[name] = round(rss_gib(), 3)

    t = time.time()
    a = read_input(D)
    stage('read', t)
    input_cells, input_features = list(a.obs_names), list(a.var_names)
    mito_genes = [g for g in a.var_names if re.search('^mt-', g)]

    t = time.time()
    a = run_scdblfinder(a, source='layer:counts', library_column='sample', n_components=50, min_cells=100, random_seed=SEED,
                        expected_doublet_rate=DBR)
    dbl = a.obs[['scDblFinder_score', 'scDblFinder_class']].copy()
    _rec = a.uns['sctidy']['scdblfinder']
    dbr_record = dict(dbr=DBR, rate_mode=_rec['config']['rate_mode'],
                      libraries={k: {f: v.get(f) for f in ('label', 'expected_rate', 'threshold', 'doublets', 'input_cells')}
                                 for k, v in _rec['libraries'].items()})
    assert dbr_record['rate_mode'] == 'explicit' and all(v['expected_rate'] == DBR for v in dbr_record['libraries'].values())
    a = remove_doublets(a, method='scdblfinder', unassessed='keep')
    a = add_qc_metrics(a, source='layer:counts', species='mouse')
    stage('doublets_pctmt', t)

    t = time.time()
    a = normalize_log1p(a, source='layer:counts', target_sum=1e4, layer='lognorm', flavor='seurat')
    stage('normalize', t)
    t = time.time()
    a = select_highly_variable(a, source='layer:counts', flavor='seurat_v3', n_top_genes=2000)
    hvg_mask = a.var['highly_variable'].to_numpy()
    order = a.var.loc[hvg_mask].sort_values('highly_variable_rank', kind='stable').index
    stage('hvg', t)
    t = time.time()
    a = scale_data(a, source='layer:lognorm', layer='scaled', flavor='seurat', vars_to_regress=['pct_mt'],
                   max_value=10, mask_var='highly_variable', allow_dense=True, max_dense_bytes=8_000_000_000)
    stage('scale', t)
    t = time.time()
    a = run_pca(a, source='layer:scaled', n_comps=50, mask_var='highly_variable', key_added='pca', random_seed=SEED)
    stage('pca', t)
    t = time.time()
    a = build_neighbors(a, method='seurat', reduction='pca', dims=30, n_neighbors=20)
    stage('snn', t)
    t = time.time()
    a = find_clusters(a, method='seurat', resolutions=RES, random_seed=SEED)
    stage('louvain', t)
    t = time.time()
    a = build_neighbors(a, method='scanpy', reduction='pca', n_neighbors=30, dims=30, key_added='nn_umap', random_seed=SEED)
    a = run_scanpy_umap(a, neighbors_key='nn_umap', key_added='umap', random_seed=SEED)
    stage('umap', t)
    cl_cols = {f'res_{r}': f'seurat_louvain_res_{str(r).replace(".", "_")}' for r in RES}
    t = time.time()
    mk = find_all_markers(a, source='layer:lognorm', groupby=cl_cols['res_0.5'], logfc_threshold=0.1, min_pct=0.1,
                          only_pos=True, max_cells_per_ident=2000, random_seed=42)
    stage('markers', t)
    tm['total_compute'] = time.time() - t_ready
    peak_compute = rss_gib()

    t = time.time()
    (OUT / 'input_cells.txt').write_text('\n'.join(input_cells) + '\n')
    (OUT / 'input_features.txt').write_text('\n'.join(input_features) + '\n')
    (OUT / 'mito_genes.txt').write_text('\n'.join(mito_genes) + '\n')
    (OUT / 'hvg.txt').write_text('\n'.join(order) + '\n')
    a.var.loc[:, [c for c in a.var.columns if c.startswith(('highly_variable', 'variances', 'means'))]].to_csv(OUT / 'hvf.csv')
    pd.DataFrame(a.obsm['X_pca'], index=a.obs_names, columns=[f'PC_{i}' for i in range(1, 51)]).to_csv(OUT / 'pca.csv')
    pd.DataFrame(a.obsm['X_umap'], index=a.obs_names, columns=['umap_1', 'umap_2']).to_csv(OUT / 'umap.csv')
    cells = a.obs[['sample', 'pct_mt', 'scDblFinder_score']].copy()
    for k, c in cl_cols.items():
        cells[k] = a.obs[c].astype(str)
    cells.index.name = 'cell'; cells.to_csv(OUT / 'cells.csv')
    dbl.index.name = 'cell'; dbl.to_csv(OUT / 'doublets_all.csv')
    # scTidy >= v0.1.0 names marker columns p_value/avg_log2_fc/adjusted_p_value; export with the Seurat
    # column names used by the R side and by the frozen evidence files (values unchanged).
    mk = mk.rename(columns={'p_value': 'p_val', 'avg_log2_fc': 'avg_log2FC', 'adjusted_p_value': 'p_val_adj'})
    mk.to_csv(OUT / 'markers_res0.5.csv', index=False)
    tm['write_outputs'] = time.time() - t
    import threadpoolctl
    fp_end = sctidy_fingerprint()
    json.dump(dict(route='scaling 3b (d1_full_py v2 options, mouse ^mt-, scTidy UMAP)', seed=SEED, data_dir=str(D),
                   dbr=DBR, scdblfinder_rate=dbr_record,
                   input_cells=len(input_cells), input_features=len(input_features), n_mito_genes=len(mito_genes),
                   cells_retained=int(a.n_obs), doublets_called=int((dbl['scDblFinder_class'] == 'doublet').sum()),
                   startup_s=round(t_ready - LAUNCH, 2), seconds={k: round(v, 2) for k, v in tm.items()},
                   peak_rss_gib_after_stage=peak, peak_rss_gib_after_markers=round(peak_compute, 3),
                   peak_rss_gib=round(rss_gib(), 3), threadpools=threadpoolctl.threadpool_info(),
                   fmm_parallelism=fmm.PARALLELISM,
                   sctidy_module_sha256_16=fp_start, sctidy_modules_unchanged_during_run=fp_start == fp_end,
                   versions=dict(python=sys.version.split()[0], scanpy=scanpy.__version__, anndata=ad.__version__,
                                 numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__,
                                 xgboost=xgboost.__version__, umap=umap.__version__, numba=numba.__version__,
                                 pynndescent=pynndescent.__version__)),
              open(OUT / 'py_session.json', 'x'), indent=1, default=str)
    print('Py done seed', SEED, a.n_obs, 'cells')


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
