"""Scanpy baseline for the Section 3.4 comparison: the same input, read with the same reader,
restricted to the cells the scTidy run analysed, through the steps Scanpy itself provides,
single-threaded, one seed per process.

usage: python -I -B scanpy_route.py d1|d2 DATA_DIR OUT_DIR SEED CELLS_CSV
(repository copy; the measurements in Section 3.4 were taken with this script)

d1 = PBMC3k (single sample), d2 = ifnb (two conditions, Harmony).
CELLS_CSV is the `cells.csv` written by a scTidy benchmark run (d1_full_py.py /
d2_full_py_v2.py); only its `cell` column is used, so the Scanpy route runs on exactly the cells
that remain after scTidy's doublet removal. The Section 3.4 measurements passed the file of the
scTidy run at seed 1 to all five Scanpy seeds, so every Scanpy seed analyses the same cells.

Stage boundaries follow the scTidy benchmark: normalize_hvg_scale (normalisation, variable genes,
mitochondrial regression and scaling), pca (on the scaled matrix, ARPACK, 50 components),
harmony (d2 only), clustering (Gaussian-kernel kNN on 30 components followed by Leiden at nine
resolutions) and markers (Wilcoxon rank-sum at resolution 0.5). Doublet detection has no Scanpy
counterpart and is not timed. The variable genes use Scanpy's own flavour and, for ifnb, Scanpy's
batch consensus rule, which differs from the Seurat rule scTidy uses (Section 3.3).
"""
import sys, json, time, resource, importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
import anndata as ad

REPO = Path(__file__).resolve().parents[3]


def load_reader(dataset):
    path = {'d1': REPO / 'benchmarks/e2e/d1_pbmc3k/d1_full_py.py',
            'd2': REPO / 'benchmarks/e2e/d2_ifnb/d2_full_py_v2.py'}[dataset]
    spec = importlib.util.spec_from_file_location('bench_reader', path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod.read_input


def main(dataset, D, OUT, SEED, CELLS):
    import scanpy as sc
    RES = [round(0.1 * i, 1) for i in range(1, 10)]
    read_input = load_reader(dataset)
    OUT.mkdir(parents=True, exist_ok=False)
    tm = {}; t0 = t = time.time()

    a = read_input(D)
    keep = pd.read_csv(CELLS, usecols=['cell'])['cell'].astype(str)
    a = a[keep.to_numpy()].copy()
    tm['read'] = time.time() - t

    # QC metrics: mitochondrial percentage from counts (the scTidy route computes them in step 3).
    t = time.time()
    mt = a.var_names.str.startswith('MT-')
    a.obs['pct_mt'] = np.asarray(a.layers['counts'][:, mt].sum(1)).ravel() / \
        np.maximum(np.asarray(a.layers['counts'].sum(1)).ravel(), 1) * 100
    tm['qc_metrics'] = time.time() - t

    # Normalisation, variable genes and scaling (one stage, as in the scTidy benchmark).
    t = time.time()
    a.X = a.layers['counts'].copy()
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    a.layers['lognorm'] = a.X.copy()
    if dataset == 'd2':
        sc.pp.highly_variable_genes(a, flavor='seurat_v3', n_top_genes=2000, layer='counts', batch_key='sample')
    else:
        sc.pp.highly_variable_genes(a, flavor='seurat_v3', n_top_genes=2000, layer='counts')
    sub = a[:, a.var['highly_variable'].to_numpy()].copy()
    sc.pp.regress_out(sub, ['pct_mt'])
    sc.pp.scale(sub, max_value=10)
    tm['normalize_hvg_scale'] = time.time() - t

    # PCA on the scaled matrix, as the scTidy route does (run_pca(source='layer:scaled')).
    t = time.time()
    sc.pp.pca(sub, n_comps=50, svd_solver='arpack', random_state=SEED)
    a.obsm['X_pca'] = sub.obsm['X_pca']
    tm['pca'] = time.time() - t

    basis = 'X_pca'
    if dataset == 'd2':
        t = time.time()
        sc.external.pp.harmony_integrate(a, key='sample', basis='X_pca', adjusted_basis='X_harmony',
                                         random_state=SEED, lamb=1.0, max_iter_kmeans=20,
                                         epsilon_cluster=1e-5, epsilon_harmony=0.01)
        tm['harmony'] = time.time() - t
        basis = 'X_harmony'

    # Gaussian-kernel kNN on 30 components (exact search) and Leiden at the nine resolutions of the
    # scTidy route. Exact kNN avoids scanpy 1.11.3's sparse-kNN path, which fails on scipy 1.18 for
    # large inputs. The neighbour search (Annoy in scTidy's Seurat route) and the modularity algorithm
    # (Louvain in the 'seurat_default' workflow) differ, so the clustering stage is a route-level comparison.
    t = time.time()
    sc.pp.neighbors(a, n_neighbors=20, n_pcs=30, use_rep=basis, random_state=SEED,
                    transformer='sklearn', method='gauss')
    for r in RES:
        sc.tl.leiden(a, resolution=r, key_added=f'res_{r}', random_state=SEED, n_iterations=-1)
    tm['clustering'] = time.time() - t

    t = time.time()
    sc.tl.rank_genes_groups(a, groupby='res_0.5', method='wilcoxon', key_added='rgg', use_raw=False)
    tm['markers'] = time.time() - t
    tm['total_after_imports'] = time.time() - t0

    peak_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2
    import sklearn, scipy, numba
    json.dump(dict(route=f'Scanpy baseline {dataset}', seed=SEED, cells=a.n_obs, genes=a.n_vars,
                   cell_source=str(CELLS), seconds={k: round(v, 2) for k, v in tm.items()},
                   peak_rss_gb=round(peak_gb, 3),
                   versions=dict(python=sys.version.split()[0], scanpy=sc.__version__,
                                 anndata=ad.__version__, numpy=np.__version__, scipy=scipy.__version__,
                                 sklearn=sklearn.__version__, numba=numba.__version__)),
              open(OUT / 'scanpy_session.json', 'x'), indent=1)
    print(dataset, 'seed', SEED, a.n_obs, 'cells', round(tm['total_after_imports'], 1), 's', round(peak_gb, 2), 'GiB')


if __name__ == '__main__':
    if len(sys.argv) != 6:
        print(__doc__); sys.exit(2)
    main(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]), Path(sys.argv[5]))
