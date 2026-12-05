"""Scanpy baseline for the Section 3.4 comparison: the same input, read with the same reader,
through the steps Scanpy itself provides, single-threaded, one seed per process.

usage: python -I -B scanpy_route.py d1|d2 DATA_DIR OUT_DIR SEED
(repository copy; the measurements in Section 3.4 were taken with this script)

d1 = PBMC3k (single sample), d2 = ifnb (two conditions, Harmony).
Stages mirror the ScTidy benchmark stages; doublet detection has no Scanpy equivalent and is
not timed here (the ScTidy scDblFinder stage is excluded from the shared-stage subtotal).
Markers use Scanpy's rank_genes_groups (wilcoxon), not the Seurat port.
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


def main(dataset, D, OUT, SEED):
    import scanpy as sc
    RES = [round(0.1 * i, 1) for i in range(1, 10)]
    read_input = load_reader(dataset)
    OUT.mkdir(parents=True, exist_ok=False)
    tm = {}; t0 = t = time.time()

    a = read_input(D)
    tm['read'] = time.time() - t

    # QC metrics: mitochondrial percentage from counts (the ScTidy route computes them in step 3).
    t = time.time()
    mt = a.var_names.str.startswith('MT-')
    a.obs['pct_mt'] = np.asarray(a.layers['counts'][:, mt].sum(1)).ravel() / \
        np.maximum(np.asarray(a.layers['counts'].sum(1)).ravel(), 1) * 100
    tm['qc_metrics'] = time.time() - t

    # Normalisation and variable genes (both datasets; ifnb uses one layer as the ScTidy route does).
    t = time.time()
    a.X = a.layers['counts'].copy()
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    a.layers['lognorm'] = a.X.copy()
    hvg = a[:, :].copy()
    sc.pp.highly_variable_genes(hvg, flavor='seurat_v3', n_top_genes=2000, layer='counts') \
        if 'counts' in hvg.layers else sc.pp.highly_variable_genes(hvg, flavor='seurat_v3', n_top_genes=2000)
    a.var['highly_variable'] = hvg.var['highly_variable'].to_numpy()
    a.var['highly_variable_rank'] = hvg.var['highly_variable_rank'].to_numpy()
    tm['normalize_hvg'] = time.time() - t

    # Scaling with mitochondrial regression, as ScaleData(vars.to.regress = 'pct_mt') does in the ScTidy route.
    t = time.time()
    sub = a[:, a.var['highly_variable'].to_numpy()].copy()
    sc.pp.regress_out(sub, ['pct_mt'])
    sc.pp.scale(sub, max_value=10)
    a.obsm['scaled_dense'] = sub.X
    tm['scale_regress'] = time.time() - t

    t = time.time()
    sc.pp.pca(a, n_comps=50, mask_var='highly_variable', svd_solver='arpack', random_state=SEED)
    tm['pca'] = time.time() - t

    basis = 'X_pca'
    if dataset == 'd2':
        t = time.time()
        sc.external.pp.harmony_integrate(a, key='sample', basis='X_pca', adjusted_basis='X_harmony',
                                         random_state=SEED, lamb=1.0, max_iter_kmeans=20,
                                         epsilon_cluster=1e-5, epsilon_harmony=0.01)
        tm['harmony'] = time.time() - t
        basis = 'X_harmony'

    t = time.time()
    # Exact kNN (sklearn) and the Gaussian kernel: matches the exact neighbour search ScTidy uses
    # and avoids scanpy 1.11.3's sparse-kNN path, which fails on scipy 1.18 for large inputs.
    sc.pp.neighbors(a, n_neighbors=20, n_pcs=30, use_rep=basis, random_state=SEED,
                    transformer='sklearn', method='gauss')
    for r in RES:
        sc.tl.leiden(a, resolution=r, key_added=f'res_{r}', n_iterations=2, random_state=SEED)
    tm['clustering'] = time.time() - t

    t = time.time()
    sc.tl.rank_genes_groups(a, groupby='res_0.5', method='wilcoxon', key_added='rgg')
    tm['markers'] = time.time() - t
    tm['total_after_imports'] = time.time() - t0

    peak_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2
    import sklearn, scipy, numba
    json.dump(dict(route=f'Scanpy baseline {dataset}', seed=SEED, cells=a.n_obs, genes=a.n_vars,
                   seconds={k: round(v, 2) for k, v in tm.items()}, peak_rss_gb=round(peak_gb, 3),
                   versions=dict(python=sys.version.split()[0], scanpy=sc.__version__,
                                 anndata=ad.__version__, numpy=np.__version__, scipy=scipy.__version__,
                                 sklearn=sklearn.__version__, numba=numba.__version__)),
              open(OUT / 'scanpy_session.json', 'x'), indent=1)
    print(dataset, 'seed', SEED, a.n_obs, 'cells', round(tm['total_after_imports'], 1), 's', round(peak_gb, 2), 'GiB')


if __name__ == '__main__':
    if len(sys.argv) != 5:
        print(__doc__); sys.exit(2)
    main(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]))
