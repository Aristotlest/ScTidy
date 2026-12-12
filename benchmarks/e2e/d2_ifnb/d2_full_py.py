# SPDX-License-Identifier: GPL-3.0-or-later
"""D2 full route v1, scTidy side: the Python counterpart of d2_full_r.R, one seed per call.

v1 combines the per-sample feature selections by the Scanpy rule (select_highly_variable(batch_combine='scanpy'),
the consensus of Scanpy's highly_variable_genes(batch_key=...)); d2_full_py_v2.py uses the Seurat rule. Every other
step and argument is that of d2_full_py_v2.py. scTidy 0.5.0 API: set_workflow('seurat_default') once, so every
routed call takes the Seurat route with Seurat's defaults (Annoy SNN graph, Louvain), and Harmony runs with
backend='harmony_r', as run_samples_integration does. The first v1 run (results in d2_full/) used harmonypy, the
exact-kNN graph and the scTidy code of that time.

usage: python -I -B d2_full_py.py DATA_DIR OUT_DIR SEED R_RUN_DIR
Input construction matches d2_full_r.R (demuxlet singlets; Seurat CreateSeuratObject filter
min.features=200 then min.cells=3); the resulting cell/feature sets are asserted equal to the R
run's input_*.txt (R_RUN_DIR, any seed). Then, per the user's workflow:
scDblFinder port per sample (n_components=50, min_cells=100) -> remove doublets -> pct_mt (^MT-)
-> LogNormalize (1e4) -> vst HVG 2000 per sample + Scanpy-rule consensus (batch_column=sample)
-> Seurat ScaleData regressing pct_mt (scale.max 10) -> PCA 50 -> R harmony port with the Seurat
HarmonyIntegration settings (lambda 1, max.iter.cluster 20, epsilon.cluster 1e-5, epsilon.harmony 0.01)
-> Seurat SNN (harmony dims 1:30, k=20, Annoy kNN) -> Louvain 0.1-0.9 -> FindAllMarkers port at 0.5
with find_all_cluster_markers.R defaults. Variant, as R's nn.method = 'rann' run: exact-kNN SNN graph
(nn_method='rann') and Louvain on the same Harmony embedding (columns rann_res_*; timed as
'clustering_rann', which total_after_imports excludes).
sha256 of every sctidy/*.py file and the git state are recorded before and after the run.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repository checkout (sctidy is not installed); -I drops PYTHONPATH
import gzip, hashlib, json, resource, time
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


REPO = Path(__file__).resolve().parents[3]


def sctidy_fingerprint():
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:16] for p in sorted((REPO / 'sctidy').glob('*.py'))}


def git_state():
    import subprocess
    run = lambda *a: subprocess.run(['git', '-C', str(REPO), *a], capture_output=True, text=True).stdout.strip()
    return dict(commit=run('rev-parse', 'HEAD'), dirty_sctidy=bool(run('status', '--porcelain', '--', 'sctidy')))


def main(D, OUT, SEED, RDIR):
    fp_start, git = sctidy_fingerprint(), git_state()
    from sctidy.workflows.samples_workflow import set_workflow
    from sctidy.qc.doublets import run_scdblfinder, remove_doublets
    from sctidy.qc.metrics import add_qc_metrics
    from sctidy.pp.scanpy_workflow import normalize_log1p, select_highly_variable, scale_data
    from sctidy.pp.dimensionality import run_pca
    from sctidy.integration.harmony import run_harmony
    from sctidy.pp.dimensionality import build_neighbors
    from sctidy.clustering.graph_clusters import find_clusters
    from sctidy.annotation.markers import find_all_markers
    OUT.mkdir(parents=True, exist_ok=False)
    tm = {}; t0 = t = time.time()
    a = read_input(D)
    a = set_workflow(a, 'seurat_default')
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
    a = normalize_log1p(a, source='layer:counts', target_sum=1e4, layer='lognorm')
    a = select_highly_variable(a, source='layer:counts', n_top_genes=2000, batch_column='sample',
                               batch_combine='scanpy')
    hvg_mask = a.var['highly_variable'].to_numpy()
    order = a.var.loc[hvg_mask].sort_values(['highly_variable_nbatches', 'highly_variable_rank'],
                                            ascending=[False, True]).index
    a = scale_data(a, source='layer:lognorm', layer='scaled', vars_to_regress=['pct_mt'],
                   max_value=10, mask_var='highly_variable', allow_dense=True, max_dense_bytes=8_000_000_000)
    tm['normalize_hvg_scale'] = time.time() - t
    t = time.time()
    a = run_pca(a, source='layer:scaled', n_comps=50, mask_var='highly_variable', key_added='pca', random_seed=SEED)
    tm['pca'] = time.time() - t
    t = time.time()
    a = run_harmony(a, batch_column='sample', reduction='pca', key_added='X_harmony', random_seed=SEED,
                    lamb=1.0, max_iter_kmeans=20, epsilon_cluster=1e-5, epsilon_harmony=0.01, backend='harmony_r')
    tm['harmony'] = time.time() - t
    t = time.time()
    a = build_neighbors(a, reduction='harmony', dims=30, n_neighbors=20)
    a = find_clusters(a, resolutions=RES, random_seed=SEED)
    tm['clustering'] = time.time() - t
    t = time.time()
    a = build_neighbors(a, reduction='harmony', dims=30, n_neighbors=20, nn_method='rann', key_added='rann_snn')
    a = find_clusters(a, graph_key='rann_snn', cluster_prefix='rann', resolutions=RES, random_seed=SEED)
    tm['clustering_rann'] = time.time() - t
    cl_cols = {f'res_{r}': f'seurat_louvain_res_{str(r).replace(".", "_")}' for r in RES}
    t = time.time()
    mk = find_all_markers(a, source='layer:lognorm', groupby=cl_cols['res_0.5'], logfc_threshold=0.1, min_pct=0.1,
                          only_pos=True, max_cells_per_ident=2000, random_seed=42)
    tm['markers'] = time.time() - t
    tm['total_after_imports'] = time.time() - t0 - tm['clustering_rann']  # the route without the rann variant

    hvg = [g for g in order]
    (OUT / 'hvg.txt').write_text('\n'.join(hvg) + '\n')
    a.var.loc[:, [c for c in a.var.columns if c.startswith(('highly_variable', 'variances', 'means'))]].to_csv(OUT / 'hvf.csv')
    pcs = [f'PC_{i}' for i in range(1, 51)]
    pd.DataFrame(a.obsm['X_pca'], index=a.obs_names, columns=pcs).to_csv(OUT / 'pca.csv')
    pd.DataFrame(a.obsm['X_harmony'], index=a.obs_names, columns=[f'harmony_{i}' for i in range(1, 51)]).to_csv(OUT / 'harmony.csv')
    cells = a.obs[['sample', 'stim', 'cell_type', 'pct_mt', 'scDblFinder_score']].copy()
    for k, c in cl_cols.items():
        cells[k] = a.obs[c].astype(str)
    for k, c in cl_cols.items():
        cells['rann_' + k] = a.obs['rann_' + c].astype(str)
    cells.index.name = 'cell'; cells.to_csv(OUT / 'cells.csv')
    dbl.index.name = 'cell'; dbl.to_csv(OUT / 'doublets_all.csv')
    # scTidy >= v0.1.0 names marker columns p_value/avg_log2_fc/adjusted_p_value; export with the Seurat
    # column names used by the R side and by the frozen evidence files (values unchanged).
    mk = mk.rename(columns={'p_value': 'p_val', 'avg_log2_fc': 'avg_log2FC', 'adjusted_p_value': 'p_val_adj'})
    mk.to_csv(OUT / 'markers_res0.5.csv', index=False)
    peak_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2
    import sctidy, scanpy
    fp_end = sctidy_fingerprint()
    json.dump(dict(route="v1, scTidy 0.5.0, workflow 'seurat_default', batch_combine='scanpy', Harmony backend harmony_r",
                   seed=SEED, sctidy_version=sctidy.__version__, git=git, git_end=git_state(),
                   workflow=a.uns['sctidy']['defaults']['workflow'], input_check=input_check, cells_retained=int(a.n_obs),
                   doublets_called=int((dbl['scDblFinder_class'] == 'doublet').sum()),
                   seconds={k: round(v, 2) for k, v in tm.items()}, peak_rss_gb=round(peak_gb, 3),
                   sctidy_module_sha256_16=fp_start, sctidy_modules_unchanged_during_run=fp_start == fp_end,
                   versions=dict(python=sys.version.split()[0], scanpy=scanpy.__version__,
                                 anndata=ad.__version__, numpy=np.__version__)),
              open(OUT / 'py_session.json', 'x'), indent=1)
    print('Py done seed', SEED, a.n_obs, 'cells')


if __name__ == '__main__':
    if sys.argv[1:2] in (['-h'], ['--help']) or len(sys.argv) - 1 != 4:  # usage guard (repository copy)
        print(__doc__)
        sys.exit(0 if sys.argv[1:2] in (['-h'], ['--help']) else 2)
    main(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4]))
