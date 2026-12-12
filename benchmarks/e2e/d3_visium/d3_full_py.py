# SPDX-License-Identifier: GPL-3.0-or-later
"""D3 full route, scTidy side (Visium anterior1: SCT + PCA + SNN/Louvain + RCTD doublet). One seed per call.

usage: python -I -B d3_full_py.py VIS_DIR REF_DIR OUT_DIR SEED [--full-diag]
Mirrors d3_full_r.R with public scTidy functions:
  spatial_io.read_visium (all filtered-matrix spots; barcodes = original 10x barcodes; feature names = Seurat
    Read10X_h5(use.names = TRUE) names: make.unique(features/name), '_' -> '-');
  sc_sctransform.run_sctransform(source = 'layer:counts', library_column = 'library_id') with all defaults
    (Seurat 6.0.1 SCTransform(vst.flavor = 'v2'));
  scTidy 0.5.0 API: set_workflow('seurat_default') on the object holding the SCT scale.data, so the routed calls
  take the Seurat route with Seurat's defaults;
  dimensionality.run_pca(n_comps = 50, random_seed = SEED) on the SCT scale.data (variable features), as RunPCA(assay='SCT');
  dimensionality.build_neighbors(reduction = 'pca', dims = 30, n_neighbors = 20; Annoy kNN) + find_clusters(0.1-0.9, SEED;
    Louvain); variant, as R's nn.method = 'rann' run: exact-kNN SNN graph (nn_method='rann') and Louvain on the same
    PCA (columns rann_res_*; timed as 'clustering_rann', which total_after_imports excludes);
  spatial_deconvolution.run_rctd(mode = 'doublet', random_seed = SEED; other values = run_rctd.R / create.RCTD defaults)
    with the d3_build_reference.py reference (cell_subclass).
--full-diag additionally runs run_rctd(mode = 'full') (report-only diagnostic for R's doublet-mode 'weights', which hold
the initial full fit); its time is recorded separately and the route's peak RSS is taken before it.
A ValueError raised by run_rctd is recorded (rctd_status in py_session.json) without any workaround.
sha256 of every imported scTidy module is recorded before and after the run.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repository checkout (sctidy is not installed); -I drops PYTHONPATH
import hashlib, json, resource, time
from pathlib import Path
import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

RES = [round(0.1 * i, 1) for i in range(1, 10)]
H5 = 'V1_Mouse_Brain_Sagittal_Anterior_filtered_feature_bc_matrix.h5'


def r_make_unique(names, sep='.'):
    """R base::make.unique."""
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


def sctidy_fingerprint():
    """sha256 of every .py/.npz file of the sctidy package (imported or not)."""
    root = Path(__file__).resolve().parents[3] / 'sctidy'
    return {str(f.relative_to(root)): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted(root.rglob('*')) if f.suffix in ('.py', '.npz') and '__pycache__' not in f.parts}


def imported_sctidy_modules():
    root = Path(__file__).resolve().parents[3] / 'sctidy'
    return sorted(str(Path(m.__file__).relative_to(root)) for k, m in list(sys.modules.items())
                  if k.startswith('sctidy') and getattr(m, '__file__', None))


def git_state():
    import subprocess
    repo = Path(__file__).resolve().parents[3]
    run = lambda *a: subprocess.run(['git', '-C', str(repo), *a], capture_output=True, text=True).stdout.strip()
    return dict(commit=run('rev-parse', 'HEAD'), dirty_sctidy=bool(run('status', '--porcelain', '--', 'sctidy')))


def read_spatial(V):
    from sctidy.io.spatial_io import read_visium
    a = read_visium(V / 'extracted', sample_id='anterior1', matrix_file=V / H5,
                    positions_file=V / 'extracted/spatial/tissue_positions_list.csv')
    with h5py.File(V / H5, 'r') as f:
        ids = [v.decode() for v in f['matrix/features/id'][()]]
        names = [v.decode() for v in f['matrix/features/name'][()]]
        bc = [v.decode() for v in f['matrix/barcodes'][()]]
    seurat_names = [g.replace('_', '-') for g in r_make_unique(names)]
    # scTidy >= 0.5.0 names features as Seurat Read10X_h5(use.names = TRUE) does and keeps the IDs in gene_ids
    assert list(a.var['gene_ids'].astype(str)) == ids and list(a.var_names) == seurat_names
    assert list(a.obs['original_barcode']) == bc
    a.obs_names = pd.Index(bc)
    return a


def read_reference(R):
    with h5py.File(R / 'reference.h5', 'r') as f:
        x = sp.csc_matrix((f['data'][()], f['indices'][()], f['indptr'][()]), shape=tuple(f['shape'][()]))
        genes = [v.decode() for v in f['genes'][()]]; cells = [v.decode() for v in f['cells'][()]]
    lab = pd.read_csv(R / 'reference_labels.csv', dtype=str, keep_default_na=False)
    assert list(lab.sample_name) == cells
    obs = lab.set_index('sample_name')[['cell_subclass', 'cell_class', 'dissected_region']]
    return ad.AnnData(x.T.tocsr(), obs=obs, var=pd.DataFrame(index=genes))


def main(V, REF, OUT, SEED, full_diag):
    fp_start, git = sctidy_fingerprint(), git_state()
    import sctidy
    from sctidy.workflows.samples_workflow import set_workflow
    from sctidy.pp.sctransform import run_sctransform
    from sctidy.pp.dimensionality import run_pca
    from sctidy.pp.dimensionality import build_neighbors
    from sctidy.clustering.graph_clusters import find_clusters
    from sctidy.spatial.deconvolution import run_rctd
    OUT.mkdir(parents=True, exist_ok=False)
    tm = {}; t0 = t = time.time()
    a = read_spatial(V)
    (OUT / 'input_features.txt').write_text('\n'.join(a.var_names) + '\n')
    (OUT / 'input_spots.txt').write_text('\n'.join(a.obs_names) + '\n')
    tm['read'] = time.time() - t

    t = time.time()
    s = run_sctransform(a, source='layer:counts', library_column='library_id')
    tm['sctransform'] = time.time() - t
    rec = s.uns['sctidy']['sctransform']['sct']
    sv = s.var.loc[:, [c for c in s.var.columns if c.startswith('sct_')]]
    sv.to_csv(OUT / 'sct_var.csv', float_format='%.17g')
    (OUT / 'sct_vf.txt').write_text('\n'.join(rec['variable_features']) + '\n')
    (OUT / 'sct_scale_genes.txt').write_text('\n'.join(rec['scale_data_features']) + '\n')
    (OUT / 'sct_cells_step1.txt').write_text('\n'.join(rec['rng']['sampled_cells']) + '\n')
    (OUT / 'sct_genes_step1.txt').write_text('\n'.join(rec['rng']['step1_genes']) + '\n')
    scale = np.ascontiguousarray(s.obsm['sct_scale_data'])
    scale.tofile(OUT / 'sct_scale.bin')  # cells x features, C order, float64
    if SEED == 1:
        sp.save_npz(OUT / 'sct_counts.npz', s.layers['sct_counts'].tocsr())
    json.dump({k: v for k, v in rec.items() if k not in ('rng', 'variable_features', 'scale_data_features')} |
              {'rng_certificate': rec['rng']['certificate'], 'rng_cell_sampling': rec['rng']['cell_sampling'],
               'rng_gene_sampling': rec['rng']['gene_sampling']},
              open(OUT / 'sct_record.json', 'x'), indent=1, default=str)

    t = time.time()
    p = ad.AnnData(scale, obs=pd.DataFrame(index=s.obs_names), var=pd.DataFrame(index=rec['scale_data_features']))
    p = set_workflow(p, 'seurat_default')
    p = run_pca(p, source='X', n_comps=50, key_added='pca', random_seed=SEED)
    tm['pca'] = time.time() - t
    t = time.time()
    p = build_neighbors(p, reduction='pca', dims=30, n_neighbors=20)
    p = find_clusters(p, resolutions=RES, random_seed=SEED)
    tm['clustering'] = time.time() - t
    t = time.time()
    p = build_neighbors(p, reduction='pca', dims=30, n_neighbors=20, nn_method='rann', key_added='rann_snn')
    p = find_clusters(p, graph_key='rann_snn', cluster_prefix='rann', resolutions=RES, random_seed=SEED)
    tm['clustering_rann'] = time.time() - t
    workflow = p.uns['sctidy']['defaults']['workflow']
    pd.DataFrame(p.obsm['X_pca'], index=p.obs_names, columns=[f'PC_{i}' for i in range(1, 51)]).to_csv(OUT / 'pca.csv')
    spots = pd.DataFrame({'nCount_Spatial': np.asarray(a.layers['counts'].sum(axis=1)).ravel()}, index=a.obs_names)
    for r in RES:
        spots[f'res_{r}'] = p.obs[f'seurat_louvain_res_{str(r).replace(".", "_")}'].astype(str).to_numpy()
    for r in RES:
        spots[f'rann_res_{r}'] = p.obs[f'rann_seurat_louvain_res_{str(r).replace(".", "_")}'].astype(str).to_numpy()
    spots.index.name = 'spot'; spots.to_csv(OUT / 'spots.csv')
    rss_before_rctd = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2
    del scale, p

    t = time.time()
    ref = read_reference(REF)
    tm['reference_read'] = time.time() - t
    kw = dict(cell_type_column='cell_subclass', reference_source='X', spatial_source='layer:counts',
              coordinate_key='spatial', library_column='library_id', library='anterior1',
              units='full_resolution_pixel', random_seed=SEED)
    rctd_status = {}
    n_rctd = 0
    for mode in (('doublet', 'full') if full_diag else ('doublet',)):
        # A scTidy refusal is recorded as is (no data, gene or setting change); see RESULTS.md.
        t = time.time()
        try:
            res = run_rctd(ref, s, mode=mode, **kw)
        except ValueError as exc:
            tm['rctd' if mode == 'doublet' else 'rctd_full_diag'] = time.time() - t
            rctd_status[mode] = dict(status='raised', error_type=type(exc).__name__, message=str(exc))
            continue
        tm['rctd' if mode == 'doublet' else 'rctd_full_diag'] = time.time() - t
        rctd_status[mode] = dict(status='ok')
        if mode == 'doublet':
            peak_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2
            w = res['weights']; dg = res['diagnostics']; n_rctd = int(w.notna().all(axis=1).sum())
            w.index.name = 'spot'; w.to_csv(OUT / 'rctd_weights_doublet.csv', float_format='%.17g')
            scal = [c for c in dg.columns if not dg[c].map(lambda v: isinstance(v, (tuple, list))).any()]
            dg[scal].rename_axis('spot').to_csv(OUT / 'rctd_diagnostics.csv', float_format='%.17g')
            res['profiles'].to_csv(OUT / 'rctd_profiles.csv', float_format='%.17g')
            (OUT / 'rctd_gene_list_reg.txt').write_text('\n'.join(res['fit']['regression_genes']) + '\n')
            (OUT / 'rctd_gene_list_bulk.txt').write_text('\n'.join(res['profiles'].index) + '\n')
            json.dump(res['fit'], open(OUT / 'rctd_fit.json', 'x'), indent=1, default=str)
        else:
            res['weights'].rename_axis('spot').to_csv(OUT / 'rctd_weights_full.csv', float_format='%.17g')
            json.dump(res['fit'], open(OUT / 'rctd_full_fit.json', 'x'), indent=1, default=str)
    tm['total_after_imports'] = time.time() - t0 - tm['clustering_rann']  # the route without the rann variant
    if rctd_status['doublet']['status'] != 'ok':
        peak_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2
    import scanpy, sklearn, scipy
    fp_end = sctidy_fingerprint()
    json.dump(dict(route="D3 scTidy 0.5.0 (read_visium -> run_sctransform -> workflow 'seurat_default': run_pca -> "
                         "SNN/Louvain -> run_rctd doublet)",
                   seed=SEED, sctidy_version=sctidy.__version__, git=git, git_end=git_state(), workflow=workflow, rctd_status=rctd_status, spots=int(a.n_obs), features=int(a.n_vars), reference_cells=int(ref.n_obs),
                   seconds={k: round(v, 2) for k, v in tm.items()}, peak_rss_gb=round(peak_gb, 3),
                   peak_rss_gb_before_rctd=round(rss_before_rctd, 3),
                   peak_rss_gb_end=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2, 3),
                   sctidy_module_sha256_start=fp_start, sctidy_module_sha256_end=fp_end,
                   sctidy_modules_unchanged_during_run=fp_start == fp_end, sctidy_imported_modules=imported_sctidy_modules(),
                   versions=dict(python=sys.version.split()[0], scanpy=scanpy.__version__, anndata=ad.__version__,
                                 numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__,
                                 pandas=pd.__version__, h5py=h5py.__version__)),
              open(OUT / 'py_session.json', 'x'), indent=1)
    print('Py done seed', SEED, a.n_obs, 'spots;', n_rctd, 'RCTD spots;', json.dumps(rctd_status))


if __name__ == '__main__':
    if sys.argv[1:2] in (['-h'], ['--help']) or not 4 <= len(sys.argv) - 1 <= 5:  # usage guard (repository copy)
        print(__doc__)
        sys.exit(0 if sys.argv[1:2] in (['-h'], ['--help']) else 2)
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]), '--full-diag' in sys.argv[5:])
