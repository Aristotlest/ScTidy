# SPDX-License-Identifier: GPL-3.0-or-later
"""D3 Stage A (criterion A: deterministic stages) and conditional diagnostics, one R run vs one Py run.

usage: python -I -B d3_stageA.py R_RUN_DIR PY_RUN_DIR OUT_DIR
Fixed before results were read. Criterion A items (VALIDATION.md rows; D3_CONTRACT_v2: exact sets + SCT tolerances):
  A0 spot set/order and feature names after input (exact);
  A1 SCTransform, as tests/pp/test_sc_sctransform_r_oracle.py / VALIDATION.md "Seurat SCTransform facade" row:
     step-1 sampled cells and genes (exact sets), model genes (exact list), log_umi coef rtol 1e-12,
     intercept rtol 0.03, theta finite pattern exact + rtol 0.03, residual variance rtol 0.03,
     residual mean rtol 0.03 atol 1e-8, detection_rate / gmean / variance rtol 1e-15,
     VariableFeatures set AND order exact, scale.data feature list exact, scale.data rtol 0.03 atol 1e-6,
     corrected counts max abs <= 1 (only when both runs exported them: seed 1).
  Observed maxima are reported alongside each pass/fail.
Diagnostics (not criterion A):
  C2 SNN/Louvain port (workflow 'seurat_default') on R's PCA embedding: exact kNN vs R nn.method = 'rann' labels
     ('C2_snn_on_R_pca_vs_R_rann') and Annoy kNN (default) vs R's default labels ('C2_annoy_snn_on_R_pca_vs_R_main');
     all resolutions, identical labels expected;
  R1 RCTD deterministic intermediates: cell-type order, regression / bulk gene lists (exact), platform-corrected
     profiles (max abs / rel).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
import anndata as ad

RES = [round(0.1 * i, 1) for i in range(1, 10)]
RTOL = 0.03


def lines(p):
    return Path(p).read_text().split('\n')[:-1]


def rel_max(p, r):
    p, r = np.asarray(p, float), np.asarray(r, float)
    d = np.abs(p - r); m = np.abs(r)
    q = np.where(d == 0, 0.0, d / np.where(m > 0, m, np.inf))
    return float(np.max(q)) if q.size else 0.0


def allclose(p, r, rtol, atol=0.0):
    p, r = np.asarray(p, float), np.asarray(r, float)
    return bool(np.all(np.abs(p - r) <= atol + rtol * np.abs(r)))


def main(R, P, OUT):
    OUT.mkdir(parents=True, exist_ok=False)
    out = {}
    rf, pf = lines(R / 'input_features.txt'), lines(P / 'input_features.txt')
    rs, ps = lines(R / 'input_spots.txt'), lines(P / 'input_spots.txt')
    out['A0_input'] = dict(spots_equal=rs == ps, features_equal=rf == pf, n_spots=len(rs), n_features=len(rf),
                           n_feature_mismatch=int(sum(a != b for a, b in zip(rf, pf))) if len(rf) == len(pf) else None)

    # A1 SCTransform
    f = pd.read_csv(R / 'sct_features.csv', index_col=0, na_values=['NA'], keep_default_na=False, float_precision='round_trip')
    v = pd.read_csv(P / 'sct_var.csv', index_col=0, keep_default_na=False, na_values=['', 'NA', 'nan'], float_precision='round_trip')
    model = list(v.index[v['sct_modeled'].astype(str).eq('True')])
    a1 = dict(cells_step1_equal=sorted(lines(R / 'sct_cells_step1.txt')) == sorted(lines(P / 'sct_cells_step1.txt')),
              genes_step1_equal=sorted(lines(R / 'sct_genes_step1.txt')) == sorted(lines(P / 'sct_genes_step1.txt')),
              n_step1=[len(lines(P / 'sct_cells_step1.txt')), len(lines(P / 'sct_genes_step1.txt'))],
              model_genes_equal=model == list(f.index), n_model_genes=[len(model), len(f.index)])
    if a1['model_genes_equal']:
        vv = v.loc[f.index]
        rt, pt = f['theta'].to_numpy(float), vv['sct_theta'].to_numpy(float)
        fin = np.isfinite(rt)
        chk = {
            'log_umi': (vv['sct_log_umi'], f['log_umi'], 1e-12, 0.0),
            'intercept': (vv['sct_intercept'], f['(Intercept)'], RTOL, 0.0),
            'theta_finite': (pt[fin], rt[fin], RTOL, 0.0),
            'residual_variance': (vv['sct_residual_variance'], f['residual_variance'], RTOL, 0.0),
            'residual_mean': (vv['sct_residual_mean'], f['residual_mean'], RTOL, 1e-8),
            'detection_rate': (vv['sct_detection_rate'], f['detection_rate'], 1e-15, 0.0),
            'gmean': (vv['sct_gmean'], f['gmean'], 1e-15, 0.0),
            'variance': (vv['sct_variance'], f['variance'], 1e-15, 0.0)}
        a1['theta_inf_pattern_equal'] = bool(np.array_equal(np.isfinite(pt), fin))
        a1['n_theta_inf'] = [int((~np.isfinite(pt)).sum()), int((~fin).sum())]
        for k, (p_, r_, rt_, at_) in chk.items():
            p_, r_ = np.asarray(p_, float), np.asarray(r_, float)
            a1[k] = dict(rtol=rt_, atol=at_, passed=allclose(p_, r_, rt_, at_), max_rel=rel_max(p_, r_),
                         max_abs=float(np.max(np.abs(p_ - r_))))
    rvf, pvf = lines(R / 'sct_vf.txt'), lines(P / 'sct_vf.txt')
    a1['vf'] = dict(n=[len(pvf), len(rvf)], set_equal=set(pvf) == set(rvf), order_equal=pvf == rvf)
    rsg, psg = lines(R / 'sct_scale_genes.txt'), lines(P / 'sct_scale_genes.txt')
    a1['scale_features_equal'] = rsg == psg
    n = len(rs)
    r_sd = np.fromfile(R / 'sct_scale.bin', dtype='<f8').reshape(len(rsg), n, order='F').T
    p_sd = np.fromfile(P / 'sct_scale.bin', dtype='<f8').reshape(n, len(psg))
    if a1['scale_features_equal']:
        d = np.abs(p_sd - r_sd)
        a1['scale_data'] = dict(rtol=RTOL, atol=1e-6, passed=allclose(p_sd, r_sd, RTOL, 1e-6), max_abs=float(d.max()),
                                p99_abs=float(np.quantile(d, .99)), shape=list(r_sd.shape))
    if (R / 'sct_counts.csv').exists() and (P / 'sct_counts.npz').exists():
        tc = pd.read_csv(R / 'sct_counts.csv')
        rg = lines(R / 'sct_counts_genes.txt')
        rc = sp.csc_matrix((tc['x'].to_numpy(float), (tc['j'].to_numpy() - 1, tc['i'].to_numpy() - 1)), shape=(n, len(rg)))
        pc = sp.load_npz(P / 'sct_counts.npz').tocsc()
        pos = pd.Index(pf).get_indexer(rg)
        diff = abs(pc[:, pos] - rc)
        a1['corrected_counts'] = dict(atol=1, passed=bool((diff.max() if diff.nnz else 0) <= 1), max_abs=float(diff.max()) if diff.nnz else 0.0,
                                      n_mismatch=int((diff > 0).sum()), n_entries=int(n * len(rg)),
                                      genes_equal_model=rg == model)
    a1_items = ['cells_step1_equal', 'genes_step1_equal', 'model_genes_equal', 'theta_inf_pattern_equal', 'scale_features_equal']
    passed = all(a1.get(k, False) for k in a1_items) and a1['vf']['set_equal'] and a1['vf']['order_equal'] and \
        all(a1[k]['passed'] for k in ('log_umi', 'intercept', 'theta_finite', 'residual_variance', 'residual_mean',
                                      'detection_rate', 'gmean', 'variance', 'scale_data')) and \
        a1.get('corrected_counts', {}).get('passed', True)
    a1['passed'] = bool(passed)
    out['A1_sctransform'] = a1
    out['criterion_A_passed'] = bool(out['A0_input']['spots_equal'] and out['A0_input']['features_equal'] and passed)
    out['scale_sha256'] = dict(R=hashlib.sha256((R / 'sct_scale.bin').read_bytes()).hexdigest()[:16],
                               Py=hashlib.sha256((P / 'sct_scale.bin').read_bytes()).hexdigest()[:16])

    # C2: SNN/Louvain port on R's PCA vs R rann clusters
    from sctidy.pp.dimensionality import build_neighbors
    from sctidy.clustering.graph_clusters import find_clusters
    seed = int([l for l in lines(R / 'r_session.txt') if l.startswith('seed ')][0].split()[1])
    pca = pd.read_csv(R / 'pca.csv', index_col=0, float_precision='round_trip')
    rsp = pd.read_csv(R / 'spots.csv', index_col='spot')
    g = ad.AnnData(np.zeros((len(pca), 1)), obs=pd.DataFrame(index=pca.index))
    g.obsm['X_pca'] = pca.to_numpy()
    from sctidy.workflows.samples_workflow import set_workflow
    g = set_workflow(g, 'seurat_default')
    for key, nn, rpre in (('C2_snn_on_R_pca_vs_R_rann', 'rann', 'rann_snn_res.'),
                          ('C2_annoy_snn_on_R_pca_vs_R_main', 'annoy', 'SCT_snn_res.')):
        k = build_neighbors(g, reduction='pca', dims=30, n_neighbors=20, nn_method=nn)
        k = find_clusters(k, resolutions=RES, random_seed=seed)
        c2 = {}
        for r in RES:
            x = k.obs[f'seurat_louvain_res_{str(r).replace(".", "_")}'].astype(str).to_numpy()
            y = rsp.loc[pca.index, f'{rpre}{r}'].astype(str).to_numpy()
            c2[str(r)] = dict(labels_identical=bool((x == y).all()), n_diff=int((x != y).sum()))
        out[key] = c2

    # R1: RCTD deterministic intermediates
    rtypes = lines(R / 'rctd_cell_types.txt')
    if not (P / 'rctd_weights_doublet.csv').exists():
        st = json.loads((P / 'py_session.json').read_text()).get('rctd_status')
        out['R1_rctd_intermediates'] = dict(py_rctd='missing', py_rctd_status=st, n_types_R=len(rtypes),
                                            n_reg_genes_R=len(lines(R / 'rctd_gene_list_reg.txt')),
                                            n_bulk_genes_R=len(lines(R / 'rctd_gene_list_bulk.txt')))
        with open(OUT / 'stageA.json', 'x') as fh:
            json.dump(out, fh, indent=1)
        print(json.dumps(out, indent=1))
        return
    pw = pd.read_csv(P / 'rctd_weights_doublet.csv', index_col='spot', nrows=1)
    rreg, preg = lines(R / 'rctd_gene_list_reg.txt'), lines(P / 'rctd_gene_list_reg.txt')
    rbulk, pbulk = lines(R / 'rctd_gene_list_bulk.txt'), lines(P / 'rctd_gene_list_bulk.txt')
    rp = pd.read_csv(R / 'rctd_profiles_renorm.csv', index_col=0, float_precision='round_trip')
    pp = pd.read_csv(P / 'rctd_profiles.csv', index_col=0, float_precision='round_trip')
    r1 = dict(cell_types_equal=rtypes == list(pw.columns), n_types=len(rtypes),
              reg_genes=dict(n=[len(preg), len(rreg)], set_equal=set(preg) == set(rreg), order_equal=preg == rreg),
              bulk_genes=dict(n=[len(pbulk), len(rbulk)], set_equal=set(pbulk) == set(rbulk), order_equal=pbulk == rbulk))
    common = rp.index.intersection(pp.index)
    if len(common) and r1['cell_types_equal']:
        a_, b_ = pp.loc[common, rtypes].to_numpy(), rp.loc[common, rtypes].to_numpy()
        r1['profiles_renorm'] = dict(n_genes=int(len(common)), max_abs=float(np.max(np.abs(a_ - b_))), max_rel=rel_max(a_, b_),
                                     note='platform-corrected profiles; depend on the bulk fit (SLSQP vs quadprog stopping)')
    out['R1_rctd_intermediates'] = r1
    with open(OUT / 'stageA.json', 'x') as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    if sys.argv[1:2] in (['-h'], ['--help']) or len(sys.argv) - 1 != 3:  # usage guard (repository copy)
        print(__doc__)
        sys.exit(0 if sys.argv[1:2] in (['-h'], ['--help']) else 2)
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
