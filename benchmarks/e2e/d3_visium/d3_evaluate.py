# SPDX-License-Identifier: GPL-3.0-or-later
"""D3 free-run evaluation against SCOPE v2 section 6 criteria (rules fixed before results were read).

usage: python -I -B d3_evaluate.py D3_DIR OUT_PREFIX
D3_DIR holds r_s{1..5}/ (d3_full_r.R), py_s{1..5}/ (d3_full_py.py) and stageA_s{1..5}/ (d3_stageA.py, R_s vs Py_s).
Writes OUT_PREFIX.json.

Criterion A: every stageA_s*/stageA.json has criterion_A_passed (input sets + SCT row of VALIDATION.md).
Criterion B (res 0.5 primary): R reference set = 15 labelings (R_main = user workflow: irlba PCA + Annoy kNN;
  R_rann = exact kNN on the same PCA; R_exactpca = prcomp PCA + user workflow; seeds 1-5). Median ARI(Py_i, R_main_j)
  over 25 pairs >= min pairwise ARI within the R reference set (105 pairs); if that min >= 0.99 the floor 0.90 applies.
  All spots are kept by both routes, so every pair uses the same spot set (intersection asserted to be complete).
Criterion D (RCTD, mode = 'doublet' as run_rctd.R default): the compared weights are the doublet-mode decomposition both
  routes return -- R weights_doublet (first_type/second_type weights) mapped onto all cell-type columns (zeros elsewhere)
  and scTidy run_rctd(mode='doublet')['weights'] (documented as upstream weights_doublet mapped onto type columns).
  For a pair of runs, stat = median over common fitted spots of the per-spot Pearson correlation across cell types.
  R reference = the 5 R seeds (RCTD input does not depend on the kNN/PCA variants). Pass if median stat over the
  25 (Py_i, R_j) pairs >= min stat over the 10 R pairs. If the R reference has no spread (all R runs' doublet weights
  identical), use instead the port tolerance: max abs weight difference over all (Py_i, R_j) pairs <= 8e-4.
Report-only: NMI, ARI vs all 15 R labelings, Py-within ARI, PCA subspace (mean canonical correlation, 30 PCs) and
  kNN overlap; RCTD dominant-type agreement (first_type and argmax of doublet weights), spot_class agreement,
  per-type mean weight differences, sigma per run; the full-fit weights (R doublet-mode `weights` = initial full fit
  vs scTidy run_rctd(mode='full')) with the same statistic; resources.
If scTidy run_rctd raised (recorded in py_session.json rctd_status), criterion D is reported as failed at the RCTD
  stage; the R reference spread is still reported.
"""
import sys
import itertools, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score as ari, normalized_mutual_info_score as nmi
from sklearn.neighbors import NearestNeighbors

RES = [round(0.1 * i, 1) for i in range(1, 10)]
SEEDS = range(1, 6)
ATOL_D = 8e-4


def summ(v):
    v = np.asarray(v, float)
    return dict(n=int(v.size), median=float(np.median(v)), min=float(v.min()), max=float(v.max()))


def cancor_mean(x, y, k=30):
    qx, _ = np.linalg.qr(x[:, :k] - x[:, :k].mean(0)); qy, _ = np.linalg.qr(y[:, :k] - y[:, :k].mean(0))
    return float(np.mean(np.clip(np.linalg.svd(qx.T @ qy, compute_uv=False), 0, 1)))


def knn_jaccard(x, y, k=20, dims=30):
    i1 = NearestNeighbors(n_neighbors=k).fit(x[:, :dims]).kneighbors(x[:, :dims], return_distance=False)
    i2 = NearestNeighbors(n_neighbors=k).fit(y[:, :dims]).kneighbors(y[:, :dims], return_distance=False)
    return float(np.mean([len(set(a) & set(b)) / len(set(a) | set(b)) for a, b in zip(i1, i2)]))


def rowwise_pearson(a, b):
    a = a - a.mean(1, keepdims=True); b = b - b.mean(1, keepdims=True)
    den = np.sqrt((a * a).sum(1) * (b * b).sum(1))
    with np.errstate(invalid='ignore', divide='ignore'):
        return (a * b).sum(1) / den


def load(D):
    runs, emb, rctd = {}, {}, {}
    types = None
    for s in SEEDS:
        r = pd.read_csv(D / f'r_s{s}' / 'spots.csv', index_col='spot')
        for tag, pre in (('R_main', 'SCT_snn_res.'), ('R_rann', 'rann_snn_res.'), ('R_exactpca', 'ex_snn_res.')):
            runs[f'{tag}_s{s}'] = r[[f'{pre}{x}' for x in RES]].set_axis([str(x) for x in RES], axis=1).astype(str)
        emb[f'Rpca_s{s}'] = pd.read_csv(D / f'r_s{s}' / 'pca.csv', index_col=0)
        emb[f'Rpcaexact_s{s}'] = pd.read_csv(D / f'r_s{s}' / 'pca_exact.csv', index_col=0)
        p = pd.read_csv(D / f'py_s{s}' / 'spots.csv', index_col='spot')
        runs[f'Py_s{s}'] = p[[f'res_{x}' for x in RES]].set_axis([str(x) for x in RES], axis=1).astype(str)
        emb[f'Pypca_s{s}'] = pd.read_csv(D / f'py_s{s}' / 'pca.csv', index_col=0)

        t = (D / f'r_s{s}' / 'rctd_cell_types.txt').read_text().split('\n')[:-1]
        types = t if types is None else types
        assert t == types
        rd = pd.read_csv(D / f'r_s{s}' / 'rctd_doublet.csv', index_col='spot', keep_default_na=False, float_precision='round_trip')
        wd = pd.DataFrame(0.0, index=rd.index, columns=types)
        for col, wcol in (('first_type', 'first_weight'), ('second_type', 'second_weight')):
            for i, (ty, wv) in enumerate(zip(rd[col], rd[wcol].astype(float))):
                wd.iat[i, types.index(ty)] += wv
        rf = pd.read_csv(D / f'r_s{s}' / 'rctd_weights_full.csv', index_col='spot', float_precision='round_trip')
        rf.columns = [c.strip() for c in rf.columns]
        sigma = float([l for l in (D / f'r_s{s}' / 'rctd_fit.txt').read_text().splitlines() if l.startswith('sigma ')][0].split()[1])
        rctd[f'R_s{s}'] = dict(doublet=wd, full=rf[types].astype(float), first=rd['first_type'], cls=rd['spot_class'], sigma=sigma)

        if not (D / f'py_s{s}' / 'rctd_weights_doublet.csv').exists():
            st = json.loads((D / f'py_s{s}' / 'py_session.json').read_text()).get('rctd_status')
            rctd[f'Py_s{s}'] = dict(doublet=None, full=None, first=None, cls=None, sigma=None, status=st)
            continue
        pw = pd.read_csv(D / f'py_s{s}' / 'rctd_weights_doublet.csv', index_col='spot', float_precision='round_trip')
        assert list(pw.columns) == types, (list(pw.columns), types)
        pdg = pd.read_csv(D / f'py_s{s}' / 'rctd_diagnostics.csv', index_col='spot', keep_default_na=False)
        fitted = pdg.index[pdg['status'].eq('fitted')]
        pf_path = D / f'py_s{s}' / 'rctd_weights_full.csv'
        pfull = pd.read_csv(pf_path, index_col='spot', float_precision='round_trip').loc[fitted, types] if pf_path.exists() else None
        fit = json.loads((D / f'py_s{s}' / 'rctd_fit.json').read_text())
        rctd[f'Py_s{s}'] = dict(doublet=pw.loc[fitted], full=pfull, first=pdg.loc[fitted, 'first_type'],
                                cls=pdg.loc[fitted, 'spot_class'], sigma=float(fit['sigma']))
    return runs, emb, rctd, types


def pair_scores(runs, a, b, res):
    common = runs[a].index.intersection(runs[b].index)
    assert len(common) == len(runs[a]) == len(runs[b])
    x, y = runs[a].loc[common, res], runs[b].loc[common, res]
    return ari(x, y), nmi(x, y)


def rctd_pair(rctd, a, b, kind):
    A, B = rctd[a][kind], rctd[b][kind]
    if A is None or B is None:
        return None
    common = A.index.intersection(B.index)
    x, y = A.loc[common].to_numpy(float), B.loc[common].to_numpy(float)
    r = rowwise_pearson(x, y)
    fa, fb = rctd[a]['first'].loc[common].astype(str), rctd[b]['first'].loc[common].astype(str)
    out = dict(n_common=int(len(common)), n_only_a=int(len(A.index.difference(B.index))), n_only_b=int(len(B.index.difference(A.index))),
               median_pearson=float(np.nanmedian(r)), n_nan=int(np.isnan(r).sum()), frac_pearson_lt_0p9=float(np.nanmean(r < 0.9)),
               max_abs=float(np.max(np.abs(x - y))),
               argmax_agree=float(np.mean(x.argmax(1) == y.argmax(1))),
               mean_weight_diff_by_type=dict(zip(A.columns, (x.mean(0) - y.mean(0)).tolist())))
    if kind == 'doublet':
        out['first_type_agree'] = float(np.mean(fa.to_numpy() == fb.to_numpy()))
        out['spot_class_agree'] = float(np.mean(rctd[a]['cls'].loc[common].astype(str).to_numpy() ==
                                                rctd[b]['cls'].loc[common].astype(str).to_numpy()))
    return out


def main(D, prefix):
    runs, emb, rctd, types = load(D)
    names = list(runs)
    rref = [n for n in names if n.startswith('R_')]
    rmain = [n for n in names if n.startswith('R_main')]
    py = [n for n in names if n.startswith('Py')]
    out = dict(resolution_primary=0.5, n_spots={n: int(len(runs[n])) for n in rmain + py},
               n_clusters={str(r): {n: int(runs[n][str(r)].nunique()) for n in names} for r in RES})
    sa = {}
    for s in SEEDS:
        j = json.loads((D / f'stageA_s{s}' / 'stageA.json').read_text())
        sa[f's{s}'] = j
    out['criterion_A_passed'] = all(j['criterion_A_passed'] for j in sa.values())
    out['stageA_summary'] = {k: dict(A=j['criterion_A_passed'], A0=j['A0_input'],
                                     sct={kk: (vv if not isinstance(vv, dict) else {x: vv[x] for x in vv if x in ('passed', 'max_rel', 'max_abs', 'set_equal', 'order_equal', 'n', 'n_mismatch')})
                                          for kk, vv in j['A1_sctransform'].items()},
                                     scale_sha256=j['scale_sha256'],
                                     C2_identical_all_res=all(v['labels_identical'] for v in j['C2_snn_on_R_pca_vs_R_rann'].values()),
                                     C2_annoy_identical_all_res=all(v['labels_identical'] for v in j['C2_annoy_snn_on_R_pca_vs_R_main'].values()) if 'C2_annoy_snn_on_R_pca_vs_R_main' in j else None,
                                     R1=j['R1_rctd_intermediates']) for k, j in sa.items()}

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
            criterion_B=dict(threshold=thr, R_reference_min=rref_min, floor_used=rref_min >= 0.99,
                             median_ari_Py_vs_R_main=med, passed=med >= thr))
    out['clustering'] = per_res
    out['criterion_B_primary'] = per_res['0.5']['criterion_B']

    def pairs_metric(fn, A, B, same=False):
        it = itertools.combinations(A, 2) if same else itertools.product(A, B)
        vals = []
        for a, b in it:
            c = emb[a].index.intersection(emb[b].index)
            vals.append(fn(emb[a].loc[c].to_numpy(), emb[b].loc[c].to_numpy()))
        return summ(vals)
    rp, pp_ = [f'Rpca_s{s}' for s in SEEDS], [f'Pypca_s{s}' for s in SEEDS]
    out['pca_cancor30'] = dict(R_within=pairs_metric(cancor_mean, rp, None, True), Py_vs_R=pairs_metric(cancor_mean, pp_, rp),
                               Py_within=pairs_metric(cancor_mean, pp_, None, True),
                               R_irlba_vs_R_exactpca_same_seed=summ([cancor_mean(emb[f'Rpca_s{s}'].to_numpy(), emb[f'Rpcaexact_s{s}'].to_numpy()) for s in SEEDS]))
    out['pca_knn_jaccard_k20_30d'] = dict(R_within=pairs_metric(knn_jaccard, rp, None, True), Py_vs_R=pairs_metric(knn_jaccard, pp_, rp),
                                          Py_within=pairs_metric(knn_jaccard, pp_, None, True),
                                          R_irlba_vs_R_exactpca_same_seed=summ([knn_jaccard(emb[f'Rpca_s{s}'].to_numpy(), emb[f'Rpcaexact_s{s}'].to_numpy()) for s in SEEDS]))

    rr_ = [f'R_s{s}' for s in SEEDS]; pr_ = [f'Py_s{s}' for s in SEEDS]
    rk = {}
    for kind in ('doublet', 'full'):
        RR = {f'{a}~{b}': rctd_pair(rctd, a, b, kind) for a, b in itertools.combinations(rr_, 2)}
        PR = {f'{a}~{b}': rctd_pair(rctd, a, b, kind) for a in pr_ for b in rr_}
        PP = {f'{a}~{b}': rctd_pair(rctd, a, b, kind) for a, b in itertools.combinations(pr_, 2)}
        if any(v is None for v in PR.values()):
            # scTidy run_rctd produced no weights (refusal recorded in py_session.json): D fails at the RCTD stage.
            keys = ('median_pearson', 'max_abs', 'argmax_agree', 'frac_pearson_lt_0p9') + (('first_type_agree', 'spot_class_agree') if kind == 'doublet' else ())
            rmin = min(v['median_pearson'] for v in RR.values())
            rk[kind] = dict(R_within={k: summ([v[k] for v in RR.values()]) for k in keys},
                            Py_status={p_: rctd[p_].get('status') for p_ in pr_ if rctd[p_][kind] is None},
                            criterion_D_rule_applied=dict(
                                rule='median Pearson(Py,R) >= R-reference min (or atol 8e-4 if R has no spread)',
                                R_reference_min_median_pearson=rmin,
                                R_reference_has_no_spread=all(v['max_abs'] == 0 for v in RR.values()),
                                passed=False, failing_stage='scTidy run_rctd produced no weights (raised)'),
                            pairs=dict(R_within=RR))
            continue
        agg = lambda d, k: summ([v[k] for v in d.values()])
        blk = dict(R_within={k: agg(RR, k) for k in ('median_pearson', 'max_abs', 'argmax_agree', 'frac_pearson_lt_0p9')},
                   Py_vs_R={k: agg(PR, k) for k in ('median_pearson', 'max_abs', 'argmax_agree', 'frac_pearson_lt_0p9')},
                   Py_within={k: agg(PP, k) for k in ('median_pearson', 'max_abs', 'argmax_agree', 'frac_pearson_lt_0p9')},
                   n_common=summ([v['n_common'] for v in PR.values()]),
                   n_only=dict(Py_vs_R=[(v['n_only_a'], v['n_only_b']) for v in PR.values()]))
        if kind == 'doublet':
            for k in ('first_type_agree', 'spot_class_agree'):
                blk['R_within'][k] = agg(RR, k); blk['Py_vs_R'][k] = agg(PR, k); blk['Py_within'][k] = agg(PP, k)
        mt = lambda d: {t: summ([v['mean_weight_diff_by_type'][t] for v in d.values()]) for t in types}
        blk['mean_weight_diff_by_type'] = dict(Py_minus_R=mt(PR), R_within=mt(RR))
        r_no_spread = all(v['max_abs'] == 0 for v in RR.values())
        rmin = min(v['median_pearson'] for v in RR.values()); med = float(np.median([v['median_pearson'] for v in PR.values()]))
        crit = dict(R_reference_min_median_pearson=rmin, median_of_Py_vs_R_median_pearson=med, R_reference_has_no_spread=r_no_spread)
        if r_no_spread:
            crit.update(rule='port tolerance atol 8e-4', max_abs_Py_vs_R=max(v['max_abs'] for v in PR.values()),
                        passed=max(v['max_abs'] for v in PR.values()) <= ATOL_D)
        else:
            crit.update(rule='median Pearson(Py,R) >= R-reference min', passed=med >= rmin)
        blk['criterion_D_rule_applied'] = crit
        blk['pairs'] = dict(R_within=RR, Py_vs_R=PR)
        rk[kind] = blk
    out['rctd_doublet'] = rk['doublet']
    out['rctd_full_report_only'] = rk['full']
    out['criterion_D'] = rk['doublet']['criterion_D_rule_applied']
    out['rctd_sigma'] = {k: v['sigma'] for k, v in rctd.items()}

    res = {}
    for s in SEEDS:
        txt = (D / f'r_s{s}' / 'r_session.txt').read_text().splitlines()
        res[f'R_s{s}'] = [l for l in txt if l.startswith(('time', 'VmHWM', 'before_rctd'))]
        js = json.loads((D / f'py_s{s}' / 'py_session.json').read_text())
        res[f'Py_s{s}'] = {k: v for k, v in js.items() if k in ('seconds', 'peak_rss_gb', 'peak_rss_gb_before_rctd', 'peak_rss_gb_end',
                                                               'sctidy_modules_unchanged_during_run')}
    out['resources'] = res
    with open(prefix + '.json', 'x') as f:
        json.dump(out, f, indent=1)
    show = {k: out[k] for k in ('criterion_A_passed', 'criterion_B_primary', 'criterion_D', 'rctd_sigma', 'pca_cancor30')}
    show['rctd_doublet_summary'] = {k: out['rctd_doublet'][k] for k in ('R_within', 'Py_vs_R', 'Py_within', 'Py_status') if k in out['rctd_doublet']}
    if isinstance(out['rctd_full_report_only'], dict):
        show['rctd_full_summary'] = {k: out['rctd_full_report_only'][k] for k in ('R_within', 'Py_vs_R', 'Py_within', 'criterion_D_rule_applied') if k in out['rctd_full_report_only']}
    print(json.dumps(show, indent=1))


if __name__ == '__main__':
    if sys.argv[1:2] in (['-h'], ['--help']) or len(sys.argv) - 1 != 2:  # usage guard (repository copy)
        print(__doc__)
        sys.exit(0 if sys.argv[1:2] in (['-h'], ['--help']) else 2)
    main(Path(sys.argv[1]), sys.argv[2])
