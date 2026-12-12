"""R oracles: gsva_analysis.compare_gsva_groups vs R compare_gsva_scores (~0 + group,
makeContrasts, eBayes, topTable sort.by B) with >2 groups, and run_gsva
duplicate_genes='first' vs R run_gsva.R duplicate handling. Synthetic data only.
"""
from tests import _oracle
from tests import _paths
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sctidy.stats.gsva_analysis import compare_gsva_groups, run_gsva

RSCRIPT = _paths.RSCRIPT
R_SOURCE = _paths.r_script('run_gsva.R')
pytestmark = pytest.mark.skipif(not (os.path.exists(RSCRIPT) and R_SOURCE.exists()),
                                reason='SCTIDY_RSCRIPT or r_scripts missing')
COMPARISONS = ['B-A', '(B+C)/2-A', 'C-B']
STATS = ['log_fc', 'ave_expr', 't', 'p_value', 'fdr', 'log_odds']
# limma topTable names used by the R script; mapped to STATS on the comparison side.
R_STATS = ['logFC', 'AveExpr', 't', 'P.Value', 'adj.P.Val', 'B']


# Versions as in docs/VALIDATION.md; the harness fails (not skips) on a mismatch.
PACKAGES = {'GSVA': '3.0.0', 'limma': '4.0.0'}


def _run_r(tmp_path, body, inputs):
    return _oracle.run_r(f'source("{R_SOURCE}")\n' + body, inputs=inputs, packages=PACKAGES,
                         workdir=tmp_path).outputs


def _scores_and_meta(seed=17):
    rng = np.random.default_rng(seed)
    samples = [f's{i}' for i in range(9)]
    groups = np.array(['A'] * 4 + ['B'] * 4 + ['C'])        # C is a single-sample group
    values = rng.normal(0, .3, (30, 9))
    values[:5, 4:8] += .6
    values[5:8, 8] -= .8
    values[29] = values[28]                                # identical rows -> tied B
    scores = pd.DataFrame(values, columns=samples)
    scores.insert(0, 'Pathway', [f'P{i:02d}' for i in range(30)])
    order = rng.permutation(9)
    meta = pd.DataFrame({'samples_': np.array(samples)[order], 'groups_': groups[order]})
    extra = pd.DataFrame({'samples_': ['unused1', 'unused2'], 'groups_': ['A', 'Z']})
    return scores, pd.concat([meta, extra], ignore_index=True)


def test_compare_gsva_groups_matches_r(tmp_path):
    scores, meta = _scores_and_meta()
    comps = ', '.join(f'"{c}"' for c in COMPARISONS)
    r_out = _run_r(tmp_path, f'''s <- sctidy_in("s"); m <- sctidy_in("m")
res <- compare_gsva_scores(s, m, comparisons = c({comps}), adjusted_p_value_cutoff = 0.2)$df
for (i in seq_along(res)) {{
  r <- res[[i]][c("Pathway", "{'", "'.join(R_STATS)}", "Direction", "Significant")]
  sctidy_out(sprintf("r%d", i), r)
}}''', {'s': scores, 'm': meta})
    before = scores.copy(deep=True)
    out = compare_gsva_groups(scores, meta, COMPARISONS, adjusted_p_value_cutoff=0.2, sample_column='samples_')
    pd.testing.assert_frame_equal(scores, before)
    assert list(out['df']) == COMPARISONS
    assert list(out['design'].columns) == ['A', 'B', 'C']
    for i, name in enumerate(COMPARISONS, start=1):
        want = r_out[f'r{i}'].rename(columns=dict(zip(R_STATS, STATS)))
        got = out['df'][name]
        assert got['term_id'].tolist() == want['Pathway'].tolist(), name     # topTable order incl. ties
        _oracle.compare(name, got[STATS].to_numpy(float), want[STATS].to_numpy(float),
                        rtol=1e-10, atol=1e-12)
        # R's Direction (UP/DN) + Significant pair maps onto scTidy's single regulation column
        sig = want['Significant'].eq('Significant')
        r_regulation = np.where(sig & want['log_fc'].gt(0), 'up',
                                np.where(sig & want['log_fc'].lt(0), 'down', 'not_significant'))
        assert got['regulation'].tolist() == r_regulation.tolist()
    assert (out['df']['B-A']['regulation'] != 'not_significant').any()


def test_compare_gsva_groups_validation():
    scores, meta = _scores_and_meta()
    with pytest.raises(ValueError):
        compare_gsva_groups(scores, meta.iloc[1:], COMPARISONS, sample_column='samples_')              # sample without metadata
    with pytest.raises(ValueError):
        compare_gsva_groups(scores, meta, ['B-D'], sample_column='samples_')                           # unknown group
    with pytest.raises(ValueError):
        compare_gsva_groups(scores, pd.concat([meta, meta.iloc[:1]]), COMPARISONS, sample_column='samples_')
    bad = scores.copy()
    bad.iloc[0, 1] = np.nan
    with pytest.raises(ValueError):
        compare_gsva_groups(bad, meta, COMPARISONS, sample_column='samples_')
    one_each = scores.iloc[:, :4]
    tiny = pd.DataFrame({'samples_': ['s0', 's1', 's2'], 'groups_': ['A', 'B', 'C']})
    with pytest.raises(ValueError):                                          # zero residual df
        compare_gsva_groups(one_each, tiny, ['B-A'], sample_column='samples_')


@pytest.mark.parametrize('seed, n_samples', [(1, 5), (2, 6), (5, 5)])
def test_run_gsva_exact_ties_match_r(tmp_path, seed, n_samples):
    """Few samples + outliers saturate the Gaussian kcdf, producing exact ties
    that R breaks with colRanks(ties.method = 'last')."""
    rng = np.random.default_rng(seed)
    genes = [f'G{i:03d}' for i in range(150)]
    x = np.log2(rng.lognormal(2, 1.2, (150, n_samples)) + 1)
    x[rng.random(x.shape) < .1] += 8
    expr = pd.DataFrame(x, index=genes, columns=[f's{i}' for i in range(n_samples)])
    sets = {f'set{k}': [genes[i] for i in rng.choice(150, s, replace=False)]
            for k, s in enumerate([5, 8, 12, 20, 30, 40, 60])}
    with open(tmp_path / 'sets.gmt', 'w') as f:
        for k, v in sets.items():
            f.write('\t'.join([k, 'na'] + v) + '\n')
    want = _run_r(tmp_path, '''d <- sctidy_in("expr")
s <- run_gsva(d, "sets.gmt", log_transform = FALSE, min_gene_set_size = 5, verbose = FALSE)
sctidy_out("r", s)''', {'expr': expr.rename_axis('gene').reset_index()})['r'].set_index('Pathway')
    got = run_gsva(expr, gene_sets=sets, min_gene_set_size=5).pivot(index='Term', columns='Name', values='ES')
    _oracle.compare('ES', got.astype(float).loc[want.index, want.columns].to_numpy(), want.to_numpy(float),
                    rtol=0, atol=1e-12)


def test_run_gsva_duplicate_first_matches_r(tmp_path):
    rng = np.random.default_rng(3)
    genes = [f'G{i:03d}' for i in range(120)]
    samples = [f's{i}' for i in range(8)]
    expr = pd.DataFrame(rng.lognormal(2, .7, (120, 8)), index=genes, columns=samples)
    dup = expr.iloc[[3, 10, 50]].copy() * 1.7                               # later duplicates differ
    full = pd.concat([expr.iloc[:60], dup, expr.iloc[60:]])
    logged = np.log2(full + 1)
    sets = {f'set{k}': [genes[i] for i in rng.choice(120, s, replace=False)] for k, s in enumerate([8, 15, 30])}
    sets['with_dups'] = ['G003', 'G010', 'G050'] + genes[70:80]
    table = logged.rename_axis('gene').reset_index()
    with open(tmp_path / 'sets.gmt', 'w') as f:
        for k, v in sets.items():
            f.write('\t'.join([k, 'na'] + v) + '\n')
    want = _run_r(tmp_path, '''d <- sctidy_in("expr")
w <- NULL
s <- withCallingHandlers(run_gsva(d, "sets.gmt", log_transform = FALSE, min_gene_set_size = 5, verbose = FALSE),
  warning = function(c) { if (grepl("Duplicate gene IDs", conditionMessage(c))) w <<- TRUE; invokeRestart("muffleWarning") })
stopifnot(isTRUE(w))
sctidy_out("r", s)''', {'expr': table})['r'].set_index('Pathway')
    with pytest.raises(ValueError):
        run_gsva(logged, gene_sets=sets, min_gene_set_size=5)
    with pytest.warns(UserWarning, match='Duplicate gene IDs'):
        res = run_gsva(logged, gene_sets=sets, min_gene_set_size=5, duplicate_genes='first')
    got = res.pivot(index='Term', columns='Name', values='ES').astype(float)
    assert set(got.index) == set(want.index)
    _oracle.compare('ES', got.loc[want.index, want.columns].to_numpy(), want.to_numpy(float),
                    rtol=0, atol=1e-12)
