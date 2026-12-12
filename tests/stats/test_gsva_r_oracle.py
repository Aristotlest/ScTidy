"""R oracles: as_expression_matrix + run_gsva vs r_scripts run_gsva.R (GSVA 3.0.0
gsvaParam, Gaussian and Poisson kcdf, constant-row filtering) and compare_gsva_scores vs the R limma
two-group comparison in the same file. Synthetic data; R runs in the SCTIDY_RSCRIPT environment (R 4.6.2) in
tmp only. The Python comparison supports exactly two conditions, so the R
side receives only those two groups (R would otherwise pool variance over all
groups in ~0 + group).
"""
from tests import _oracle
from tests import _paths
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sctidy.stats.bulk_limma import as_expression_matrix
from sctidy.stats.gsva_analysis import compare_score_conditions, run_gsva

RSCRIPT = _paths.RSCRIPT
R_SOURCE = _paths.r_script('run_gsva.R')
pytestmark = pytest.mark.skipif(not (os.path.exists(RSCRIPT) and R_SOURCE.exists()),
                                reason='SCTIDY_RSCRIPT or r_scripts missing')


def _inputs(seed=5, n_genes=200, n_samples=12):
    rng = np.random.default_rng(seed)
    genes = [f'G{i:03d}' for i in range(n_genes)]
    samples = [f's{i}' for i in range(n_samples)]
    expr = rng.lognormal(2, .8, (n_genes, n_samples))
    expr[:15, n_samples // 2:] *= 3
    counts = rng.poisson(expr).astype(float)
    sets = {f'set{k}': [genes[i] for i in rng.choice(n_genes, s, replace=False)]
            for k, s in enumerate([4, 10, 15, 25, 40, 60])}
    sets['set_up'] = genes[:15] + ['MISSING']
    return genes, samples, expr, counts, sets


# Versions as in docs/VALIDATION.md; the harness fails (not skips) on a mismatch.
PACKAGES = {'GSVA': '3.0.0', 'limma': '4.0.0'}


def _run_r(tmp_path, body, inputs):
    return _oracle.run_r(f'source("{R_SOURCE}")\n' + body, inputs=inputs, packages=PACKAGES,
                         workdir=tmp_path).outputs['r']


def _r_table(table):
    # The former TSV transport let read.delim type all-integral columns as integer
    # (Poisson counts); keep exactly those R column types.
    return table.astype({c: 'int64' for c in table.columns
                         if table[c].dtype.kind == 'f' and np.all(table[c] == np.round(table[c]))})


def _pathway_frame(r):
    return r.set_index('Pathway')


@pytest.mark.parametrize('kcdf, log_transform, min_size', [
    ('Gaussian', True, 5), ('Gaussian', False, 1), ('Poisson', False, 5)])
def test_run_gsva_matches_r(tmp_path, kcdf, log_transform, min_size):
    genes, samples, expr, counts, sets = _inputs()
    values = counts if kcdf == 'Poisson' else (expr if log_transform else np.log2(expr + 1))
    table = pd.DataFrame(values, columns=samples).assign(gene=genes)[['gene'] + samples]
    with open(tmp_path / 'sets.gmt', 'w') as f:
        for k, v in sets.items():
            f.write('\t'.join([k, 'na'] + v) + '\n')
    want = _pathway_frame(_run_r(tmp_path, f'''stopifnot(as.character(packageVersion("GSVA")) == "3.0.0")
d <- sctidy_in("expr")
s <- suppressWarnings(run_gsva(d, "sets.gmt", log_transform = {str(log_transform).upper()},
  kernel_density = "{kcdf}", min_gene_set_size = {min_size}, verbose = FALSE))
sctidy_out("r", s)''', {'expr': _r_table(table)}))
    matrix = as_expression_matrix(table, gene_column='gene', log_transform=log_transform)
    res = run_gsva(matrix, gene_sets=sets, kcdf=kcdf, min_gene_set_size=min_size, max_gene_set_size=1000)
    got = res.pivot(index='Term', columns='Name', values='ES').astype(float)
    assert set(got.index) == set(want.index)          # same size-filtered sets
    assert ('set0' in want.index) == (min_size <= 4)
    got = got.loc[want.index, want.columns]
    _oracle.compare('ES', got.to_numpy(), want.to_numpy(float), rtol=0, atol=1e-12)


@pytest.mark.parametrize('kcdf', ['Gaussian', 'Poisson'])
def test_run_gsva_discards_constant_rows_as_r(tmp_path, kcdf):
    # GSVA .filter_rows_mask drops dense rows with min == max (here a constant
    # and an all-zero row) before row normalization and gene-set mapping.
    genes, samples, expr, counts, sets = _inputs()
    values = counts if kcdf == 'Poisson' else np.log2(expr + 1)
    values[20], values[21] = 7., 0.
    sets['with_constant'] = genes[15:30]
    table = pd.DataFrame(values, columns=samples).assign(gene=genes)[['gene'] + samples]
    with open(tmp_path / 'sets.gmt', 'w') as f:
        for k, v in sets.items():
            f.write('\t'.join([k, 'na'] + v) + '\n')
    want = _pathway_frame(_run_r(tmp_path, f'''stopifnot(as.character(packageVersion("GSVA")) == "3.0.0")
d <- sctidy_in("expr")
s <- suppressWarnings(run_gsva(d, "sets.gmt", log_transform = FALSE, kernel_density = "{kcdf}",
  min_gene_set_size = 1, verbose = FALSE))
sctidy_out("r", s)''', {'expr': _r_table(table)}))
    matrix = as_expression_matrix(table, gene_column='gene', log_transform=False)
    with pytest.warns(UserWarning, match='2 row'):
        res = run_gsva(matrix, gene_sets=sets, kcdf=kcdf, min_gene_set_size=1, max_gene_set_size=1000)
    got = res.pivot(index='Term', columns='Name', values='ES').astype(float)
    assert set(got.index) == set(want.index)
    got = got.loc[want.index, want.columns]
    _oracle.compare('ES', got.to_numpy(), want.to_numpy(float), rtol=0, atol=1e-12)


def test_run_gsva_r_defaults_negative_gaussian_and_gmt_layout(tmp_path):
    # run_gsva.R defaults (min 1, max Inf), centred (negative) values under the Gaussian kernel,
    # and a GMT with trailing tabs, empty fields and blank lines read by clusterProfiler::read.gmt.
    import math
    genes, samples, expr, counts, sets = _inputs()
    values = np.log2(expr + 1)
    values = values - values.mean(axis=1, keepdims=True)
    assert (values < 0).any()
    table = pd.DataFrame(values, columns=samples).assign(gene=genes)[['gene'] + samples]
    with open(tmp_path / 'sets.gmt', 'w') as f:
        for k, v in sets.items():
            f.write('\t'.join([k, 'na'] + v[:2] + [''] + v[2:]) + '\t\n\n')
    want = _pathway_frame(_run_r(tmp_path, '''stopifnot(as.character(packageVersion("GSVA")) == "3.0.0")
d <- sctidy_in("expr")
s <- suppressWarnings(run_gsva(d, "sets.gmt", log_transform = FALSE, verbose = FALSE))
sctidy_out("r", s)''', {'expr': table}))
    matrix = as_expression_matrix(table, gene_column='gene', log_transform=False)
    res = run_gsva(matrix, gene_sets=tmp_path / 'sets.gmt', min_gene_set_size=1, max_gene_set_size=math.inf)
    got = res.pivot(index='Term', columns='Name', values='ES').astype(float)
    assert set(got.index) == set(want.index) == set(sets)
    got = got.loc[want.index, want.columns]
    _oracle.compare('ES', got.to_numpy(), want.to_numpy(float), rtol=0, atol=1e-12)


def test_compare_gsva_scores_matches_r_limma(tmp_path):
    rng = np.random.default_rng(11)
    samples = [f's{i}' for i in range(10)]
    scores = pd.DataFrame(rng.normal(0, .3, (40, 10)), index=[f'P{i:02d}' for i in range(40)], columns=samples)
    scores.iloc[:6, 5:] += .5
    groups = np.array(['ctrl'] * 5 + ['treat'] * 5)
    order = rng.permutation(10)                       # metadata order differs from score columns
    meta = pd.DataFrame({'samples_': np.array(samples)[order], 'groups_': groups[order]})
    want = _pathway_frame(_run_r(tmp_path, '''s <- sctidy_in("s"); m <- sctidy_in("m")
r <- compare_gsva_scores(s, m, comparisons = "treat-ctrl")$df[[1]]
r <- r[c("Pathway", "logFC", "AveExpr", "t", "P.Value", "adj.P.Val", "B", "Direction")]
sctidy_out("r", r)''', {'s': _r_table(scores.rename_axis('Pathway').reset_index()), 'm': meta}))
    metadata = meta.set_index('samples_').rename(columns={'groups_': 'condition'})
    metadata['unit'] = metadata.index
    got = compare_score_conditions(scores, sample_metadata=metadata, condition='condition', biological_unit='unit',
                              reference='ctrl', contrast='treat', design='independent')['statistics']
    got = got.loc[want.index]
    for py, r in (('effect', 'logFC'), ('t', 't'), ('p_value', 'P.Value'), ('fdr', 'adj.P.Val'), ('log_odds', 'B')):
        _oracle.compare(py, got[py].to_numpy(float), want[r].to_numpy(float), rtol=1e-10, atol=1e-12)
    assert np.where(got['effect'] > 0, 'UP', 'DN').tolist() == want['Direction'].tolist()
