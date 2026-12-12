"""run_bulk_deseq2 vs the unchanged r_scripts/run_bulk_deseq2.R (DESeq2 1.54.0) on synthetic counts.

Covers two groups (Cook two-group heuristic), three groups with contrasts that do and do not
involve the reference level, an overall all-zero gene and genes all-zero in the contrast samples.
"""
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests import _paths
from sctidy.stats.bulk_deseq2 import run_bulk_deseq2

R_SCRIPT = Path(_paths.R_SCRIPTS_DIR) / 'run_bulk_deseq2.R'
HAVE_R = os.path.exists(_paths.RSCRIPT) and R_SCRIPT.is_file()

R_ORACLE = r'''
a <- commandArgs(TRUE)
suppressPackageStartupMessages({library(jsonlite)})
e <- new.env(); sys.source(a[1], envir = e)
expr <- read.delim(a[2], check.names = FALSE, stringsAsFactors = FALSE)
meta <- read.delim(a[3], stringsAsFactors = FALSE)
comparisons <- strsplit(a[4], ";", fixed = TRUE)[[1]]
res <- suppressMessages(suppressWarnings(e$run_bulk_deseq2(expr, meta, comparisons,
    sample_id_column = "sample", group_column = "group", p_value_column = a[6])))
num <- function(v) ifelse(is.na(v), "NA", sprintf("%.17g", v))
out <- lapply(res$df, function(d) list(gene = d$gene, baseMean = num(d$baseMean),
    log2FoldChange = num(d$log2FoldChange), lfcSE = num(d$lfcSE), stat = num(d$stat),
    pvalue = num(d$pvalue), padj = num(d$padj), DEGs = d$DEGs))
out$size_factors <- num(unname(DESeq2::sizeFactors(res$dds)))
writeLines(toJSON(out, auto_unbox = FALSE), a[5])
'''


def _counts(groups, n_genes=160, seed=7):
    rng = np.random.default_rng(seed)
    labels = [g for g, n in groups for _ in range(n)]
    samples = [f's{i + 1}' for i in range(len(labels))]
    base = rng.gamma(1.2, 60, n_genes) + 1
    effect = {g: np.where(rng.random(n_genes) < .2, rng.normal(0, 1.2, n_genes), 0.) for g, _ in groups}
    depth = rng.uniform(.6, 1.6, len(labels))
    mu = np.array([base * np.exp2(effect[g]) * d for g, d in zip(labels, depth)]).T
    disp = .05 + 1 / base
    counts = rng.negative_binomial(1 / disp[:, None], 1 / (1 + mu * disp[:, None])).astype(np.int64)
    genes = [f'G{i:03d}' for i in range(n_genes)]
    frame = pd.DataFrame(counts, index=genes, columns=samples)
    frame.iloc[0] = 0                                       # all-zero gene
    lab = np.array(labels)
    frame.iloc[1] = np.where(lab == groups[0][0], 25, 0)    # only the first group expresses it
    frame.iloc[2] = np.where(lab == groups[-1][0], 0, frame.iloc[2])
    frame.iloc[3, 0] = frame.iloc[3].max() * 40 + 500       # single-sample outlier
    meta = pd.DataFrame({'group': labels, 'donor': [f'd{i}' for i in range(len(labels))]},
                        index=samples)
    return frame, meta


def _run_r(tmp_path, frame, meta, comparisons, p_value_column='padj'):
    expr = tmp_path / 'expr.tsv'
    frame.rename_axis('gene').reset_index().to_csv(expr, sep='\t', index=False)
    info = tmp_path / 'meta.tsv'
    meta.rename_axis('sample').reset_index().to_csv(info, sep='\t', index=False)
    (tmp_path / 'oracle.R').write_text(R_ORACLE)
    out = tmp_path / 'out.json'
    proc = subprocess.run([_paths.RSCRIPT, '--vanilla', str(tmp_path / 'oracle.R'), str(R_SCRIPT),
                           str(expr), str(info), ';'.join(comparisons), str(out), p_value_column],
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-3000:]
    return json.loads(out.read_text())


def _arr(values):
    return np.array([np.nan if v == 'NA' else float(v) for v in values])


def _compare(got, want):
    assert got['gene_id'].tolist() == want['gene']
    for ours, theirs in [('base_mean', 'baseMean'), ('log2_fold_change', 'log2FoldChange'),
                         ('lfc_se', 'lfcSE'), ('stat', 'stat'), ('p_value', 'pvalue'),
                         ('fdr', 'padj')]:
        np.testing.assert_allclose(got[ours].to_numpy(float), _arr(want[theirs]),
                                   rtol=1e-10, atol=1e-14, equal_nan=True, err_msg=ours)
    mapping = {'UP': 'up', 'DN': 'down', 'nonsig': 'not_significant'}
    assert got['regulation'].tolist() == [mapping[v] for v in want['DEGs']]


@pytest.mark.skipif(not HAVE_R, reason='reference Rscript or r_scripts/run_bulk_deseq2.R missing')
@pytest.mark.parametrize('groups, comparisons, p_value_column', [
    ([('ctrl', 4), ('treat', 4)], ['treat - ctrl'], 'fdr'),
    ([('A', 4), ('B', 3), ('C', 4)], ['B - A', 'C - B', 'A - C'], 'p_value'),
])
def test_matches_r_script(tmp_path, groups, comparisons, p_value_column):
    frame, meta = _counts(groups)
    want = _run_r(tmp_path, frame, meta, comparisons,
                  {'fdr': 'padj', 'p_value': 'pvalue'}[p_value_column])
    res = run_bulk_deseq2(frame, meta, comparisons, condition='group', biological_unit='donor',
                          p_value_column=p_value_column)
    np.testing.assert_allclose(res['size_factors'].to_numpy(), _arr(want['size_factors']), rtol=1e-10)
    for name in comparisons:
        _compare(res['df'][name], want[name])
    if len(groups) == 3:
        # gene G002 is zero in all C samples, G001 in all B and C samples
        cb = res['df']['C - B'].set_index('gene_id')
        assert cb.loc['G001', ['log2_fold_change', 'stat', 'p_value']].tolist() == [0., 0., 1.]
        assert res['diagnostics']['C - B']['contrast_all_zero_genes'] >= 1
    assert np.isnan(res['df'][comparisons[0]].set_index('gene_id').loc['G000', 'p_value'])


@pytest.mark.skipif(not HAVE_R, reason='reference Rscript or r_scripts/run_bulk_deseq2.R missing')
def test_cooks_outlier_in_contrast_all_zero_gene_matches_r(tmp_path):
    # DESeq2 cleanContrast sets LFC and stat to 0 for genes all-zero in the contrast samples,
    # Cook outliers included; the outlier keeps p = NA (from the Cook filter), others p = 1.
    groups = [('A', 3), ('B', 3), ('C', 3)]
    frame, meta = _counts(groups, seed=11)
    lab = meta['group'].to_numpy()
    for gene, values in (('G061', [0, 0, 4000]), ('G062', [1, 0, 3000])):
        frame.loc[gene] = 0
        frame.loc[gene, lab == 'C'] = values
    want = _run_r(tmp_path, frame, meta, ['B - A'])
    res = run_bulk_deseq2(frame, meta, ['B - A'], condition='group', biological_unit='donor')
    _compare(res['df']['B - A'], want['B - A'])
    got = res['df']['B - A'].set_index('gene_id')
    assert got.loc[['G061', 'G062'], ['log2_fold_change', 'stat']].to_numpy().tolist() == [[0., 0.]] * 2
    assert got.loc[['G061', 'G062'], 'p_value'].isna().all()


def test_outputs_and_validation():
    frame, meta = _counts([('ctrl', 3), ('treat', 3)], n_genes=60)
    before = frame.copy(deep=True), meta.copy(deep=True)
    res = run_bulk_deseq2(frame, meta, ['treat - ctrl'], condition='group', biological_unit='donor',
                          label_log2_fc_up=1, label_log2_fc_down=1)
    pd.testing.assert_frame_equal(frame, before[0])
    pd.testing.assert_frame_equal(meta, before[1])
    table = res['df']['treat - ctrl']
    assert list(table.columns) == ['gene_id', 'base_mean', 'log2_fold_change', 'lfc_se', 'stat',
                                   'p_value', 'fdr', 'fold_change', 'regulation']
    np.testing.assert_allclose(table['fold_change'], 2 ** table['log2_fold_change'])
    assert set(table['regulation']) <= {'up', 'down', 'not_significant'}
    assert list(res['design'].columns) == ['intercept', 'treat']
    assert set(res['plot']) == {'treat - ctrl'}
    kwargs = dict(condition='group', biological_unit='donor')
    with pytest.raises(ValueError, match="'A - B'"):
        run_bulk_deseq2(frame, meta, ['treat - other'], **kwargs)
    with pytest.raises(ValueError, match='comparisons are required'):
        run_bulk_deseq2(frame, meta, **kwargs)
    with pytest.raises(ValueError, match='alpha'):
        run_bulk_deseq2(frame, meta, ['treat - ctrl'], p_value_cutoff=1, **kwargs)
    dashed = meta.assign(group=meta['group'].replace({'treat': 'treat-1'}))
    with pytest.raises(ValueError, match="containing '-'"):
        run_bulk_deseq2(frame, dashed, ['ctrl - treat'], **kwargs)
    with pytest.raises(ValueError):
        run_bulk_deseq2(frame + 0.5, meta, ['treat - ctrl'], **kwargs)
    zeros = frame.copy()
    for i in range(len(zeros)):
        zeros.iloc[i, i % zeros.shape[1]] = 0     # every gene has a zero, no library is empty
    with pytest.raises(ValueError, match='every gene contains at least one zero'):
        run_bulk_deseq2(zeros, meta, ['treat - ctrl'], **kwargs)
