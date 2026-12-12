"""R oracles: bulk_limma.run_bulk_limma_expression (TPM path) and
run_bulk_limma (counts: filterByExpr -> TMM -> voom) vs r_scripts
run_bulk_limma.R with three groups and several contrasts, including a
weighted average contrast. Synthetic data; R runs in the reference R environment (R 4.6.2, limma 4.0.0,
edgeR 5.0.0) in tmp only.
"""
from tests import _paths
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
import pytest

from sctidy.stats.bulk_limma import run_bulk_limma, run_bulk_limma_expression

RSCRIPT = _paths.RSCRIPT
R_SOURCE = _paths.r_script('run_bulk_limma.R')
pytestmark = pytest.mark.skipif(not (os.path.exists(RSCRIPT) and R_SOURCE.exists()),
                                reason='reference R or r_scripts missing')

COMPARISONS = ['trtA - ctrl', 'trtB - ctrl', '(trtA + trtB)/2 - ctrl']
STATS = ['log_fc', 'ave_expr', 't', 'p_value', 'fdr', 'log_odds', 'fold_change']
# run_bulk_limma.R names and values, mapped to the scTidy names on the comparison side.
R_COLUMNS = {'gene': 'gene_id', 'logFC': 'log_fc', 'AveExpr': 'ave_expr', 'P.Value': 'p_value',
             'adj.P.Val': 'fdr', 'B': 'log_odds', 'FoldChange': 'fold_change', 'DEGs': 'regulation'}
R_REGULATION = {'UP': 'up', 'DN': 'down', 'nonsig': 'not_significant'}
R_P_COLUMN = {'p_value': 'P.Value', 'fdr': 'adj.P.Val'}


def _from_r(out):
    for table in out['tables']:
        for old, new in R_COLUMNS.items():
            if old in table:
                table[new] = table.pop(old)
        if 'regulation' in table:
            table['regulation'] = [R_REGULATION.get(v, v) for v in table['regulation']]
    for plot in out['plots']:
        for key in ('subtitle', 'y'):
            values = plot[key] if isinstance(plot[key], list) else [plot[key]]
            values = [v.replace('adj.P.Val', 'fdr').replace('P.Value', 'p_value') if isinstance(v, str) else v
                      for v in values]
            plot[key] = values if isinstance(plot[key], list) else values[0]
    return out


def _design(seed, n_genes=400):
    rng = np.random.default_rng(seed)
    groups = np.array(['ctrl'] * 4 + ['trtA'] * 4 + ['trtB'] * 3)
    samples = [f's{i:02d}' for i in range(len(groups))]
    mu = rng.gamma(.5, 60, n_genes)
    effect = np.ones((n_genes, len(groups)))
    effect[:25, groups == 'trtA'] = 4.
    effect[25:45, groups == 'trtB'] = .25
    lib = rng.uniform(.6, 1.6, len(groups))
    mean = mu[:, None] * effect * lib[None, :]
    counts = rng.negative_binomial(5, 5 / (5 + mean)).astype(float)
    counts[-30:] = rng.poisson(.05, (30, len(groups)))             # filtered by filterByExpr
    genes = [f'G{i:03d}' for i in range(n_genes)]
    order = rng.permutation(len(groups))                            # metadata order differs
    meta = pd.DataFrame({'samples_': np.array(samples)[order], 'groups_': groups[order],
                         'extra': 'x'})
    meta = pd.concat([meta, pd.DataFrame({'samples_': ['unused'], 'groups_': ['ctrl'], 'extra': 'y'})],
                     ignore_index=True)
    return genes, samples, counts, meta


def _run_r(tmp_path, table, meta, args, comparisons=tuple(COMPARISONS)):
    table.to_csv(tmp_path / 'expr.tsv', sep='\t', index=False, float_format='%.17g')
    meta.to_csv(tmp_path / 'meta.tsv', sep='\t', index=False)
    comps = 'c(' + ','.join(f'"{c}"' for c in comparisons) + ')'
    (tmp_path / 'oracle.R').write_text(f'''suppressPackageStartupMessages({{library(limma); library(edgeR); library(jsonlite)}})
source("{R_SOURCE}")
d <- read.delim("expr.tsv", check.names = FALSE); m <- read.delim("meta.tsv", stringsAsFactors = FALSE)
r <- run_bulk_limma(d, m, {comps}, {args})
f <- function(t) lapply(t, function(v) if (is.double(v)) ifelse(is.na(v), "NA", sprintf("%.17g", v)) else v)
writeLines(toJSON(list(tables = unname(lapply(r$df, f)), names = names(r$df),
  design = colnames(r$design), contrasts = lapply(seq_len(ncol(r$contrasts)), function(i) sprintf("%.17g", r$contrasts[, i])),
  contrast_levels = rownames(r$contrasts),
  df_prior = sprintf("%.17g", r$fit$df.prior), s2_prior = sprintf("%.17g", r$fit$s2.prior),
  plots = unname(lapply(r$plot, function(p) list(title = p$labels$title, subtitle = p$labels$subtitle,
    y = p$labels$y, legend = unname(p$scales$get_scales("colour")$labels),
    genes = if (length(p$layers) > 3) sort(p$layers[[4]]$data$label) else character()))))), "out.json")
''')
    proc = subprocess.run([RSCRIPT, '--vanilla', 'oracle.R'], cwd=tmp_path, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-3000:]
    return _from_r(json.loads((tmp_path / 'out.json').read_text()))


def _num(values):
    return np.array([np.nan if v == 'NA' else float(v) for v in values])


def _compare(got_table, want_table, columns, rtol):
    for col in columns:
        np.testing.assert_allclose(got_table[col].to_numpy(float), _num(want_table[col]), rtol=rtol,
                                   atol=1e-300, equal_nan=True, err_msg=col)


@pytest.mark.parametrize('log_transform', [True, False])
def test_expression_path_matches_r(tmp_path, log_transform):
    genes, samples, counts, meta = _design(31)
    tpm = counts / counts.sum(0) * 1e6
    values = tpm if log_transform else np.log2(tpm + 1) - 3.      # signed pretransformed values
    table = pd.DataFrame(values, columns=samples).assign(gene=genes)[['gene'] + samples]
    want = _run_r(tmp_path, table, meta, f'input_type = "TPM", log_transform = {str(log_transform).upper()}, '
                                         'p_value_cutoff = 0.05')
    got = run_bulk_limma_expression(table, meta, COMPARISONS, gene_column='gene', log_transform=log_transform,
                                    sample_column='samples_')
    assert list(got['df']) == want['names'] == COMPARISONS
    assert got['design'].columns.tolist() == want['design']
    for i, name in enumerate(COMPARISONS):
        np.testing.assert_allclose(got['contrasts'].loc[want['contrast_levels'], name].to_numpy(float),
                                   _num(want['contrasts'][i]))
    for name, wt in zip(COMPARISONS, want['tables']):
        gt = got['df'][name]
        assert gt['gene_id'].tolist() == wt['gene_id']
        _compare(gt, wt, STATS, 1e-10)
        assert gt['regulation'].tolist() == wt['regulation']


def test_counts_path_matches_r(tmp_path):
    genes, samples, counts, meta = _design(47)
    table = pd.DataFrame(counts, columns=samples).assign(gene=genes)[['gene'] + samples]
    want = _run_r(tmp_path, table, meta, 'input_type = "counts", p_value_column = "P.Value"')
    frame = pd.DataFrame(counts, index=genes, columns=samples)
    md = meta.iloc[:-1].set_index('samples_')
    md['unit'] = md.index
    got = run_bulk_limma(frame, md, COMPARISONS, condition='groups_', biological_unit='unit',
                                p_value_column='p_value')
    assert list(got['df']) == want['names'] == COMPARISONS
    for name, wt in zip(COMPARISONS, want['tables']):
        gt = got['df'][name]
        kept = gt[gt['passed_filter']].reset_index(drop=True)
        assert kept['gene_id'].tolist() == wt['gene_id']          # same filterByExpr set
        assert 0 < len(kept) < len(gt)
        _compare(kept, wt, STATS, 1e-10)
        assert kept['regulation'].tolist() == wt['regulation']
        dropped = gt[~gt['passed_filter']]
        assert dropped[['log_odds', 'fold_change', 'regulation']].isna().all().all()


def test_two_group_counts_entry_matches_r(tmp_path):
    genes, samples, counts, meta = _design(53)
    meta = meta[meta['groups_'].isin(['ctrl', 'trtA']) & (meta['samples_'] != 'unused')]
    keep_samples = [s for s in samples if s in set(meta['samples_'])]
    frame = pd.DataFrame(counts, index=genes, columns=samples)[keep_samples]
    table = frame.rename_axis('gene').reset_index()
    want = _run_r(tmp_path, table, meta, 'input_type = "counts"', comparisons=('trtA - ctrl',))
    md = meta.set_index('samples_')
    md['unit'] = md.index
    got = run_bulk_limma(frame, md, ['trtA - ctrl'], condition='groups_', biological_unit='unit',
                         tmm_reference_sample=None, filter_method='filter_by_expr')
    gt = got['df']['trtA - ctrl']
    kept = gt[gt['passed_filter']].reset_index(drop=True)
    wt = want['tables'][0]
    assert kept['gene_id'].tolist() == wt['gene_id']
    _compare(kept, wt, STATS, 1e-10)
    assert kept['regulation'].tolist() == wt['regulation']
    assert gt.loc[~gt['passed_filter'], ['log_odds', 'fold_change', 'regulation']].isna().all().all()


def _plot_meta(plot):
    from plotnine.geoms import geom_text
    scale = [s for s in plot.scales if 'color' in s.aesthetics or 'colour' in s.aesthetics][0]
    text = [layer for layer in plot.layers if isinstance(layer.geom, geom_text)]
    return {'title': plot.labels.title, 'subtitle': plot.labels.subtitle, 'y': plot.labels.y,
            'legend': list(scale.labels), 'genes': sorted(text[0].geom.data['gene_id']) if text else []}


@pytest.mark.parametrize('p_column', ['p_value', 'fdr'])
def test_counts_volcano_matches_r(tmp_path, p_column):
    """Volcano semantics (title, subtitle, y label, legend names/counts, labelled
    genes) vs run_bulk_limma.R; label placement (ggrepel vs adjustText) is not compared."""
    genes, samples, counts, meta = _design(21)
    table = pd.DataFrame(counts, columns=samples).assign(gene=genes)[['gene'] + samples]
    want = _run_r(tmp_path, table, meta, f'input_type = "counts", p_value_column = "{R_P_COLUMN[p_column]}", '
                  'label_log2_fc_up = 1, label_log2_fc_down = 1')
    frame = table.set_index('gene')
    md = meta.iloc[:-1].set_index('samples_')
    md['unit'] = md.index
    got = run_bulk_limma(frame, md[['groups_', 'unit']], COMPARISONS, condition='groups_',
                                biological_unit='unit', p_value_column=p_column,
                                label_log2_fc_up=1, label_log2_fc_down=1)
    assert list(got['plot']) == COMPARISONS
    for name, expected in zip(COMPARISONS, want['plots']):
        meta_got = _plot_meta(got['plot'][name])
        for key in ('title', 'subtitle', 'y', 'legend'):
            assert meta_got[key] == (expected[key][0] if isinstance(expected[key], list) and key != 'legend'
                                     else expected[key]), (name, key)
        assert meta_got['genes'] == sorted(expected['genes']), name
    assert want['plots'][0]['genes'], 'fixture must label at least one gene'
