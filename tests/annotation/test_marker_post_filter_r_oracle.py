"""sc_markers.filter_all_markers vs the post-filter block of find_all_cluster_markers.R.

The R block (gene-name exclusion, threshold filter, marker_score, arrange, slice_max)
is re-executed in the reference R environment (R 4.6.2) on the same input table. Seurat itself is not needed.
"""
from tests import _paths
import json
import os
import subprocess

import numpy as np
import pandas as pd
import pytest

from sctidy.annotation.markers import filter_all_markers

RSCRIPT = _paths.RSCRIPT
R_SOURCE = str(_paths.r_script('find_all_cluster_markers.R'))
pytestmark = pytest.mark.skipif(not (os.path.exists(RSCRIPT) and os.path.exists(R_SOURCE)),
                                reason='reference R or r_scripts missing')

R_BLOCK = r'''
suppressPackageStartupMessages({library(dplyr); library(stringr); library(jsonlite)})
fam_markers <- read.delim("in.tsv", stringsAsFactors = FALSE, check.names = FALSE)
final_min_log2_fc <- 0.25; final_min_pct_in_group <- 0.1; final_min_pct_difference <- 0.1
exclude_qc_genes <- TRUE; top_markers_per_group <- 3L
fam_markers <- fam_markers[
    !stringr::str_detect(as.character(fam_markers$gene), "^ENSG[0-9]+(?:\\.[0-9]+)?$"),
    , drop = FALSE]
if (exclude_qc_genes) {
    gene_names <- as.character(fam_markers$gene)
    fam_markers <- fam_markers[
        !stringr::str_detect(gene_names, "^(?:MT-|RPL|RPS|HSP(?!G))") & gene_names != "MALAT1",
        , drop = FALSE]
}
filtered_markers <- fam_markers |>
    dplyr::filter(!is.na(p_val_adj), !is.na(avg_log2FC), !is.na(pct.1), !is.na(pct.2),
        p_val_adj < 0.05, avg_log2FC > final_min_log2_fc, pct.1 > final_min_pct_in_group,
        (pct.1 - pct.2) > final_min_pct_difference) |>
    dplyr::mutate(marker_score = avg_log2FC * (pct.1 - pct.2) * pct.1) |>
    dplyr::arrange(cluster, dplyr::desc(marker_score), dplyr::desc(avg_log2FC))
top_markers <- filtered_markers |> dplyr::group_by(cluster) |>
    dplyr::slice_max(order_by = marker_score, n = top_markers_per_group, with_ties = FALSE) |>
    dplyr::ungroup()
all_filtered <- filtered_markers |> dplyr::group_by(cluster) |>
    dplyr::arrange(dplyr::desc(marker_score), .by_group = TRUE) |> dplyr::ungroup()
f <- function(d) list(gene = d$gene, cluster = as.character(d$cluster),
    marker_score = sprintf("%.17g", d$marker_score))
writeLines(toJSON(list(all = f(all_filtered), top = f(top_markers)), auto_unbox = FALSE), "out.json")
'''


def _table():
    rows = [
        # cluster, gene_id, adjusted_p_value, avg_log2_fc, pct_1, pct_2
        ('b', 'GATA1', 0.001, 1.50, 0.80, 0.20),
        ('b', 'KLF1', 0.001, 1.50, 0.80, 0.20),     # tied marker_score and log2FC with GATA1
        ('b', 'HBB', 0.010, 2.00, 0.70, 0.30),
        ('b', 'MT-CO1', 0.001, 3.00, 0.90, 0.10),   # QC gene
        ('b', 'RPL13', 0.001, 3.00, 0.90, 0.10),    # QC gene
        ('b', 'MALAT1', 0.001, 3.00, 0.90, 0.10),   # QC gene
        ('b', 'ENSG00000123456', 0.001, 3.00, 0.90, 0.10),
        ('b', 'ENSG00000123457.3', 0.001, 3.00, 0.90, 0.10),
        ('a', 'CD3E', 0.020, 1.20, 0.60, 0.20),
        ('a', 'CD3D', 0.020, 1.80, 0.60, 0.20),     # same pct band, larger log2FC
        ('a', 'LTB', 0.049, 0.90, 0.55, 0.30),
        ('a', 'AT_FC', 0.001, 0.25, 0.80, 0.10),    # log2FC exactly at threshold -> dropped
        ('a', 'AT_PCT', 0.001, 1.00, 0.10, 0.00),   # pct.1 exactly at threshold -> dropped
        ('a', 'AT_DIFF', 0.001, 1.00, 0.40, 0.30),  # float difference near 0.1; R decides
        ('a', 'AT_P', 0.05, 1.00, 0.80, 0.10),      # adjusted_p_value exactly 0.05 -> dropped
        ('a', 'NA_P', np.nan, 1.00, 0.80, 0.10),
        ('a', 'NA_FC', 0.001, np.nan, 0.80, 0.10),
        ('c', 'NKG7', 0.001, 2.20, 0.90, 0.10),
        ('c', 'GNLY', 0.001, 2.10, 0.90, 0.10),
        ('c', 'PRF1', 0.001, 1.90, 0.85, 0.15),
        ('c', 'GZMB', 0.001, 1.70, 0.85, 0.15),
        ('c', 'HSPA1A', 0.001, 4.00, 0.95, 0.05),   # QC gene
        ('c', 'HSPG2', 0.001, 1.50, 0.80, 0.10),    # not heat shock: HSP(?!G) keeps it
    ]
    return pd.DataFrame(rows, columns=['cluster', 'gene_id', 'adjusted_p_value', 'avg_log2_fc', 'pct_1', 'pct_2'])


def _run_r(tmp_path, table):
    # R-side names of the Seurat FindAllMarkers table.
    table.rename(columns={'gene_id': 'gene', 'pct_1': 'pct.1', 'pct_2': 'pct.2',
                          'adjusted_p_value': 'p_val_adj', 'avg_log2_fc': 'avg_log2FC'}).to_csv(
        tmp_path / 'in.tsv', sep=chr(9), index=False, float_format='%.17g', na_rep='NA')
    (tmp_path / 'oracle.R').write_text(R_BLOCK)
    proc = subprocess.run([RSCRIPT, '--vanilla', 'oracle.R'], cwd=tmp_path, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-3000:]
    return json.loads((tmp_path / 'out.json').read_text())


def _check(got, want):
    assert got['gene_id'].tolist() == want['gene']
    assert got['cluster'].astype(str).tolist() == want['cluster']
    np.testing.assert_allclose(got['marker_score'].to_numpy(float),
                               np.array([float(v) for v in want['marker_score']]),
                               rtol=1e-13, atol=0)


def test_post_filter_matches_r(tmp_path):
    table = _table()
    want = _run_r(tmp_path, table)
    got = filter_all_markers(table)
    _check(got, want['all'])
    top = filter_all_markers(table, top_n=3)
    _check(top, want['top'])
    assert not got['gene_id'].str.match(r'^(?:MT-|RPL|HSP(?!G))').any()
    assert 'HSPG2' in set(got['gene_id'])
    assert not got['gene_id'].str.startswith('ENSG').any()
    assert 'MALAT1' not in set(got['gene_id'])
    assert {'AT_FC', 'AT_PCT', 'AT_P', 'NA_P', 'NA_FC'}.isdisjoint(got['gene_id'])


def test_input_unchanged_and_options():
    table = _table()
    before = table.copy(deep=True)
    filter_all_markers(table, top_n=2)
    pd.testing.assert_frame_equal(table, before)
    loose = filter_all_markers(table, adjusted_p_value_cutoff=0.06)
    assert 'AT_P' in set(loose['gene_id'])
    with_qc = filter_all_markers(table, exclude_qc_genes=False, exclude_ensembl=False)
    assert {'MT-CO1', 'MALAT1', 'ENSG00000123456'} <= set(with_qc['gene_id'])
    with pytest.raises(ValueError):
        filter_all_markers(table.drop(columns=['pct_2']))
    with pytest.raises(ValueError):
        filter_all_markers(table, final_min_log2_fc=100)
    with pytest.raises(ValueError):
        filter_all_markers(table, adjusted_p_value_cutoff=0)
