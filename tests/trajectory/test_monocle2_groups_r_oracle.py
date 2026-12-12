'''R oracle: $SCTIDY_R_SCRIPTS_DIR/compare_monocle2_groups.R (sourced unchanged).

One synthetic CellDataSet (negbinomial.size, fixed seed counts, fixed Size_Factor,
fixed blind disp_func 0.15 + 1.2/q, known principal tree / projections / root) is
fed identically to R and to the native Python functions:

- compare_monocle2_groups, compare_monocle2_states, identify_monocle2_branch_genes,
  plot_monocle2_branch_volcano (prepared plotting table vs ggplot layers) and
  add_monocle2_custom_group, plus their R stop() branches (Python ValueError).

R runs twice in one session. ``default``: the installed monocle as is, whose
diff_test_helper hard-codes VGAM ``epsilon = 0.1``. ``tight``: the same wrapper
calls after a session-local substitution of that single constant by 1e-12, so
VGAM converges to the MLE the Python closed form / IRLS computes. Session-only
adapters (never written to disk or the installed namespace files): that epsilon,
and the igraph ``nei`` -> ``.nei`` symbol in buildBranchCellDataSet (igraph >= 2.1
removed ``nei``; identical to tests/trajectory/test_monocle2_beam_r_oracle.py).

Compared exactly: gene order, column order, strings, logicals, NA/NaN/Inf
positions, significant_genes order, group_info, parameters, R error branches.
Means/log2_fc: rtol 1e-12. p/q vs the tight run: atol 2e-7, rtol 1e-7 (the
tolerance of the historical BEAM VGAM epsilon=1e-12 evidence; observed errors
are recorded in RESULTS.json and are orders of magnitude smaller). Versus the
default run only the non-fit columns are asserted; the p/q gap caused by
epsilon = 0.1 is recorded, not asserted.
'''
from tests import _paths
from tests._monocle2_dplyr_shim import MONOCLE2_DPLYR_SHIM
import json
import os
from pathlib import Path
import subprocess

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from sctidy.trajectory.monocle2_beam import identify_monocle2_branch_genes
from sctidy.trajectory.monocle2_differential import (
    add_monocle2_custom_group,
    compare_monocle2_groups,
    compare_monocle2_states,
)
from sctidy.trajectory.monocle2_volcano_plotting import prepare_monocle2_branch_volcano

RSCRIPT = Path(_paths.RSCRIPT)
R_SOURCE = _paths.r_script('compare_monocle2_groups.R')
pytestmark = pytest.mark.skipif(not (RSCRIPT.is_file() and R_SOURCE.is_file()),
                                reason='reference Rscript or r_scripts/compare_monocle2_groups.R missing')

P_ATOL, P_RTOL, X_RTOL = 2e-7, 1e-7, 1e-12
DISPERSION = lambda q: 0.15 + 1.2 / q  # noqa: E731  (identical to the R disp_func)
GENES = ['trend', 'branch', 'down3', 'flat', 'zgrp', 'zero', 'low', 'g-dash']


_R_PARAMETER_KEYS = {'fold_change_threshold': 'fold_change_cutoff'}

def _fixture():
    vertex = ['r', 'a', 'j', 'b', 'c', 'd', 'e']
    per = 8
    near = np.repeat(vertex, per)
    ids = pd.Index([f'cell{i:02d}' for i in range(len(near))])
    pt = np.concatenate([np.linspace(lo, hi, per) for lo, hi in
                         [(2, 3), (4, 5), (6, 7), (8, 12), (13, 20), (8, 10), (11, 15)]])
    state = np.repeat([1, 1, 1, 2, 2, 3, 3], per)
    rng = np.random.default_rng(20261122)
    celltype = np.array(['A', 'B', 'C'])[rng.integers(0, 3, len(ids))]
    celltype[[0, 1, 24, 25, 40, 41]] = ['A', 'A', 'B', 'B', 'C', 'C']
    mu = np.vstack([3 + pt, 4 + 6 * (state == 2), 9 - 6 * (state == 3), np.full(len(ids), 6.),
                    np.where(state == 1, 0., 5.), np.zeros(len(ids)), np.zeros(len(ids)),
                    2 + (celltype == 'A') * 3.])
    counts = rng.negative_binomial(4, 4 / (4 + mu)).astype(int)
    counts[4, state == 1] = 0
    counts[5] = 0
    counts[6] = 0
    counts[6, 30] = 1
    x = pd.DataFrame(counts, index=GENES, columns=ids)
    sf = pd.Series(np.round(rng.uniform(.5, 1.8, len(ids)), 3), index=ids, name='Size_Factor')
    cells = pd.DataFrame({'Pseudotime': pt, 'State': state, 'celltype': celltype}, index=ids)
    t = dict(cells=cells, nodes=pd.DataFrame(index=vertex),
             edges=pd.DataFrame([('r', 'a'), ('a', 'j'), ('j', 'b'), ('b', 'c'),
                                 ('j', 'd'), ('d', 'e')], columns=['source', 'target']),
             projections=pd.DataFrame({'nearest_vertex': near}, index=ids),
             trajectory_graph={'principal_root': 'r', 'cell_root': ids[0]})
    return t, x, sf


def _metadata():
    t, x, sf = _fixture()
    meta = t['cells'].assign(Size_Factor=sf)
    return meta.iloc[np.random.default_rng(5).permutation(len(meta))]  # barcode alignment


VOLCANO = pd.DataFrame({
    'gene': ['v1', 'v2', 'v3', 'v4', 'v2', 'v6', 'v7', 'v8'],
    'log2_fc': [2.5, -1.2, 0.4, -3.0, 0.9, 0.55, -0.6, 1.0],
    'fdr': [0.0, 1e-4, 0.3, np.nan, 0.004, 0.02, 1.0, 0.04],
    'color_group': ['G1 (sig)', 'G2 (sig)', 'Not significant', 'Not significant',
                    'G1 (sig)', 'G1 (sig)', 'Not significant', 'G1 (sig)'],
    'significant': [True, True, False, False, True, True, False, True],
    'panel': ['p', 'q', 'p', 'q', 'p', 'q', 'p', 'q']})

R_SCRIPT = MONOCLE2_DPLYR_SHIM + r'''
suppressPackageStartupMessages({library(monocle); library(Biobase); library(igraph); library(jsonlite)})
p <- commandArgs(trailingOnly = TRUE)[1]
source("SOURCE")
x <- as.matrix(read.csv(file.path(p, "counts.csv"), row.names = 1, check.names = FALSE))
m <- read.csv(file.path(p, "cells.csv"), row.names = 1, check.names = FALSE, stringsAsFactors = FALSE)
m <- m[colnames(x), , drop = FALSE]
m$Pseudotime <- m$pseudotime
m$State <- factor(m$State)
f <- data.frame(gene_short_name = rownames(x), row.names = rownames(x))
cds <- newCellDataSet(x, phenoData = new("AnnotatedDataFrame", data = m),
  featureData = new("AnnotatedDataFrame", data = f), expressionFamily = negbinomial.size())
pData(cds)$Size_Factor <- m$Size_Factor
cds@dispFitInfo[["blind"]] <- list(disp_func = function(q) 0.15 + 1.2 / q)
cds@dim_reduce_type <- "DDRTree"
g <- graph_from_data_frame(read.csv(file.path(p, "edges.csv")), directed = FALSE,
                           vertices = c("r", "a", "j", "b", "c", "d", "e"))
minSpanningTree(cds) <- g
nearest <- matrix(match(m$nearest_vertex, V(g)$name), ncol = 1, dimnames = list(rownames(m), NULL))
cds@auxOrderingData[["DDRTree"]] <- list(root_cell = "ROOT", branch_points = c("j"),
  pr_graph_cell_proj_closest_vertex = nearest)
vol <- read.csv(file.path(p, "volcano.csv"), stringsAsFactors = FALSE, na.strings = "NA")

# Session-only adapter 1: igraph >= 2.1 removed nei(); replace exactly that symbol.
replace_symbol <- function(expr, from, to) {
  if (is.call(expr)) {
    if (identical(expr[[1]], as.name(from))) expr[[1]] <- as.name(to)
    for (i in seq_along(expr)[-1]) if (!is.null(expr[[i]])) expr[[i]] <- replace_symbol(expr[[i]], from, to)
  }
  expr
}
builder <- get("buildBranchCellDataSet", asNamespace("monocle"))
compat <- builder
body(compat) <- replace_symbol(body(compat), "nei", ".nei")
assignInNamespace("buildBranchCellDataSet", compat, ns = "monocle")

enc <- function(v) {
  if (is.factor(v)) v <- as.character(v)
  if (is.double(v)) { s <- sprintf("%.17g", v); s[is.na(v) & !is.nan(v)] <- NA; return(s) }
  v
}
frame <- function(df) list(columns = I(names(df)), nrow = nrow(df), data = lapply(as.list(df), function(v) I(enc(v))))
catch <- function(expr) tryCatch(expr, error = function(e) list(error = conditionMessage(e)))
q <- function(expr) suppressMessages(expr)
groups_out <- function(r) if (!is.null(r$error)) r else list(
  differential_result = frame(r$differential_result), significant_genes = frame(r$significant_genes),
  group_info = frame(r$group_info), comparison = r$comparison, parameters = r$parameters,
  names = I(names(r)), subset_cells = I(colnames(r$cds_subset)))
volcano_out <- function(pl) {
  if (!is.null(pl$error)) return(pl)
  geoms <- vapply(pl$layers, function(l) class(l$geom)[1], "")
  rep <- which(geoms == "GeomTextRepel")
  d <- pl$data
  list(gene = d$gene, plot_qval = enc(d$plot_qval), neg_log10 = enc(-log10(d$plot_qval)),
       label_genes = I(pl$layers[[rep[1]]]$data$gene),
       highlights = lapply(unname(rep[-1]), function(i) list(gene = I(pl$layers[[i]]$data$gene),
                                                   colour = pl$layers[[i]]$aes_params$colour)),
       hline = I(enc(pl$layers[[which(geoms == "GeomHline")]]$data$yintercept)),
       x_label = pl$labels$x, palette = as.list(pl$scales$get_scales("colour")$palette(3)),
       facet_levels = if (".plot_facet" %in% names(d)) I(levels(d$.plot_facet)) else NULL,
       facet_values = if (".plot_facet" %in% names(d)) I(as.character(d$.plot_facet)) else NULL)
}

run_cases <- function() {
  out <- list()
  out$g_default <- groups_out(catch(q(compare_monocle2_groups(cds, c("A", "1"), c("B", "2")))))
  out$g_named <- groups_out(catch(q(compare_monocle2_groups(cds, c("C", "3"), c("A", "1"),
    group_1_name = "late C", group_2_name = "early A", fold_change_threshold = 1.2,
    adjusted_p_value_cutoff = 0.2, pseudocount = 0))))
  out$g_cross <- groups_out(catch(q(compare_monocle2_groups(cds, c("B", "2"), c("B", "3"),
    adjusted_p_value_cutoff = 1))))
  out$s_default <- catch(frame(q(compare_monocle2_states(cds, c(1, 2)))))
  out$s_subset <- catch(frame(q(compare_monocle2_states(cds, c("3", "1"),
    gene_ids = c("low", "branch", "absent", "branch", "zgrp", "zero"), group_1_name = "S3",
    group_2_name = "S1", adjusted_p_value_cutoff = 0.05, pseudocount = 0.5,
    fold_change_threshold = 2))))
  out$i_default <- catch(frame(q(identify_monocle2_branch_genes(cds, 1, c(2, 3)))))
  out$i_subset <- catch(frame(q(identify_monocle2_branch_genes(cds, 1, c("3", "2"),
    gene_ids = c("down3", "branch", "absent", "trend"), group_1_name = "B3", group_2_name = "B2",
    pseudocount = 1, adjusted_p_value_cutoff = 0.05))))
  out
}

static_cases <- function() {
  out <- list()
  out$v_plain <- volcano_out(catch(plot_monocle2_branch_volcano(vol, "G1", "G2",
    highlighted_genes = list(c("v3", "purple"), c("ghost", "orange")),
    fold_change_threshold = 1.5, adjusted_p_value_cutoff = 0.05)))
  out$v_facet <- volcano_out(catch(plot_monocle2_branch_volcano(vol, "G1", "G2",
    highlighted_genes = list(c("v2", "#00aa00")), fold_change_threshold = 2,
    adjusted_p_value_cutoff = 0.01, facet_column = "panel")))
  vf <- vol; vf$panel <- factor(vf$panel, levels = c("unused", "q", "p"))
  out$v_factor <- volcano_out(catch(plot_monocle2_branch_volcano(vf, "G1", "G2", facet_column = "panel")))
  tr <- list(cds = cds, other = 1)
  r <- catch(q(add_monocle2_custom_group(tr, c("1" = "early", "3" = "late"))))
  out$c_default <- if (is.null(r$error)) list(values = I(pData(r$cds)$custom_group), names = I(names(r))) else r
  r <- catch(q(add_monocle2_custom_group(tr, c("2" = "mid"), output_column = "State",
                                         default_group_label = "other")))
  out$c_label <- if (is.null(r$error)) list(values = I(pData(r$cds)$State), names = I(names(r))) else r
  cds_na <- cds; pData(cds_na)$State[3] <- NA
  e <- list()
  e$g_same <- catch(compare_monocle2_groups(cds, c("A", "1"), c("A", "1")))
  e$g_empty <- catch(compare_monocle2_groups(cds, c("A", "9"), c("B", "2")))
  e$g_overlap_name <- catch(compare_monocle2_groups(cds, c("A", "1"), c("B", "2"), group_1_name = "x", group_2_name = "x"))
  e$g_fc <- catch(compare_monocle2_groups(cds, c("A", "1"), c("B", "2"), fold_change_threshold = 0.9))
  e$g_cut0 <- catch(compare_monocle2_groups(cds, c("A", "1"), c("B", "2"), adjusted_p_value_cutoff = 0))
  e$g_cut2 <- catch(compare_monocle2_groups(cds, c("A", "1"), c("B", "2"), adjusted_p_value_cutoff = 1.5))
  e$g_pc <- catch(compare_monocle2_groups(cds, c("A", "1"), c("B", "2"), pseudocount = -1))
  e$g_column <- catch(compare_monocle2_groups(cds, c("A", "1"), c("B", "2"), cell_type_column = "absent"))
  e$g_len <- catch(compare_monocle2_groups(cds, c("A", "1", "x"), c("B", "2")))
  e$g_na <- catch(compare_monocle2_groups(cds, c("A", NA), c("B", "2")))
  e$s_same <- catch(compare_monocle2_states(cds, c(2, "2")))
  e$s_empty <- catch(compare_monocle2_states(cds, c(1, 9)))
  e$s_genes <- catch(compare_monocle2_states(cds, c(1, 2), gene_ids = c("absent")))
  e$s_gene_na <- catch(compare_monocle2_states(cds, c(1, 2), gene_ids = c("trend", NA)))
  e$s_minexpr <- catch(compare_monocle2_states(cds, c(1, 2), gene_detection_minimum_expression = -1))
  e$s_column <- catch(compare_monocle2_states(cds, c(1, 2), state_column = "absent"))
  e$i_same <- catch(identify_monocle2_branch_genes(cds, 1, c(2, "2")))
  e$i_empty <- catch(identify_monocle2_branch_genes(cds, 1, c(2, 9)))
  e$i_genes <- catch(identify_monocle2_branch_genes(cds, 1, c(2, 3), gene_ids = c("absent")))
  e$i_bp <- catch(identify_monocle2_branch_genes(cds, 0, c(2, 3)))
  e$v_same <- catch(plot_monocle2_branch_volcano(vol, "G1", "G1"))
  e$v_q <- catch({v <- vol; v$qval[1] <- 1.5; plot_monocle2_branch_volcano(v, "G1", "G2")})
  e$v_sig <- catch({v <- vol; v$significant[1] <- NA; plot_monocle2_branch_volcano(v, "G1", "G2")})
  e$v_fc <- catch({v <- vol; v$log2_fc[1] <- Inf; plot_monocle2_branch_volcano(v, "G1", "G2")})
  e$v_missing <- catch(plot_monocle2_branch_volcano(vol[, -2], "G1", "G2"))
  e$v_highlight <- catch(plot_monocle2_branch_volcano(vol, "G1", "G2", highlighted_genes = list(c("v1"))))
  e$v_facet <- catch(plot_monocle2_branch_volcano(vol, "G1", "G2", facet_column = "absent"))
  e$c_overwrite <- catch(q(add_monocle2_custom_group(tr, c("1" = "a"), output_column = "celltype", overwrite = FALSE)))
  e$c_na <- catch(q(add_monocle2_custom_group(list(cds = cds_na), c("1" = "a"))))
  e$c_column <- catch(q(add_monocle2_custom_group(tr, c("1" = "a"), state_column = "absent")))
  e$c_empty_label <- catch(q(add_monocle2_custom_group(tr, c("1" = ""))))
  out$errors <- lapply(e, function(v) if (is.list(v) && !is.null(v$error)) v$error else "NO ERROR")
  out
}

helper <- get("diff_test_helper", asNamespace("monocle"))
deparsed <- paste(deparse(helper), collapse = "\n")
info <- list(versions = c(R.version.string, paste("monocle", packageVersion("monocle")),
                          paste("VGAM", packageVersion("VGAM")), paste("igraph", packageVersion("igraph")),
                          paste("ggplot2", packageVersion("ggplot2"))),
             helper_epsilon_0.1_calls = lengths(regmatches(deparsed, gregexpr("epsilon = 0.1", deparsed))))
default <- run_cases()
static <- static_cases()
replace_epsilon <- function(expr) {
  if (is.call(expr)) {
    if (!is.null(names(expr)) && "epsilon" %in% names(expr) && identical(expr[["epsilon"]], 0.1)) expr[["epsilon"]] <- 1e-12
    for (i in seq_along(expr)[-1]) if (!is.null(expr[[i]])) expr[[i]] <- replace_epsilon(expr[[i]])
  }
  expr
}
tight_helper <- helper
body(tight_helper) <- replace_epsilon(body(helper))
tight_deparsed <- paste(deparse(tight_helper), collapse = "\n")
info$tight_epsilon_1e12_calls <- lengths(regmatches(tight_deparsed, gregexpr("epsilon = 1e-12", tight_deparsed)))
info$tight_epsilon_0.1_calls <- lengths(regmatches(tight_deparsed, gregexpr("epsilon = 0.1", tight_deparsed)))
assignInNamespace("diff_test_helper", tight_helper, ns = "monocle")
tight <- run_cases()
writeLines(toJSON(list(info = info, default = default, tight = tight, static = static),
                  na = "null", auto_unbox = TRUE, digits = NA, null = "null"), file.path(p, "out.json"))
'''


def _write_inputs(path):
    t, x, sf = _fixture()
    x.to_csv(path / 'counts.csv')
    # R input keeps a lowercase copy for the oracle's m$Pseudotime <- m$pseudotime.
    t['cells'].assign(Size_Factor=sf, nearest_vertex=t['projections'].nearest_vertex,
                      pseudotime=t['cells'].Pseudotime).to_csv(
        path / 'cells.csv', float_format='%.17g')
    t['edges'].to_csv(path / 'edges.csv', index=False)
    # R reads the monocle column name qval; scTidy calls it fdr.
    VOLCANO.assign(significant=VOLCANO.significant.map({True: 'TRUE', False: 'FALSE'})).rename(
        columns={'fdr': 'qval'}).to_csv(
        path / 'volcano.csv', index=False, na_rep='NA', float_format='%.17g')
    return t


@pytest.fixture(scope='module')
def oracle(tmp_path_factory):
    root = os.environ.get('SCTIDY_MONOCLE2_GROUPS_ORACLE_DIR')
    path = Path(root) if root else tmp_path_factory.mktemp('monocle2-groups-r-oracle')
    path.mkdir(parents=True, exist_ok=True)
    t = _write_inputs(path)
    script = path / 'oracle.R'
    script.write_text(R_SCRIPT.replace('SOURCE', str(R_SOURCE)).replace('ROOT', t['trajectory_graph']['cell_root']))
    run = subprocess.run([str(RSCRIPT), '--vanilla', str(script), str(path)], text=True,
                         capture_output=True, timeout=600,
                         env={**os.environ, 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1'})
    (path / 'R-oracle.log').write_text(run.stdout + run.stderr)
    assert run.returncode == 0, run.stderr[-3000:]
    out = json.loads((path / 'out.json').read_text())
    info = out['info']
    # The adapter must have replaced every and only the hard-coded epsilon = 0.1.
    assert info['helper_epsilon_0.1_calls'] == info['tight_epsilon_1e12_calls'] > 0
    assert info['tight_epsilon_0.1_calls'] == 0
    report = {'info': info, 'cases': {}}
    yield out, report
    (path / 'RESULTS.json').write_text(json.dumps(report, indent=2, default=float) + '\n')


def _num(values):
    return np.array([np.nan if v is None else float(v) for v in values], dtype=float)


def _frame(r):
    df = pd.DataFrame({c: r['data'][c] for c in r['columns']}) if r['nrow'] else pd.DataFrame(columns=r['columns'])
    return df


def _assert_num(py, r, rtol=X_RTOL, atol=0.):
    py, r = np.asarray(py, dtype=float), _num(r)
    np.testing.assert_array_equal(np.isnan(py), np.isnan(r))
    np.testing.assert_array_equal(np.isinf(py), np.isinf(r))
    finite = np.isfinite(r)
    np.testing.assert_allclose(py[finite], r[finite], rtol=rtol, atol=atol)
    np.testing.assert_array_equal(np.sign(py[np.isinf(r)]), np.sign(r[np.isinf(r)]))


def _p_gap(py, r):
    py, r = np.asarray(py, dtype=float), _num(r)
    ok = np.isfinite(py) & np.isfinite(r)
    return float(np.max(np.abs(py[ok] - r[ok]))) if ok.any() else 0.


STRING_COLUMNS = {'status', 'family', 'preferred_group', 'color_group'}
FIT_COLUMNS = {'p_value', 'fdr', 'significant', 'color_group'}  # depend on the VGAM fit
R_TO_PY = {'pval': 'p_value', 'qval': 'fdr'}  # R monocle names -> scTidy names


def _compare_table(py, r, *, tight, extra_r=()):
    """Exact strings/logicals/order; X_RTOL means/FC; p/q tolerance on the tight run only."""
    rf = _frame(r).rename(columns=R_TO_PY)
    shared = [R_TO_PY.get(c, c) for c in r['columns'] if c not in extra_r]
    assert [c for c in py.columns if c in shared] == shared  # same relative column order
    assert py['gene'].tolist() == rf['gene'].tolist()
    gaps = {}
    for col in shared[1:]:
        if not tight and col in FIT_COLUMNS:
            if col in ('p_value', 'fdr'):
                gaps[f'{col}_max_abs_gap'] = _p_gap(py[col], rf[col])
            else:
                gaps[f'{col}_mismatches'] = int(sum(a != b for a, b in zip(py[col], rf[col])))
        elif col in ('p_value', 'fdr'):
            _assert_num(py[col], rf[col], rtol=P_RTOL, atol=P_ATOL)
            gaps[f'{col}_max_abs_error'] = _p_gap(py[col], rf[col])
        elif col in STRING_COLUMNS or col == 'significant':
            want = rf[col].tolist()
            if col == 'family':  # R family name -> scTidy value name
                want = [{'negbinomial.size': 'negbinomial_size'}.get(v, v) for v in want]
            assert py[col].tolist() == want, col
        else:
            _assert_num(py[col], rf[col])
    return gaps


GROUP_CASES = {
    'g_default': dict(group_1=('A', 1), group_2=('B', '2')),
    'g_named': dict(group_1=('C', 3), group_2=('A', 1), group_1_name='late C', group_2_name='early A',
                    fold_change_cutoff=1.2, adjusted_p_value_cutoff=0.2, pseudocount=0),
    'g_cross': dict(group_1=('B', 2), group_2=('B', 3), adjusted_p_value_cutoff=1),
}


@pytest.mark.parametrize('run', ['tight', 'default'])
@pytest.mark.parametrize('case', GROUP_CASES)
def test_compare_monocle2_groups_matches_r(oracle, case, run):
    out, report = oracle
    t, x, sf = _fixture()
    meta = _metadata()
    saved = meta.copy(deep=True), x.copy(deep=True)
    py = compare_monocle2_groups(x, meta, size_factors=meta.Size_Factor, dispersion_function=DISPERSION,
                                 **GROUP_CASES[case])
    pd.testing.assert_frame_equal(meta, saved[0])
    pd.testing.assert_frame_equal(x, saved[1])
    r = out[run][case]
    assert 'error' not in r, r
    # R list keys, minus the duplicated cds_subset object (replaced by its cell IDs).
    assert set(r['names']) - {'cds_subset'} == set(py) - {'subset_cell_ids'}
    assert py['subset_cell_ids'] == r['subset_cells']
    gaps = _compare_table(py['differential_result'], r['differential_result'],
                          tight=run == 'tight', extra_r=('gene_short_name',))
    gi = _frame(r['group_info'])
    assert py['group_info'].columns.tolist() == r['group_info']['columns']
    assert py['group_info'].group.tolist() == gi.group.tolist()
    assert [str(v) for v in py['group_info'].cell_type] == gi.cell_type.tolist()
    assert [str(v) for v in py['group_info'].state] == gi.state.tolist()
    assert py['group_info'].cells.tolist() == gi.cells.tolist()
    assert py['comparison'] == r['comparison']
    # Record key renamed in scTidy (2026-12-01); the R source keeps its own name.
    rparams = {_R_PARAMETER_KEYS.get(k, k): v for k, v in r['parameters'].items()}
    assert list(py['parameters']) == list(rparams)
    for k, v in rparams.items():
        assert py['parameters'][k] == (float(v) if not isinstance(v, str) else v)
    sig = py['significant_genes']
    if run == 'tight':
        rs = _frame(r['significant_genes'])
        assert sig.gene.tolist() == (rs.gene.tolist() if r['significant_genes']['nrow'] else [])
        assert sig.significant.all()
    else:
        gaps['significant_genes_equal'] = sig.gene.tolist() == (
            _frame(r['significant_genes']).gene.tolist() if r['significant_genes']['nrow'] else [])
    report['cases'][f'{case}-{run}'] = gaps


STATE_CASES = {
    's_default': dict(state_values=[1, 2]),
    's_subset': dict(state_values=['3', 1], genes=['low', 'branch', 'absent', 'branch', 'zgrp', 'zero'],
                     group_1_name='S3', group_2_name='S1', adjusted_p_value_cutoff=0.05,
                     pseudocount=0.5, fold_change_cutoff=2),
}


@pytest.mark.parametrize('run', ['tight', 'default'])
@pytest.mark.parametrize('case', STATE_CASES)
def test_compare_monocle2_states_matches_r(oracle, case, run):
    out, report = oracle
    t, x, sf = _fixture()
    meta = _metadata()
    py = compare_monocle2_states(x, meta, size_factors=meta.Size_Factor, dispersion_function=DISPERSION,
                                 **STATE_CASES[case])
    r = out[run][case]
    assert 'error' not in r, r
    assert py.columns.tolist() == [R_TO_PY.get(c, c) for c in r['columns']]
    report['cases'][f'{case}-{run}'] = _compare_table(py, r, tight=run == 'tight')


BRANCH_CASES = {
    'i_default': dict(state_values=[2, 3]),
    'i_subset': dict(state_values=['3', 2], genes=['down3', 'branch', 'absent', 'trend'],
                     group_names=['B3', 'B2'], pseudocount=1, adjusted_p_value_cutoff=0.05),
}


@pytest.mark.parametrize('run', ['tight', 'default'])
@pytest.mark.parametrize('case', BRANCH_CASES)
def test_identify_monocle2_branch_genes_matches_r(oracle, case, run):
    out, report = oracle
    t, x, sf = _fixture()
    py = identify_monocle2_branch_genes(t, x, size_factors=sf, dispersion_function=DISPERSION,
                                        branch_point=1, **BRANCH_CASES[case])
    r = out[run][case]
    assert 'error' not in r, r
    assert py.columns.tolist() == [R_TO_PY.get(c, c) for c in r['columns']]
    report['cases'][f'{case}-{run}'] = _compare_table(py, r, tight=run == 'tight')


VOLCANO_CASES = {
    'v_plain': dict(highlighted_genes=[['v3', 'purple'], ['ghost', 'orange']],
                    fold_change_cutoff=1.5, adjusted_p_value_cutoff=0.05),
    'v_facet': dict(highlighted_genes=[['v2', '#00aa00']], fold_change_cutoff=2,
                    adjusted_p_value_cutoff=0.01, facet_column='panel'),
    'v_factor': dict(facet_column='panel'),
}


@pytest.mark.parametrize('case', VOLCANO_CASES)
def test_prepare_monocle2_branch_volcano_matches_r_layers(oracle, case):
    out, report = oracle
    table = VOLCANO.copy()
    if case == 'v_factor':
        table['panel'] = pd.Categorical(table.panel, categories=['unused', 'q', 'p'])
    py = prepare_monocle2_branch_volcano(table, 'G1', 'G2', **VOLCANO_CASES[case])
    r = out['static'][case]
    assert 'error' not in r, r
    assert py.gene.tolist() == r['gene']
    _assert_num(py.plot_fdr, r['plot_qval'], rtol=0)
    _assert_num(py.neg_log10_fdr, r['neg_log10'], rtol=1e-15)
    assert py.gene[py.label_selected].tolist() == r['label_genes']
    present = [h for h in py.attrs['highlighted_genes'] if h in set(py.gene)]
    assert [{'gene': py.gene[py.gene.eq(g)].tolist(), 'colour': py.attrs['highlighted_genes'][g]}
            for g in present] == r['highlights']
    _assert_num([-np.log10(py.attrs['adjusted_p_value_cutoff'])], r['hline'], rtol=1e-15)
    assert f"log2 Fold Change ({py.attrs['group_1_name']} / {py.attrs['group_2_name']})" == r['x_label']
    assert py.attrs['volcano_palette'] == r['palette']
    if r['facet_levels'] is None:
        assert 'facet_value' not in py
    else:
        assert py.facet_value.cat.categories.tolist() == r['facet_levels']
        assert py.facet_value.astype(str).tolist() == r['facet_values']
    report['cases'][case] = 'exact'


@pytest.mark.parametrize('case', ['c_default', 'c_label'])
def test_add_monocle2_custom_group_matches_r(oracle, case):
    out, report = oracle
    meta = _metadata()
    a = ad.AnnData(X=np.zeros((len(meta), 1)), obs=meta.copy())
    kwargs = {'c_default': dict(state_to_group={'1': 'early', '3': 'late'}),
              'c_label': dict(state_to_group={'2': 'mid'}, output_column='State',
                              default_group_label='other')}[case]
    res = add_monocle2_custom_group({'cds': a, 'other': 1}, **kwargs)
    r = out['static'][case]
    assert 'error' not in r, r
    assert set(res) == set(r['names'])
    t, x, sf = _fixture()
    column = kwargs.get('output_column', 'custom_group')
    assert res['cds'].obs.loc[x.columns, column].astype(str).tolist() == r['values']
    assert column not in a.obs or a.obs[column].equals(meta[column])
    report['cases'][case] = 'exact'


def _error_calls():
    t, x, sf = _fixture()
    meta = _metadata()
    sfm = meta.Size_Factor
    base = dict(size_factors=sfm, dispersion_function=DISPERSION)
    grp = lambda **kw: compare_monocle2_groups(x, meta, **{**base, **dict(group_1=('A', 1), group_2=('B', 2)), **kw})  # noqa: E731
    st = lambda **kw: compare_monocle2_states(x, meta, **{**base, 'state_values': [1, 2], **kw})  # noqa: E731
    br = lambda **kw: identify_monocle2_branch_genes(  # noqa: E731
        t, x, size_factors=sf, dispersion_function=DISPERSION, **{'state_values': [2, 3], **kw})
    vol = lambda table=VOLCANO, g2='G2', **kw: prepare_monocle2_branch_volcano(table, 'G1', g2, **kw)  # noqa: E731
    na_meta = meta.copy()
    na_meta.loc[x.columns[2], 'State'] = np.nan
    cg = lambda obs=meta, **kw: add_monocle2_custom_group(  # noqa: E731
        {'cds': ad.AnnData(X=np.zeros((len(obs), 1)), obs=obs.copy())}, **{'state_to_group': {'1': 'a'}, **kw})
    return {
        'g_same': lambda: grp(group_1=('A', '1'), group_2=('A', 1)),
        'g_empty': lambda: grp(group_1=('A', 9)),
        'g_overlap_name': lambda: grp(group_1_name='x', group_2_name='x'),
        'g_fc': lambda: grp(fold_change_cutoff=0.9),
        'g_cut0': lambda: grp(adjusted_p_value_cutoff=0),
        'g_cut2': lambda: grp(adjusted_p_value_cutoff=1.5),
        'g_pc': lambda: grp(pseudocount=-1),
        'g_column': lambda: grp(cell_type_column='absent'),
        'g_len': lambda: grp(group_1=('A', 1, 'x')),
        'g_na': lambda: grp(group_1=('A', None)),
        's_same': lambda: st(state_values=[2, '2']),
        's_empty': lambda: st(state_values=[1, 9]),
        's_genes': lambda: st(genes=['absent']),
        's_gene_na': lambda: st(genes=['trend', None]),
        's_minexpr': lambda: st(gene_detection_minimum_expression=-1),
        's_column': lambda: st(state_column='absent'),
        'i_same': lambda: br(state_values=[2, '2']),
        'i_empty': lambda: br(state_values=[2, 9]),
        'i_genes': lambda: br(genes=['absent']),
        'i_bp': lambda: br(branch_point=0),
        'v_same': lambda: vol(g2='G1'),
        'v_q': lambda: vol(VOLCANO.assign(fdr=[1.5] + VOLCANO.fdr.tolist()[1:])),
        'v_sig': lambda: vol(VOLCANO.assign(significant=pd.Series([None] + VOLCANO.significant.tolist()[1:],
                                                                  dtype=object))),
        'v_fc': lambda: vol(VOLCANO.assign(log2_fc=[np.inf] + VOLCANO.log2_fc.tolist()[1:])),
        'v_missing': lambda: vol(VOLCANO.drop(columns='log2_fc')),
        'v_highlight': lambda: vol(highlighted_genes=[['v1']]),
        'v_facet': lambda: vol(facet_column='absent'),
        'c_overwrite': lambda: cg(output_column='celltype', overwrite=False),
        'c_na': lambda: cg(obs=na_meta),
        'c_column': lambda: cg(state_column='absent'),
        'c_empty_label': lambda: cg(state_to_group={'1': ''}),
    }


def test_r_error_branches_raise_in_python(oracle):
    out, report = oracle
    r = out['static']['errors']
    calls = _error_calls()
    assert set(calls) == set(r)
    for name, call in calls.items():
        assert r[name] != 'NO ERROR', name
        with pytest.raises(ValueError):
            call()
    report['cases']['errors'] = {k: v for k, v in r.items()}
