"""Opt-in R oracle: NicheNet port vs nichenetr 2.2.1.1 (commit 66f90d5) + Seurat 6.0.1 (R 4.6.2).

Runs nichenetr on the synthetic expression (tests/_nichenet_data.py) and the
bundled synthetic prior (tests/fixtures/nichenet) and compares every table:
nichenet_seuratobj_aggregate in three settings (defaults; sender list +
geneset 'up' + custom thresholds; sender 'undefined'), direct
predict_ligand_activities (tied and constant predictions, genes missing from
the prior), ligand-target/receptor links, prepare_ligand_target_visualization,
sender log fold changes, generate_info_tables (case_control and
one_condition) and generate_prioritization_tables (default, custom weights and
one_condition). Row order, ties, labels and NA positions must be identical and
numbers agree to 1e-10 (absolute). nichenetr's make.names() is applied to the
Python labels where R applies it.

The reference R environment has presto 1.1.0 (and limma 4.0.0), so Seurat
6.0.1 WilcoxDETest (test.use = "wilcox", limma = FALSE) calls
presto::wilcoxauc, the implementation the port follows (checked with trace()
on 2026-11-30: every FindMarkers call of the compared tables went through
presto, none through wilcox.test or limma::rankSumTestWithCorrelation; limma is
reached only through nichenetr's internal wilcoxGST metric, which
predict_ligand_activities drops). Every compared group has >= 60 cells with
tied zeros, so an R environment without presto (wilcox.test with the same tie-
and continuity-corrected normal approximation) agrees within the tolerance.

Enable with SCTIDY_RUN_R_ORACLES=1.
"""
import re
import shutil
import subprocess

from tests import _paths
import numpy as np
import pandas as pd
import pytest
from scipy import io, sparse

from tests import r_oracle_switch
from tests._nichenet_data import FIXTURE, synthetic_expression, synthetic_prior
from sctidy.communication import nichenet as nn

pytestmark = pytest.mark.skipif(not r_oracle_switch.opt_in(), reason=r_oracle_switch.reason())
TOL = 1e-10
REPORT = {}

ORACLE = r'''
# NicheNet oracle: nichenetr 2.2.1.1 + Seurat on synthetic inputs written by the test.
args <- commandArgs(trailingOnly = TRUE)
inp <- args[1]; out <- args[2]
suppressPackageStartupMessages({library(Seurat); library(nichenetr); library(dplyr); library(tidyr); library(Matrix)})
options(Seurat.presto.wilcox.msg = FALSE, warn = 1)
num <- function(df) { df <- as.data.frame(df)
  for (c in names(df)) if (is.double(df[[c]])) df[[c]] <- ifelse(is.na(df[[c]]), NA, sprintf("%.17g", df[[c]]))
  df }
w <- function(df, name) write.csv(num(df), file.path(out, paste0(name, ".csv")), row.names = FALSE, na = "NA")
wm <- function(m, name) { if (is.null(m)) { writeLines("NULL", file.path(out, paste0(name, ".csv"))); return(invisible()) }
  df <- data.frame(row = rownames(m), num(as.data.frame(m, optional = TRUE)), check.names = FALSE)
  write.csv(df, file.path(out, paste0(name, ".csv")), row.names = FALSE, na = "NA") }
wl <- function(x, name) writeLines(as.character(x), file.path(out, paste0(name, ".txt")))

x <- readMM(file.path(inp, "data.mtx")); x <- as(x, "CsparseMatrix")
genes <- readLines(file.path(inp, "genes.txt")); meta <- read.csv(file.path(inp, "obs.csv"), row.names = 1)
dimnames(x) <- list(genes, rownames(meta))
obj <- CreateSeuratObject(counts = x, meta.data = meta)
LayerData(obj, assay = "RNA", layer = "data") <- x
obj$celltype <- factor(obj$celltype, levels = c("Bcell", "Mono", "Tcell"))
Idents(obj) <- obj$celltype

ltm <- as.matrix(read.csv(file.path(inp, "ligand_target_matrix.csv"), row.names = 1, check.names = FALSE))
lr_network <- as_tibble(read.csv(file.path(inp, "lr_network.csv"), stringsAsFactors = FALSE, check.names = FALSE))
lr_sig <- as_tibble(read.csv(file.path(inp, "lr_sig.csv"), stringsAsFactors = FALSE, check.names = FALSE))
weighted_networks <- list(lr_sig = lr_sig, gr = lr_sig[0, ])

cases <- list(
  default = list(),
  custom = list(sender = c("Bcell", "Mono"), geneset = "up", expression_pct = 0.2, lfc_cutoff = 0.3,
                top_n_ligands = 5, top_n_targets = 40, cutoff_visualization = 0.25),
  undefined = list(sender = "undefined", top_n_targets = 60))
for (key in names(cases)) {
  res <- do.call(nichenet_seuratobj_aggregate, c(list(seurat_obj = obj, receiver = "Tcell",
    condition_colname = "condition", condition_oi = "stim", condition_reference = "ctrl",
    ligand_target_matrix = ltm, lr_network = lr_network, weighted_networks = weighted_networks,
    verbose = FALSE), cases[[key]]))
  w(res$ligand_activities, paste0(key, "_ligand_activities"))
  wl(res$top_ligands, paste0(key, "_top_ligands")); wl(res$top_targets, paste0(key, "_top_targets"))
  wl(res$top_receptors, paste0(key, "_top_receptors"))
  wl(res$geneset_oi, paste0(key, "_geneset_oi")); wl(res$background_expressed_genes, paste0(key, "_background"))
  wm(res$ligand_target_matrix, paste0(key, "_ligand_target_matrix"))
  w(res$ligand_target_df, paste0(key, "_ligand_target_df"))
  wm(res$ligand_receptor_matrix, paste0(key, "_ligand_receptor_matrix"))
  w(res$ligand_receptor_df, paste0(key, "_ligand_receptor_df"))
  if (!is.null(res$ligand_differential_expression_heatmap)) {
    d <- res$ligand_differential_expression_heatmap$data
    w(d, paste0(key, "_lfc_long"))
  }
}

# direct ports: activities with ties, Inf and a constant column
ltm2 <- ltm; ltm2[, "L07"] <- 0.002
geneset <- c(paste0("G", sprintf("%03d", 1:25)), "NOTINPRIOR")
background <- c(paste0("G", sprintf("%03d", 1:150)), "R01", "L01", "NOTINPRIOR2")
lig <- c("L01", "L02", "L03", "L04", "L07", "HLA-Q", "L05")
act <- predict_ligand_activities(geneset, background, ltm2, lig)
w(act, "direct_activities")
links <- lapply(lig[lig != "L07"], get_weighted_ligand_target_links, geneset = geneset, ligand_target_matrix = ltm, n = 25) %>% bind_rows()
w(links, "direct_links")
links2 <- links %>% drop_na()
vis <- prepare_ligand_target_visualization(links2, ltm, cutoff = 0.25)
wm(vis, "direct_vis")
lrl <- get_weighted_ligand_receptor_links(c("L01", "L02", "L03", "HLA-Q"), c("R01", "R02", "R04", "R06"), lr_network, lr_sig)
w(lrl, "direct_lr_links")

# v2 prioritization
res <- nichenet_seuratobj_aggregate(seurat_obj = obj, receiver = "Tcell", condition_colname = "condition",
  condition_oi = "stim", condition_reference = "ctrl", ligand_target_matrix = ltm, lr_network = lr_network,
  weighted_networks = weighted_networks, verbose = FALSE)
expressed_receptors <- intersect(unique(lr_network$to), get_expressed_genes("Tcell", obj, 0.10))
potential <- res$ligand_activities$test_ligand
lr_f <- lr_network %>% filter(from %in% potential & to %in% expressed_receptors) %>% select(from, to)
w(lr_f, "lr_network_filtered")
info <- generate_info_tables(obj, celltype_colname = "celltype", senders_oi = c("Bcell", "Mono"),
  receivers_oi = "Tcell", lr_network_filtered = lr_f, condition_colname = "condition",
  condition_oi = "stim", condition_reference = "ctrl", scenario = "case_control")
w(info$sender_receiver_de, "info_de"); w(info$sender_receiver_info, "info_expr"); w(info$lr_condition_de, "info_cond")
p_default <- generate_prioritization_tables(info$sender_receiver_info, info$sender_receiver_de,
  res$ligand_activities, info$lr_condition_de, scenario = "case_control")
w(p_default, "prior_default")
weights <- c("de_ligand" = 1, "de_receptor" = 0.5, "activity_scaled" = 2, "exprs_ligand" = 1,
             "exprs_receptor" = 0, "ligand_condition_specificity" = 0.5, "receptor_condition_specificity" = 0)
p_custom <- generate_prioritization_tables(info$sender_receiver_info, info$sender_receiver_de,
  res$ligand_activities %>% select(-rank), info$lr_condition_de, prioritizing_weights = weights)
w(p_custom, "prior_custom")
info1 <- generate_info_tables(obj, celltype_colname = "celltype", senders_oi = c("Bcell", "Mono"),
  receivers_oi = "Tcell", lr_network_filtered = lr_f, scenario = "one_condition")
w(info1$sender_receiver_de, "info1_de"); w(info1$sender_receiver_info, "info1_expr")
p_one <- generate_prioritization_tables(info1$sender_receiver_info, info1$sender_receiver_de,
  res$ligand_activities, scenario = "one_condition")
w(p_one, "prior_one")
writeLines("ok", file.path(out, "DONE"))
'''

CASES = {
    'default': {},
    'custom': dict(sender=['Bcell', 'Mono'], regulation='up', expression_pct=0.2, log2_fc_cutoff=0.3,
                   top_n_ligands=5, top_n_targets=40, cutoff_visualization=0.25),
    'undefined': dict(sender='undefined', top_n_targets=60),
}
RUN = dict(source='X', groupby='celltype', receiver='Tcell', condition_column='condition',
           condition_oi='stim', condition_reference='ctrl', species='human')


def make_names(value):
    """R make.names() for the gene/ligand labels used here."""
    value = re.sub(r'[^A-Za-z0-9._]', '.', str(value))
    return value if re.match(r'^([A-Za-z]|\.(?![0-9]))', value) else 'X' + value


@pytest.fixture(scope='module')
def oracle(tmp_path_factory):
    work = tmp_path_factory.mktemp('nichenet_oracle')
    inp, out = work / 'in', work / 'out'
    inp.mkdir()
    out.mkdir()
    a = synthetic_expression()
    io.mmwrite(str(inp / 'data.mtx'), sparse.csc_matrix(a.X.T), precision=17)
    (inp / 'genes.txt').write_text('\n'.join(a.var_names) + '\n')
    a.obs.to_csv(inp / 'obs.csv')
    for name in ('ligand_target_matrix.csv', 'lr_network.csv', 'lr_sig.csv'):
        shutil.copy(FIXTURE / name, inp / name)
    script = work / 'oracle.R'
    script.write_text(ORACLE)
    proc = subprocess.run([_paths.RSCRIPT, '--vanilla', str(script), str(inp), str(out)],
                          capture_output=True, text=True, timeout=900)
    assert proc.returncode == 0 and (out / 'DONE').exists(), proc.stderr[-3000:]
    prior = synthetic_prior()
    prior['weighted_networks'] = {'lr_sig': prior['weighted_networks']['lr_sig']}
    return a, prior, out


def _table(out, name):
    path = out / f'{name}.csv'
    if path.read_text().strip() == 'NULL':
        return None
    return pd.read_csv(path, float_precision='round_trip')


def _lines(out, name):
    return (out / f'{name}.txt').read_text().split('\n')[:-1]


# Compared under nichenetr's own column names (scTidy renames only at the public return).
R_NAMES = {new: old for old, new in nn._PUBLIC_COLUMNS.items()}


def assert_frame(got, expected, name):
    got = got.reset_index(drop=True).rename(columns=R_NAMES)
    assert list(got.columns) == list(expected.columns), name
    assert len(got) == len(expected), name
    worst = 0.0
    for column in expected.columns:
        numeric = got[column].dtype.kind in 'fi' or expected[column].dtype.kind == 'f'
        if numeric and not (got[column].dtype == object):
            g, e = got[column].to_numpy(float), expected[column].to_numpy(float)
            assert np.array_equal(np.isnan(g), np.isnan(e)), (name, column)
            diff = float(np.nanmax(np.abs(g - e))) if (~np.isnan(e)).any() else 0.0
            assert diff <= TOL, (name, column, diff)
            worst = max(worst, diff)
        else:
            assert got[column].astype(str).tolist() == expected[column].astype(str).tolist(), \
                (name, column)
    REPORT[name] = worst


def assert_matrix(got, expected, name, r_names=True):
    if expected is None:
        assert got is None or got.empty, name
        REPORT[name] = 0.0
        return
    got = got.copy()
    if r_names:
        got.index = [make_names(x) for x in got.index]
        got.columns = [make_names(x) for x in got.columns]
    expected = expected.set_index('row')
    assert list(got.index) == list(expected.index), name
    assert list(got.columns) == list(expected.columns), name
    diff = float(np.max(np.abs(got.to_numpy(float) - expected.to_numpy(float))))
    assert diff <= TOL, (name, diff)
    REPORT[name] = diff


@pytest.mark.parametrize('key', list(CASES))
def test_run_nichenet_matches_nichenet_seuratobj_aggregate(oracle, key):
    a, prior, out = oracle
    res = nn.run_nichenet(a, prior=prior, **RUN, **CASES[key])
    assert_frame(res['ligand_activities'], _table(out, f'{key}_ligand_activities'),
                 f'{key}/ligand_activities')
    for field, stem in [('top_ligands', 'top_ligands'), ('top_targets', 'top_targets'),
                        ('top_receptors', 'top_receptors'), ('geneset_oi', 'geneset_oi'),
                        ('background_expressed_genes', 'background')]:
        assert list(res[field]) == _lines(out, f'{key}_{stem}'), (key, field)
    assert_matrix(res['ligand_target_matrix'], _table(out, f'{key}_ligand_target_matrix'),
                  f'{key}/ligand_target_matrix')
    assert_frame(res['ligand_target_df'], _table(out, f'{key}_ligand_target_df'),
                 f'{key}/ligand_target_df')
    assert_matrix(res['ligand_receptor_matrix'], _table(out, f'{key}_ligand_receptor_matrix'),
                  f'{key}/ligand_receptor_matrix')
    assert_frame(res['ligand_receptor_df'], _table(out, f'{key}_ligand_receptor_df'),
                 f'{key}/ligand_receptor_df')
    path = out / f'{key}_lfc_long.csv'
    if key == 'undefined':
        assert not path.exists() and res['ligand_lfc_matrix'] is None
        return
    expected = pd.read_csv(path, float_precision='round_trip').set_index(['y', 'x'])['score']
    matrix = res['ligand_lfc_matrix'].copy()
    matrix.index = [make_names(x) for x in matrix.index]
    got = matrix.stack()
    assert sorted(got.index) == sorted(expected.index)
    diff = float(np.max(np.abs(got.loc[expected.index].to_numpy() - expected.to_numpy())))
    assert diff <= TOL
    REPORT[f'{key}/ligand_lfc'] = diff


def test_direct_ports_match(oracle):
    _, prior, out = oracle
    ltm = prior['ligand_target_matrix']
    ltm2 = ltm.copy()
    ltm2['L07'] = 0.002
    geneset = [f'G{i:03d}' for i in range(1, 26)] + ['NOTINPRIOR']
    background = [f'G{i:03d}' for i in range(1, 151)] + ['R01', 'L01', 'NOTINPRIOR2']
    ligands = ['L01', 'L02', 'L03', 'L04', 'L07', 'HLA-Q', 'L05']
    activities = nn.predict_ligand_activities(geneset, background_expressed_genes=background,
                                              ligand_target_matrix=ltm2,
                                              potential_ligands=ligands)
    assert_frame(activities, _table(out, 'direct_activities'), 'direct/activities')
    links = pd.concat([nn.get_weighted_ligand_target_links(x, gene_set=geneset,
                                                           ligand_target_matrix=ltm, n=25)
                       for x in ligands if x != 'L07'], ignore_index=True)
    assert_frame(links, _table(out, 'direct_links'), 'direct/links')
    vis = nn.prepare_ligand_target_visualization(links.dropna(), ligand_target_matrix=ltm,
                                                 cutoff=0.25)
    assert_matrix(vis, _table(out, 'direct_vis'), 'direct/visualization', r_names=False)
    lr_links = nn.get_weighted_ligand_receptor_links(
        ['L01', 'L02', 'L03', 'HLA-Q'], expressed_receptors=['R01', 'R02', 'R04', 'R06'],
        lr_network=prior['lr_network'], weighted_networks_lr_sig=prior['weighted_networks']['lr_sig'])
    assert_frame(lr_links, _table(out, 'direct_lr_links'), 'direct/lr_links')


def test_prioritization_matches(oracle):
    a, prior, out = oracle
    res = nn.run_nichenet(a, prior=prior, **RUN)
    lr = prior['lr_network']
    lr_f = lr[lr['from'].isin(res['ligand_activities']['test_ligand'])
              & lr['to'].isin(res['expressed_receptors'])][['from', 'to']]
    assert_frame(lr_f, _table(out, 'lr_network_filtered'), 'lr_network_filtered')
    info = nn.generate_info_tables(a, source='X', groupby='celltype', senders_oi=['Bcell', 'Mono'],
                                   receivers_oi='Tcell', lr_network_filtered=lr_f,
                                   condition_column='condition', condition_oi='stim',
                                   condition_reference='ctrl')
    assert_frame(info['sender_receiver_de'], _table(out, 'info_de'), 'info/sender_receiver_de')
    assert_frame(info['sender_receiver_info'], _table(out, 'info_expr'),
                 'info/sender_receiver_info')
    assert_frame(info['lr_condition_de'], _table(out, 'info_cond'), 'info/lr_condition_de')
    table = nn.generate_prioritization_tables(
        info['sender_receiver_info'], sender_receiver_de=info['sender_receiver_de'],
        ligand_activities=res['ligand_activities'], lr_condition_de=info['lr_condition_de'])
    assert_frame(table, _table(out, 'prior_default'), 'prioritization/default_weights')
    weights = {'de_ligand': 1, 'de_receptor': 0.5, 'activity_scaled': 2, 'exprs_ligand': 1,
               'exprs_receptor': 0, 'ligand_condition_specificity': 0.5,
               'receptor_condition_specificity': 0}
    table = nn.generate_prioritization_tables(
        info['sender_receiver_info'], sender_receiver_de=info['sender_receiver_de'],
        ligand_activities=res['ligand_activities'].drop(columns='rank'),
        lr_condition_de=info['lr_condition_de'], prioritizing_weights=weights)
    assert_frame(table, _table(out, 'prior_custom'), 'prioritization/custom_weights')
    one = nn.generate_info_tables(a, source='X', groupby='celltype', senders_oi=['Bcell', 'Mono'],
                                  receivers_oi='Tcell', lr_network_filtered=lr_f,
                                  scenario='one_condition')
    assert one['lr_condition_de'] is None
    assert_frame(one['sender_receiver_de'], _table(out, 'info1_de'), 'info_one/sender_receiver_de')
    assert_frame(one['sender_receiver_info'], _table(out, 'info1_expr'),
                 'info_one/sender_receiver_info')
    table = nn.generate_prioritization_tables(
        one['sender_receiver_info'], sender_receiver_de=one['sender_receiver_de'],
        ligand_activities=res['ligand_activities'], scenario='one_condition')
    assert_frame(table, _table(out, 'prior_one'), 'prioritization/one_condition')


def test_report_max_abs_diff():
    if not REPORT:
        pytest.skip('no oracle comparison ran')
    print('\nNicheNet oracle max |diff| per table:')
    for name, diff in REPORT.items():
        print(f'  {name}: {diff:.3e}')
    assert max(REPORT.values()) <= TOL
