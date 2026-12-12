"""sc_markers.find_all_cluster_markers vs the unchanged r_scripts/find_all_cluster_markers.R.

The R function is sourced as is and run on a Seurat 6.0.1 object built from the same
synthetic counts and log-normalized ``data`` layer (reference R 4.6.2, presto, scran). All
eleven list elements are compared: marker tables (rows, order, values), scran scoreMarkers
long tables, sample consistency and robust markers, statuses, DotPlot data
(``dot_plot$data``) and the DoHeatmap input (gene and cell order, clipped scaled values;
R's draw.lines placeholder columns are dropped).
"""
from tests import _paths
import json
import os
import subprocess

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy.annotation.markers import find_all_cluster_markers
from sctidy.pp.scanpy_workflow import _seurat_scale

RSCRIPT = _paths.RSCRIPT
R_SOURCE = str(_paths.r_script('find_all_cluster_markers.R'))
pytestmark = pytest.mark.skipif(not (os.path.exists(RSCRIPT) and os.path.exists(R_SOURCE)),
                                reason='reference R or r_scripts missing')

# case -> (R arguments, Python arguments, data options)
CASES = {
    'full': (
        dict(top_markers_per_group=5, plot_top_markers_per_group=3, compute_score_markers=True,
             compute_sample_consistency=True, sample_column='sample',
             min_positive_sample_fraction=0.6),
        dict(top_n=5, plot_top_n=3, compute_score_markers=True, compute_sample_consistency=True,
             sample_column='sample', min_positive_sample_fraction=0.6),
        dict()),
    'downsample_names_one_sample': (
        dict(max_cells_per_group=30, random_seed=7, exclude_qc_genes=False,
             exclude_ensembl_ids=False, final_min_log2fc=0.5, final_min_pct_difference=0.2,
             top_markers_per_group=4, plot_top_markers_per_group=2, sample_column='one',
             compute_sample_consistency=True, compute_score_markers=True,
             top_score_markers_per_group=3),
        dict(max_cells_per_ident=30, random_seed=7, exclude_qc_genes=False, exclude_ensembl=False,
             final_min_log2_fc=0.5, final_min_pct_difference=0.2, top_n=4, plot_top_n=2,
             sample_column='one', compute_sample_consistency=True, compute_score_markers=True,
             top_score_n=3),
        dict()),
    'facet_scaled': (
        dict(top_markers_per_group=6, plot_top_markers_per_group=4, facet_column='batch'),
        dict(top_n=6, plot_top_n=4, facet_column='batch', scaled_source='layer:scaled'),
        dict(scaled=True)),
}

R_DRIVER = r'''
suppressPackageStartupMessages({library(Seurat); library(Matrix); library(jsonlite)})
source(Sys.getenv("R_SOURCE"))
args <- fromJSON("args.json", simplifyVector = TRUE)
genes <- readLines("genes.txt")
cells <- read.delim("cells.tsv", stringsAsFactors = FALSE)
read_m <- function(path) {
    t <- read.delim(path)
    sparseMatrix(i = t$i, j = t$j, x = t$x, dims = c(length(genes), nrow(cells)),
                 dimnames = list(genes, cells$cell))
}
meta <- cells[, -1, drop = FALSE]
rownames(meta) <- cells$cell
obj <- suppressWarnings(CreateSeuratObject(counts = read_m("counts.tsv"), meta.data = meta))
obj[["RNA"]]$data <- read_m("data.tsv")
if (isTRUE(args$scaled)) obj <- ScaleData(obj, features = genes, verbose = FALSE)
call <- args$call
if (!is.null(call$max_cells_per_group) && identical(call$max_cells_per_group, "Inf")) call$max_cells_per_group <- Inf
res <- suppressWarnings(do.call(find_all_cluster_markers, c(list(seurat_object = obj, group_column = "cl"), call)))
tab <- function(x) if (is.null(x)) NULL else {
    x <- as.data.frame(x)
    for (n in names(x)) if (is.factor(x[[n]])) x[[n]] <- as.character(x[[n]])
    x
}
heat <- if (is.null(call$facet_column)) {
    d <- res$heatmap[[1]]$data
    # draw.lines adds randomly named all-NA placeholder cells between groups; drop them.
    d <- d[as.character(d$Cell) %in% colnames(obj), ]
    list(cell_levels = intersect(levels(d$Cell), colnames(obj)), gene_levels = levels(d$Feature),
         data = data.frame(gene = as.character(d$Feature), cell = as.character(d$Cell),
                           value = d$Expression))
} else {
    d <- res$heatmap$data
    list(cell_levels = levels(d$cell), gene_levels = levels(d$gene),
         data = data.frame(gene = as.character(d$gene), cell = as.character(d$cell),
                           value = pmin(pmax(d$expression, -2.5), 2.5)))
}
dot <- tab(res$dot_plot$data)
out <- list(all_markers = tab(res$all_markers), top_markers = tab(res$top_markers),
            plot_markers = tab(res$plot_markers), score_markers = tab(res$score_markers),
            top_score_markers = tab(res$top_score_markers),
            score_markers_status = res$score_markers_status,
            sample_consistency = tab(res$sample_consistency),
            sample_consistency_status = res$sample_consistency_status,
            robust_markers = tab(res$robust_markers), dot = dot, heat = heat)
write_json(out, "out.json", digits = NA, dataframe = "columns", null = "null", na = "null",
           auto_unbox = TRUE)
'''

MARKER_NAMES = {'p_val': 'p_value', 'avg_log2FC': 'avg_log2_fc', 'pct.1': 'pct_1', 'pct.2': 'pct_2',
                'p_val_adj': 'adjusted_p_value', 'gene': 'gene_id'}


def _score_name(name):
    if name in ('gene', 'cluster', 'method'):
        return {'gene': 'gene_id'}.get(name, name)
    return (name.replace('logFC.cohen', 'log_fc_cohen').replace('logFC.detected', 'log_fc_detected')
            .replace('AUC', 'auc').replace('.', '_'))


def _data(scaled=False):
    rng = np.random.default_rng(20261210)
    n, g = 180, 44
    counts = rng.poisson(0.7, (n, g)).astype(float)
    cl = np.repeat(['a', 'b', 'c'], 60)
    for k, lab in enumerate('abc'):
        counts[cl == lab, k * 6:k * 6 + 6] += rng.poisson(rng.uniform(1, 5, 6), (60, 6))
    genes = [f'G{i}' for i in range(g - 5)] + ['MT-CO1', 'RPL3', 'ENSG00000123456', 'HSPG2', 'MALAT1']
    counts[cl == 'b', g - 5:] += rng.poisson(3, (60, 5))
    logn = np.log1p(counts / counts.sum(1, keepdims=True) * 1e4)
    obs = pd.DataFrame({'cl': cl, 'sample': rng.choice(['s1', 's2', 's3', 's4'], n),
                        'one': 'only', 'batch': rng.choice(['x', 'y'], n)},
                       index=[f'cell{i}' for i in range(n)])
    a = ad.AnnData(sparse.csr_matrix(counts), obs=obs, var=pd.DataFrame(index=genes))
    a.layers['data'] = sparse.csr_matrix(logn)
    if scaled:
        a.layers['scaled'] = _seurat_scale(logn, None, True, 10.0)[0]
    return a


def _write_inputs(tmp_path, a):
    def triplets(m, path):
        coo = sparse.coo_matrix(m.T)       # genes x cells, 1-based
        pd.DataFrame({'i': coo.row + 1, 'j': coo.col + 1, 'x': coo.data}).to_csv(
            path, sep='\t', index=False, float_format='%.17g')
    triplets(a.X, tmp_path / 'counts.tsv')
    triplets(a.layers['data'], tmp_path / 'data.tsv')
    (tmp_path / 'genes.txt').write_text('\n'.join(a.var_names) + '\n')
    a.obs.rename_axis('cell').reset_index().to_csv(tmp_path / 'cells.tsv', sep='\t', index=False)


def _run_r(tmp_path, call, scaled):
    (tmp_path / 'args.json').write_text(json.dumps(dict(call=call, scaled=scaled)))
    (tmp_path / 'driver.R').write_text(R_DRIVER)
    env = dict(os.environ, R_SOURCE=R_SOURCE, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    proc = subprocess.run([RSCRIPT, '--vanilla', 'driver.R'], cwd=tmp_path, capture_output=True,
                          text=True, env=env, timeout=900)
    assert proc.returncode == 0, proc.stderr[-3000:]
    return json.loads((tmp_path / 'out.json').read_text())


def _frame(columns, names):
    frame = pd.DataFrame(columns)
    return frame.rename(columns={c: names(c) if callable(names) else names.get(c, c) for c in frame})


def _same_table(got, want, keys, rtol=1e-12):
    assert len(got) == len(want)
    for key in keys:
        assert got[key].astype(str).tolist() == want[key].astype(str).tolist(), key
    for column in want.columns:
        if column in keys:
            continue
        assert column in got, column
        if pd.api.types.is_numeric_dtype(want[column]) or want[column].isna().all():
            np.testing.assert_allclose(got[column].to_numpy(float), want[column].to_numpy(float),
                                       rtol=rtol, atol=1e-14, equal_nan=True, err_msg=column)
        else:
            assert got[column].astype(str).tolist() == want[column].astype(str).tolist(), column


@pytest.mark.parametrize('case', list(CASES))
def test_find_all_cluster_markers_matches_r(tmp_path, case):
    r_call, py_call, options = CASES[case]
    a = _data(**options)
    _write_inputs(tmp_path, a)
    want = _run_r(tmp_path, r_call, options.get('scaled', False))
    got = find_all_cluster_markers(a, source='layer:data', groupby='cl', **py_call)
    assert list(got) == ['all_markers', 'top_markers', 'plot_markers', 'dot_plot', 'heatmap',
                         'score_markers', 'top_score_markers', 'score_markers_status',
                         'sample_consistency', 'sample_consistency_status', 'robust_markers']

    for name in ('all_markers', 'top_markers', 'plot_markers'):
        _same_table(got[name], _frame(want[name], MARKER_NAMES), ['cluster', 'gene_id'])
    assert got['score_markers_status'] == want['score_markers_status']
    if want['score_markers'] is None:
        assert got['score_markers'] is None and got['top_score_markers'] is None
    else:
        for name in ('score_markers', 'top_score_markers'):
            _same_table(got[name], _frame(want[name], _score_name), ['cluster', 'gene_id', 'method'])
    assert got['sample_consistency_status'] == want['sample_consistency_status']
    for name in ('sample_consistency', 'robust_markers'):
        if want[name] is None:
            assert got[name] is None, name
        else:
            _same_table(got[name], _frame(want[name], MARKER_NAMES), ['cluster', 'gene_id'])

    # DotPlot data, keyed by gene x group (x facet).
    dot = _frame(want['dot'], {'features.plot': 'feature', 'id': 'group', 'avg.exp': 'avg_exp',
                               'pct.exp': 'pct_exp', 'avg.exp.scaled': 'avg_exp_scaled',
                               '.plot_facet': 'plot_facet'})
    keys = ['feature', 'group'] + (['plot_facet'] if 'plot_facet' in dot else [])
    mine = got['dot_plot'].native().astype({k: str for k in keys}).set_index(keys)
    dot = dot.astype({k: str for k in keys}).set_index(keys)
    assert sorted(mine.index) == sorted(dot.index)
    for column in ('avg_exp', 'pct_exp', 'avg_exp_scaled'):
        np.testing.assert_allclose(mine.loc[dot.index, column].to_numpy(float),
                                   dot[column].to_numpy(float), rtol=1e-10, atol=1e-12,
                                   equal_nan=True, err_msg=column)

    # DoHeatmap input: gene order (top first), cell order and clipped scaled values.
    heat, matrix = want['heat'], got['heatmap']['matrix']
    assert matrix.index.tolist() == heat['gene_levels'][::-1]
    assert matrix.columns.tolist() == heat['cell_levels']
    cells = pd.DataFrame(heat['data'])
    np.testing.assert_allclose(
        matrix.to_numpy()[matrix.index.get_indexer(cells.gene), matrix.columns.get_indexer(cells.cell)],
        cells.value.to_numpy(float), rtol=1e-10, atol=1e-12)


def test_validation_and_input_unchanged():
    a = _data()
    before = a.layers['data'].copy()
    with pytest.raises(ValueError, match='sample_column'):
        find_all_cluster_markers(a, source='layer:data', groupby='cl', compute_sample_consistency=True)
    small = a[np.r_[0:60, 60:62]].copy()
    with pytest.raises(ValueError, match='at least 3 cells'):
        find_all_cluster_markers(small, source='layer:data', groupby='cl')
    with pytest.raises(TypeError, match='compute_score_markers'):
        find_all_cluster_markers(a, source='layer:data', groupby='cl', compute_score_markers=1)
    result = find_all_cluster_markers(a, source='layer:data', groupby='cl')
    assert result['score_markers'] is None and result['score_markers_status'] == 'not_run'
    assert result['sample_consistency_status'] == 'not_run' and result['robust_markers'] is None
    assert result['dot_plot'].plot_functions == ('plot_dotplot',)
    assert (a.layers['data'] != before).nnz == 0 and 'scaled' not in a.layers
