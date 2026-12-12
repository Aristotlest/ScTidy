"""Real installed Monocle oracle on a nested, odd/tied/shuffled synthetic tree.

Earlier R evidence covers the simple binary tree (kept with the local
validation artefacts, SCTIDY_VALIDATION_DIR). This regression adds a nested side branch:
branch-point selection includes that side branch, State-path selection excludes
it. No R formula reimplementation or production R dependency is introduced.
"""
from tests import _paths
from tests._monocle2_dplyr_shim import MONOCLE2_DPLYR_SHIM
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
import pytest

from sctidy.trajectory.monocle2_beam import build_monocle2_branch_dataset


RSCRIPT = Path(_paths.RSCRIPT)

# Only object assembly, serialization, and obsolete igraph API compatibility.
# The installed buildBranchCellDataSet body performs ALL branch construction.
R_ORACLE = MONOCLE2_DPLYR_SHIM + r'''
suppressPackageStartupMessages({library(monocle); library(igraph); library(Biobase)})
p <- commandArgs(trailingOnly=TRUE)[1]
writeLines(capture.output(sessionInfo()), file.path(p, 'R-session.txt'))
x <- as.matrix(read.csv(file.path(p, 'input-counts.csv'), row.names=1, check.names=FALSE))
m <- read.csv(file.path(p, 'input-cells.csv'), row.names=1, check.names=FALSE)
m$Pseudotime <- m$pseudotime
m$State <- factor(m$State)
f <- data.frame(gene_short_name=rownames(x), row.names=rownames(x))
cds <- newCellDataSet(x, phenoData=new('AnnotatedDataFrame', data=m),
    featureData=new('AnnotatedDataFrame', data=f), expressionFamily=negbinomial.size())
pData(cds)$Size_Factor <- m$Size_Factor
cds@dim_reduce_type <- 'DDRTree'
vertices <- c('r', 'a', 'j', 'b', 'c', 'f', 'd', 'e')
edges <- read.csv(file.path(p, 'input-edges.csv'))
g <- graph_from_data_frame(edges, directed=FALSE, vertices=vertices)
minSpanningTree(cds) <- g
nearest <- matrix(match(m$nearest_vertex, V(g)$name), ncol=1,
                  dimnames=list(rownames(m), NULL))
cds@auxOrderingData[['DDRTree']] <- list(root_cell='root_z',
    branch_points=c('j', 'b'), pr_graph_cell_proj_closest_vertex=nearest)
builder <- get('buildBranchCellDataSet', asNamespace('monocle'))
writeLines(deparse(builder), file.path(p, 'installed-builder.R'))
writeLines(deparse(get('BEAM', asNamespace('monocle'))), file.path(p, 'installed-BEAM.R'))
# igraph >=2.1 removed nei. Replace exactly that call symbol in a LOCAL copy;
# never change the namespace, membership, pseudotime, or duplication logic.
replace_nei <- function(expr) {
    if (is.call(expr)) {
        if (identical(expr[[1]], as.name('nei'))) expr[[1]] <- as.name('.nei')
        for (i in seq_along(expr)[-1]) expr[[i]] <- replace_nei(expr[[i]])
    }
    expr
}
compat <- builder
body(compat) <- replace_nei(body(compat))
writeLines(deparse(compat), file.path(p, 'compat-builder.R'))
for (selection in c('point_j', 'point_b', 'states_forward', 'states_reverse')) {
    # State-path mode executes the UNMODIFIED installed namespace function.
    fn <- if (startsWith(selection, 'states')) builder else compat
    args <- switch(selection,
        point_j=list(branch_point=1, branch_labels=c('left', 'right')),
        point_b=list(branch_point=2, branch_labels=c('tip', 'side')),
        states_forward=list(branch_point=NULL, branch_states=c(2,3),
                            branch_labels=c('left', 'right')),
        states_reverse=list(branch_point=NULL, branch_states=c(3,2),
                            branch_labels=c('right', 'left')))
    for (method in c('duplicate', 'sequential_split')) for (stretch in c(FALSE,TRUE)) {
        name <- paste(selection, method, tolower(as.character(stretch)), sep='-')
        sub <- do.call(fn, c(list(cds=cds, progenitor_method=method, stretch=stretch), args))
        write.csv(pData(sub), file.path(p, paste0(name, '-cells.csv')), na='NA')
        write.csv(exprs(sub), file.path(p, paste0(name, '-counts.csv')))
    }
}
writeLines(c(R.version.string, paste('monocle', packageVersion('monocle')),
             paste('igraph', packageVersion('igraph'))), file.path(p, 'R-versions.txt'))
'''


def _synthetic_nested_tree():
    # Five shared ancestors, shuffled order, tied positive minimum PT. The first
    # minimum is root_z (stable tie), not alphabetically first root_a.
    ids = pd.Index(['junction', 'tip_c', 'root_z', 'side_f', 'root_a',
                    'arm_d', 'ancestor_a', 'tip_e', 'root_mid', 'arm_b'])
    near = ['j', 'c', 'r', 'f', 'r', 'd', 'a', 'e', 'r', 'b']
    pt = [7., 20., 2., 14., 2., 9., 4., 15., 3., 8.]
    state = [1, 2, 1, 4, 1, 3, 1, 3, 1, 2]
    meta = pd.DataFrame({'Pseudotime': pt, 'State': state,
                         'unused_NA': np.nan, 'unused_zero': 0,
                         'sample': 'synthetic'}, index=ids)
    vertices = ['r', 'a', 'j', 'b', 'c', 'f', 'd', 'e']
    edges = pd.DataFrame([('r', 'a'), ('a', 'j'), ('j', 'b'), ('b', 'c'),
                          ('b', 'f'), ('j', 'd'), ('d', 'e')],
                         columns=['source', 'target'])
    t = dict(cells=meta, nodes=pd.DataFrame(index=vertices), edges=edges,
             projections=pd.DataFrame({'nearest_vertex': near}, index=ids),
             trajectory_graph={'principal_root': 'r', 'cell_root': 'root_z'})
    x = pd.DataFrame([np.arange(10), np.arange(10)[::-1] * 3 + 2, np.zeros(10)],
                     index=['ascending', 'descending', 'undetected'], columns=ids)
    sf = pd.Series([.7, 1.9, .8, 1.1, 1.3, .6, 2., 1.5, .9, 1.7], index=ids)
    return t, x, sf


@pytest.fixture(scope='module')
def real_r_oracle(tmp_path_factory):
    if not RSCRIPT.is_file():
        pytest.skip('Optional real-R oracle requires the reference Rscript (SCTIDY_RSCRIPT)')
    root = os.environ.get('SCTIDY_BEAM_ORACLE_DIR')
    p = Path(root) if root else tmp_path_factory.mktemp('beam-r-oracle')
    p.mkdir(parents=True, exist_ok=True)
    t, x, sf = _synthetic_nested_tree()
    x.to_csv(p / 'input-counts.csv')
    # R input keeps a lowercase copy: the oracle sets m$Pseudotime <- m$pseudotime and BEAM mutates Pseudotime.
    t['cells'].assign(Size_Factor=sf, nearest_vertex=t['projections'].nearest_vertex,
                      pseudotime=t['cells'].Pseudotime).to_csv(p / 'input-cells.csv', na_rep='NA')
    t['edges'].to_csv(p / 'input-edges.csv', index=False)
    script = p / 'oracle.R'
    script.write_text(R_ORACLE)
    report = dict(status='running', cases=[], comparison_axes=[
        'original_cell_id + Branch (not generated ID)', 'all gene counts',
        'size factors', 'model pseudotime', 'State', 'full input metadata',
        'per-original/branch multiplicity and Python unit weights'],
        limits=['Synthetic branch construction only; no BEAM LRT or real FASTQ validation.',
                'R returns no weight vector; effective replication multiplicities are compared instead.',
                'Point mode uses local nei -> .nei API adapter only; State mode uses untouched installed function.'])
    try:
        run = subprocess.run([str(RSCRIPT), '--vanilla', str(script), str(p)],
                             text=True, capture_output=True, timeout=120,
                             env={**os.environ, 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1'})
        (p / 'R-oracle.log').write_text(run.stdout + run.stderr)
        report['r_exit_code'] = run.returncode
        assert run.returncode == 0, f'Real R object/function failure; see {p / "R-oracle.log"}'
        report['versions'] = (p / 'R-versions.txt').read_text().splitlines()
        report['source_sha256'] = {name: hashlib.sha256((p / name).read_bytes()).hexdigest()
                                   for name in ['installed-builder.R', 'installed-BEAM.R', 'compat-builder.R']}
        yield p, report
    finally:
        report['status'] = ('writer_oracle_passed_awaiting_parent_review'
                            if len(report['cases']) == 16 and all(c['passed'] for c in report['cases'])
                            else 'incomplete_or_failed')
        (p / 'RESULTS.json').write_text(json.dumps(report, indent=2) + '\n')


SELECTIONS = {
    'point_j': dict(branch_point='j', branch_labels=['left', 'right']),
    'point_b': dict(branch_point=2, branch_labels=['tip', 'side']),
    'states_forward': dict(branch_states=[2, 3], branch_labels=['left', 'right']),
    'states_reverse': dict(branch_states=[3, 2], branch_labels=['right', 'left']),
}


@pytest.mark.parametrize('selection', SELECTIONS)
@pytest.mark.parametrize('method', ['duplicate', 'sequential_split'])
@pytest.mark.parametrize('stretch', [False, True])
def test_nested_real_r_branch_construction(real_r_oracle, selection, method, stretch):
    p, report = real_r_oracle
    name = f'{selection}-{method}-{str(stretch).lower()}'
    case = dict(name=name, passed=False)
    report['cases'].append(case)
    t, x, sf = _synthetic_nested_tree()
    saved = copy.deepcopy(t)
    saved_x, saved_sf = x.copy(deep=True), sf.copy(deep=True)
    d = build_monocle2_branch_dataset(t, x, size_factors=sf,
        progenitor_method=method, stretch=stretch, **SELECTIONS[selection])
    r = pd.read_csv(p / f'{name}-cells.csv', index_col=0)
    rx = pd.read_csv(p / f'{name}-counts.csv', index_col=0)
    py = d['metadata'].copy()
    assert isinstance(py.Branch.dtype, pd.CategoricalDtype)
    assert py.Branch.cat.categories.tolist() == SELECTIONS[selection]['branch_labels']
    # CSV carries factor values, not pandas category/index classes. Normalize
    # comparison keys only; category order is checked independently above.
    py['Branch'] = py.Branch.astype(object)
    # Align via source identity AND branch; never require R/Python duplicate IDs
    # or row order to be identical. Unique pair is guaranteed by this fixture.
    assert not py.duplicated(['original_cell_id', 'Branch']).any()
    assert not r.duplicated(['original_cell_id', 'Branch']).any()
    py['_output_id'] = py.index
    r['_output_id'] = r.index
    keys = ['original_cell_id', 'Branch']
    py = py.set_index(keys).sort_index()
    r = r.set_index(keys).sort_index()
    assert py.index.tolist() == r.index.tolist()
    pc = d['counts'].toarray()[:, d['cell_ids'].get_indexer(py['_output_id'])]
    rc = rx.loc[x.index, r['_output_id']].to_numpy()
    np.testing.assert_array_equal(pc, rc)
    np.testing.assert_array_equal(pc, x.loc[:, py.index.get_level_values(0)].to_numpy())
    psf = d['size_factors'].loc[py['_output_id']].to_numpy()
    np.testing.assert_allclose(psf, r.Size_Factor, rtol=0, atol=1e-14)
    np.testing.assert_allclose(py.beam_pseudotime, r.Pseudotime, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(py.State, r.State)
    for col in ['unused_NA', 'unused_zero', 'sample']:
        pd.testing.assert_series_equal(py[col], r[col], check_dtype=False, check_names=False)
    pd.testing.assert_series_equal(py['Pseudotime'], r['pseudotime'], check_dtype=False, check_names=False)
    # Source Pseudotime is mutated; Python preserves original PT in metadata.
    np.testing.assert_array_equal(py.Pseudotime, t['cells'].loc[py.index.get_level_values(0)].Pseudotime)
    assert py.unused_NA.isna().all() and py.unused_zero.eq(0).all()
    assert py.beam_weight.eq(1).all()
    pd.testing.assert_series_equal(py.groupby(level=0).size(), r.groupby(level=0).size())
    includes_side = selection in ('point_j', 'point_b')
    assert ('side_f' in py.index.get_level_values(0)) == includes_side
    common = d['topology']['common_ancestor_cells']
    if method == 'duplicate':
        assert len(common) == (6 if selection == 'point_b' else 5)
        assert py.groupby(level=0).size().loc[common].eq(2).all()
    else:
        duplicated = py.groupby(level=0).size()
        assert duplicated[duplicated == 2].index.tolist() == ['root_z']
        assert py.beam_pseudotime.min() > 0  # stretch must not subtract root PT
    for key in ('cells', 'nodes', 'edges', 'projections'):
        pd.testing.assert_frame_equal(t[key], saved[key])
    pd.testing.assert_frame_equal(x, saved_x)
    pd.testing.assert_series_equal(sf, saved_sf)
    case.update(passed=True, output_cells=len(py), genes=len(x),
                counts_max_abs_error=float(np.max(np.abs(pc-rc))),
                size_factors_max_abs_error=float(np.max(np.abs(psf-r.Size_Factor))),
                pseudotime_max_abs_error=float(np.max(np.abs(py.beam_pseudotime-r.Pseudotime))))
