"""R oracle: select_pseudotime_composition_bins vs r_scripts
select_monocle2_composition_bins (core in run_monocle_trajectory.R), sourced in
the reference R environment (R 4.6.2) and run on synthetic metadata in tmp only. Covers tied pseudotime,
excluded cells (NaN pseudotime, NA/blank type), color_order, sample support,
auto_merge on/off and the default grid.
"""
from tests import _paths
import os
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
import pytest

from sctidy.trajectory.pseudotime_composition import select_pseudotime_composition_bins

RSCRIPT = _paths.RSCRIPT
RDIR = _paths.R_SCRIPTS_DIR
pytestmark = pytest.mark.skipif(
    not (os.path.exists(RSCRIPT) and (RDIR / 'run_monocle_trajectory.R').exists()),
    reason='reference R or r_scripts missing')


def _metadata(seed=20261121, n=420):
    rng = np.random.default_rng(seed)
    pt = np.sort(rng.uniform(0, 30, n)).round(1)          # many ties
    p = np.clip(pt / 30, 0, 1)
    prob = np.c_[(1 - p) ** 2, 2 * p * (1 - p), p ** 2, np.full(n, .08)]
    prob /= prob.sum(1, keepdims=True)
    types = np.array(['Stem', 'Mid', 'Late', 'Rare'])[[rng.choice(4, p=row) for row in prob]].astype(object)
    types[rng.choice(n, 6, replace=False)] = None
    types[rng.choice(n, 3, replace=False)] = ''
    pt[rng.choice(n, 5, replace=False)] = np.nan
    cells = [f'cell{i:04d}' for i in rng.permutation(n)]
    return pd.DataFrame({'Pseudotime': pt, 'celltype': types,
                         'orig.ident': rng.choice(['S1', 'S2', 'S3'], n)}, index=cells)


CASES = {
    'merge_grid': dict(bin_candidates=[6, 10, 14, 20], min_cells_candidates=[10, 15, 25], auto_merge=True,
                       group_order=['Late', 'Stem']),
    'no_merge': dict(bin_candidates=[4, 8, 12], min_cells_candidates=[12, 30], auto_merge=False, group_order=None),
    'default_grid': dict(bin_candidates=None, min_cells_candidates=None, auto_merge=True, group_order=None),
}


def _r_vec(v):
    if v is None:
        return 'NULL'
    if isinstance(v[0], str):
        return 'c(' + ','.join(f'"{x}"' for x in v) + ')'
    return 'c(' + ','.join(f'{x}L' for x in v) + ')'


@pytest.mark.parametrize('name', list(CASES))
def test_selection_matches_r(tmp_path, name):
    kw = CASES[name]
    meta = _metadata()
    meta.rename_axis('cell').reset_index().to_csv(tmp_path / 'meta.tsv', sep='\t', index=False,
                                                    na_rep='NA', float_format='%.17g')
    script = f'''
src <- "{RDIR / 'run_monocle_trajectory.R'}"
api <- new.env(); suppressMessages(sys.source(src, envir = api))
d <- read.delim("meta.tsv", stringsAsFactors = FALSE, na.strings = "NA", check.names = FALSE)
rownames(d) <- d$cell; d$cell <- NULL
r <- api$select_monocle2_composition_bins(d, pseudotime_column = "Pseudotime",
  color_column = "celltype", sample_column = "orig.ident",
  bin_candidates = {_r_vec(kw['bin_candidates'])}, min_cells_candidates = {_r_vec(kw['min_cells_candidates'])},
  auto_merge = {'TRUE' if kw['auto_merge'] else 'FALSE'}, color_order = {_r_vec(kw['group_order'])}, details = TRUE)
# Full precision: write.table prints only 15 significant digits for doubles.
w <- function(x, f) {{
  for (n in names(x)) if (is.double(x[[n]])) x[[n]] <- ifelse(is.na(x[[n]]), NA, sprintf("%.17g", x[[n]]))
  write.table(x, f, sep = "\\t", quote = FALSE, row.names = FALSE, na = "NA")
}}
w(r$candidate_table, "candidates.tsv")
w(r$bin_table, "bins.tsv"); w(r$composition_table, "composition.tsv")
w(r$cell_groups[, 1:7], "cells.tsv"); w(r$sample_support, "samples.tsv")
writeLines(c(r$status, sprintf("%.17g", r$selection$score), r$selection$selected_initial_bin_count,
             r$min_cells_per_bin, r$bin_count, r$dropped_cell_count), "summary.txt")
'''
    (tmp_path / 'oracle.R').write_text(script)
    proc = subprocess.run([RSCRIPT, '--vanilla', 'oracle.R'], cwd=tmp_path, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-3000:]
    read = lambda f: pd.read_csv(tmp_path / f, sep='\t', keep_default_na=False, na_values=['NA'],
                                 float_precision='round_trip')
    status, score, k, m, bins, dropped = (tmp_path / 'summary.txt').read_text().split('\n')[:6]

    got = select_pseudotime_composition_bins(meta, pseudotime_column='Pseudotime', groupby='celltype',
        sample_column='orig.ident', bin_candidates=kw['bin_candidates'],
        min_cells_candidates=kw['min_cells_candidates'], auto_merge=kw['auto_merge'],
        group_order=kw['group_order'])
    sel = got['selection']
    assert sel['status'] == status == 'composition_score_selected'
    assert sel['selected_initial_bin_count'] == int(k) and sel['min_cells_per_bin'] == int(m)
    assert sel['selected_final_segment_count'] == int(bins)
    assert abs(sel['score'] - float(score)) <= 1e-10 * abs(float(score))
    assert got['diagnostics']['excluded_cell_count'] == int(dropped) == 14

    ct, rct = got['candidate_table'], read('candidates.tsv')
    assert ct[['initial_bin_count', 'min_cells_per_bin']].values.tolist() == \
        rct[['initial_bin_count', 'min_cells_per_bin']].values.tolist()
    assert ct.evaluation_status.tolist() == rct.evaluation_status.tolist()
    for col in ('minimum_seed_cells', 'maximum_seed_cells', 'effective_initial_bin_count', 'n_segments'):
        assert ct[col].astype('float').fillna(-1).tolist() == rct[col].astype(float).fillna(-1).tolist(), col
    np.testing.assert_allclose(ct.score.astype(float), rct.score.astype(float), rtol=1e-12, equal_nan=True)
    assert ct.selected.tolist() == rct.selected.astype(bool).tolist()

    bt, rbt = got['bin_table'], read('bins.tsv')
    assert bt.bin.tolist() == rbt.bin.tolist()
    for col in ('n_cells', 'n_types', 'region_type'):
        assert bt[col].tolist() == rbt[col].tolist(), col
    np.testing.assert_array_equal(bt[['pseudotime_min', 'pseudotime_max']].to_numpy(float),
                                  rbt[['pseudotime_min', 'pseudotime_max']].to_numpy(float))
    assert [';'.join(v) for v in bt.present_groups] == rbt.present_types.tolist()
    assert [';'.join(v) for v in bt.dominant_groups] == rbt.dominant_types.tolist()
    np.testing.assert_allclose(bt.dominant_proportion, rbt.dominant_proportion, rtol=1e-15)

    comp, rcomp = got['composition_table'], read('composition.tsv')
    assert comp[['bin', 'group', 'n_cells']].values.tolist() == rcomp[['bin', 'cell_type', 'n_cells']].values.tolist()
    np.testing.assert_allclose(comp.proportion, rcomp.proportion, rtol=1e-15)

    cg, rcg = got['cell_groups'], read('cells.tsv')
    assert cg.cell_id.tolist() == rcg.cell_id.tolist()
    assert cg.composition_bin.astype(float).fillna(-1).tolist() == rcg.composition_bin.astype(float).fillna(-1).tolist()
    assert cg.composition_region_type.fillna('NA').tolist() == rcg.composition_region_type.fillna('NA').tolist()
    np.testing.assert_array_equal(cg.composition_pt_min.to_numpy(float), rcg.composition_pt_min.to_numpy(float))

    ss = got['sample_support'][['bin', 'sample_id', 'n_cells']]
    # R names this column 'sample'; scTidy output tables use 'sample_id'.
    rss = read('samples.tsv')[['bin', 'sample', 'n_cells']].rename(columns={'sample': 'sample_id'})
    key = ['bin', 'sample_id']
    pd.testing.assert_frame_equal(ss.astype({'sample_id': str}).sort_values(key).reset_index(drop=True),
                                  rss.astype({'sample_id': str}).sort_values(key).reset_index(drop=True),
                                  check_dtype=False)
