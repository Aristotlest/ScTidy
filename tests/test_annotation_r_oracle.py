"""R oracles for annotate_seurat_clusters.R and map_seurat_subcluster_annotations.R
(sourced in the reference R environment, R 4.6.2 / Seurat 6.0.1, on small synthetic Seurat objects built in tmp).
R stores labels as character; Python keeps typed values, so comparisons are on
string labels with NA preserved.
"""
import _paths
import json
import os
from pathlib import Path
import subprocess

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from sctidy.sc_annotation import annotate_seurat_clusters
from sctidy.sc_annotation_transfer import transfer_cell_labels

RSCRIPT = _paths.RSCRIPT
RDIR = _paths.R_SCRIPTS_DIR
pytestmark = pytest.mark.skipif(not (os.path.exists(RSCRIPT) and RDIR.exists()),
                                reason='reference R or r_scripts missing')


def _adata(cells, obs):
    a = ad.AnnData(np.ones((len(cells), 3)), obs=pd.DataFrame(obs, index=cells),
                   var=pd.DataFrame(index=['g1', 'g2', 'g3']))
    return a


def _run(tmp_path, body):
    script = f'''suppressPackageStartupMessages(library(Seurat))
mk <- function(cells, meta) {{
  m <- matrix(1, 3, length(cells), dimnames = list(c("g1", "g2", "g3"), cells))
  s <- suppressWarnings(CreateSeuratObject(m))
  for (n in names(meta)) s@meta.data[[n]] <- meta[[n]]
  s
}}
{body}'''
    (tmp_path / 'oracle.R').write_text(script)
    proc = subprocess.run([RSCRIPT, '--vanilla', 'oracle.R'], cwd=tmp_path, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-3000:]
    return json.loads((tmp_path / 'out.json').read_text())


def _labels(values):
    return [None if pd.isna(v) else str(v) for v in values]


CLUSTERS = ['0', '1', '2', '11', '3', None, '', 'unassigned', '1', '7']
ANNOTATION_CASES = {
    'original': ({'0': 'T', '1': 'B', '11': 'pDC'}, 'original'),
    'fixed_unmatched': ({'0': 'T', '2': 'Mono'}, 'Other'),
    'unassigned_key': ({'0': 'T', '1': 'B', 'unassigned': 'Unknown'}, 'original'),
    'unassigned_and_fixed': ({'3': 'NK', 'unassigned': 'Unknown'}, 'Other'),
}


@pytest.mark.parametrize('name', list(ANNOTATION_CASES))
@pytest.mark.parametrize('as_factor', [False, True])
def test_annotate_seurat_clusters_matches_r(tmp_path, name, as_factor):
    mapping, unmatched = ANNOTATION_CASES[name]
    cells = [f'c{i}' for i in range(len(CLUSTERS))]
    r_vals = 'c(' + ','.join('NA' if v is None else f'"{v}"' for v in CLUSTERS) + ')'
    if as_factor:
        r_vals = f'factor({r_vals})'
    r_map = 'c(' + ','.join(f'"{k}"="{v}"' for k, v in mapping.items()) + ')'
    out = _run(tmp_path, f'''source("{RDIR / 'annotate_seurat_clusters.R'}")
s <- mk(c({",".join(f'"{c}"' for c in cells)}), list(cl = {r_vals}))
s <- annotate_seurat_clusters(s, "cl", {r_map}, annotation_column = "cell_type", unmatched_value = "{unmatched}")
writeLines(jsonlite::toJSON(list(v = s$cell_type), na = "null"), "out.json")''')
    values = pd.Categorical(CLUSTERS) if as_factor else pd.array(CLUSTERS, dtype=object)
    got = annotate_seurat_clusters(_adata(cells, {'cl': values}), 'cl', mapping,
                                   unmatched_value=unmatched)
    assert _labels(got.obs['cell_type']) == out['v']


def test_annotate_numeric_clusters_match_r(tmp_path):
    values = [0, 1, 2, 10, 1, 3]
    cells = [f'c{i}' for i in range(len(values))]
    out = _run(tmp_path, f'''source("{RDIR / 'annotate_seurat_clusters.R'}")
s <- mk(c({",".join(f'"{c}"' for c in cells)}), list(cl = c({",".join(map(str, values))})))
s <- annotate_seurat_clusters(s, "cl", c("1" = "B", "10" = "X"))
writeLines(jsonlite::toJSON(list(v = s$cell_type), na = "null"), "out.json")''')
    for col in (np.array(values, dtype=int), np.array(values, dtype=float)):
        got = annotate_seurat_clusters(_adata(cells, {'cl': col}), 'cl', {'1': 'B', '10': 'X'})
        assert _labels(got.obs['cell_type']) == out['v']


def test_map_subcluster_annotations_matches_r(tmp_path):
    parent = [f'p{i}' for i in range(12)]
    main = ['T', 'T', 'B', 'B', 'Mono', None, 'Mono', 'NK', 'NK', 'T', 'B', 'Mono']
    sub_cells = ['p1', 'p3', 'p0', 'p9', 'x1', 'p5', 'x2']      # includes subcluster-only cells
    sub = ['CD4', 'naive_B', 'CD8', 'CD4', 'ignored', 'Treg', 'ignored']
    q = lambda v: 'c(' + ','.join('NA' if x is None else f'"{x}"' for x in v) + ')'
    out = _run(tmp_path, f'''source("{RDIR / 'map_seurat_subcluster_annotations.R'}")
p <- mk({q(parent)}, list(main = {q(main)}))
s <- mk({q(sub_cells)}, list(refined = {q(sub)}))
r <- map_seurat_subcluster_annotations(p, "main", s, "refined", output_annotation_column = "cell_type")
none <- map_seurat_subcluster_annotations(p, "main", mk(c("y1", "y2"), list(refined = c("a", "b"))), "refined")
bad <- tryCatch({{ map_seurat_subcluster_annotations(p, "main",
  mk(c("p2", "p4"), list(refined = c("ok", NA))), "refined"); "no error" }}, error = function(e) "error")
empty <- tryCatch({{ map_seurat_subcluster_annotations(p, "main",
  mk(c("p2", "p4"), list(refined = c("ok", ""))), "refined"); "no error" }}, error = function(e) "error")
blank <- tryCatch({{ map_seurat_subcluster_annotations(p, "main",
  mk(c("p2", "p4"), list(refined = c("ok", " "))), "refined"); "no error" }}, error = function(e) "error")
writeLines(jsonlite::toJSON(list(v = r$cell_type, none = none$new_annotation, bad = bad, empty = empty, blank = blank), na = "null", auto_unbox = TRUE), "out.json")''')
    target = _adata(parent, {'main': pd.array(main, dtype=object)})
    source = _adata(sub_cells, {'refined': sub})
    got = transfer_cell_labels(target, source, columns=['refined'], output_column='cell_type',
                               fallback_column='main', source_only='ignore')
    assert _labels(got.obs['cell_type']) == out['v']
    assert list(got.obs_names) == parent and _labels(got.obs['main']) == _labels(main)
    other = _adata(['y1', 'y2'], {'refined': ['a', 'b']})
    none = transfer_cell_labels(target, other, columns=['refined'], output_column='new_annotation',
                                fallback_column='main', source_only='ignore')
    assert _labels(none.obs['new_annotation']) == out['none']
    assert out['bad'] == 'error'
    with pytest.raises(ValueError, match='missing labels'):
        transfer_cell_labels(target, _adata(['p2', 'p4'], {'refined': ['ok', None]}), columns=['refined'],
                             output_column='cell_type', fallback_column='main', source_only='ignore')
    assert out['empty'] == 'error' and out['blank'] == 'no error'
    with pytest.raises(ValueError, match='empty-string labels'):
        transfer_cell_labels(target, _adata(['p2', 'p4'], {'refined': ['ok', '']}), columns=['refined'],
                             output_column='cell_type', fallback_column='main', source_only='ignore')
    blank = transfer_cell_labels(target, _adata(['p2', 'p4'], {'refined': ['ok', ' ']}), columns=['refined'],
                                 output_column='cell_type', fallback_column='main', source_only='ignore')
    assert blank.obs.loc['p4', 'cell_type'] == ' '
