"""R oracle: sc_sample_split.split_by_ident / rename_cells_to_barcode /
remove_cell_prefix vs r_scripts split_seurat_by_ident.R (run_qc FALSE and TRUE) on a
synthetic Seurat object built in the reference R environment (R 4.6.2, Seurat 6.0.1), tmp only. Compares sample order,
per-sample cell names, cropped metadata columns and QC percentages.
"""
from tests import _paths
import json
import os
from pathlib import Path
import subprocess
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from sctidy.qc.sample_split import remove_cell_prefix, rename_cells_to_barcode, split_by_ident

RSCRIPT = _paths.RSCRIPT
R_SOURCE = _paths.r_script('split_seurat_by_ident.R')
pytestmark = pytest.mark.skipif(not (os.path.exists(RSCRIPT) and R_SOURCE.exists()),
                                reason='reference R or r_scripts missing')

GENES = ['MT-CO1', 'MT-ND1', 'HBA1', 'HBB', 'HBP1', 'RPS3', 'RPL5', 'RPLP0', 'ACTB', 'CD3E', 'LYZ', 'xMT-1']


def _data(seed=20261121, n=60):
    rng = np.random.default_rng(seed)
    counts = rng.poisson(rng.gamma(1., 2., len(GENES))[None, :], (n, len(GENES))).astype(float)
    counts[0] = 0                                                   # zero-total cell -> NaN percentages
    ident = rng.choice(['S2', 'S1', 'S3'], n, p=[.4, .4, .2])
    pool = list(dict.fromkeys(''.join(rng.choice(list('ACGT'), 10)) + '-1' for _ in range(4 * n)))[:n]
    seen = {}
    names = []
    for label in ident:            # barcodes restart per batch, so they repeat across samples/batches only
        k = seen.get(label == 'S3', 0)
        seen[label == 'S3'] = k + 1
        names.append(f'{label}_{label}_{pool[k]}')
    obs = pd.DataFrame({'orig_ident': ident, 'sample_id': ident, 'batch': np.where(ident == 'S3', 2, 1),
                        'celltype': rng.choice(['T', 'B'], n), 'sample': 'old',
                        'pct_mt': rng.uniform(0, 5, n),
                        'nCount_RNA': counts.sum(1), 'nFeature_RNA': (counts > 0).sum(1)}, index=names)
    return counts, obs


def _unique_within_sample(obs):
    bc = obs.index.str.extract(r'([ACGT]+-[0-9]+)$')[0]
    return not pd.DataFrame({'s': obs['orig_ident'].to_numpy(), 'b': bc.to_numpy()}).duplicated().any()


CASES = {
    'orig_ident_keep': dict(identity_column='orig_ident', keep_metadata_columns=['celltype', 'sample', 'batch'],
                            preserve_existing_mitochondrial=False, species='human'),
    'numeric_ident_preserve_mt': dict(identity_column='batch', keep_metadata_columns=None,
                                      preserve_existing_mitochondrial=True, species='human'),
    # run_qc = TRUE: per-sample scuttle MAD filter, NA pct (zero-total cell) removed.
    'run_qc_default': dict(identity_column='orig_ident', keep_metadata_columns=['celltype'],
                           preserve_existing_mitochondrial=False, species='human', run_qc=True),
    'run_qc_custom': dict(identity_column='batch', keep_metadata_columns=None,
                          preserve_existing_mitochondrial=False, species='human', run_qc=True,
                          qc_columns=['nCount_RNA', 'pct_rb', 'nFeature_RNA'], n_mads=1.5,
                          directions=['lower', 'both', 'higher'], log_columns=['nCount_RNA']),
    'run_qc_scalar_direction': dict(identity_column='orig_ident', keep_metadata_columns=None,
                                    preserve_existing_mitochondrial=False, species='human', run_qc=True,
                                    qc_columns=['nCount_RNA', 'pct_mt'], n_mads=1., directions=['both'],
                                    log_columns=[]),
}


# The R scripts keep Seurat's orig.ident; Python uses the imported name orig_ident.
_R_NAMES = {'orig_ident': 'orig.ident'}
_PY_NAMES = {v: k for k, v in _R_NAMES.items()}


def _r_qc_args(kw):
    if not kw.get('run_qc'):
        return ''
    parts = ['run_qc = TRUE']
    for key in ('qc_columns', 'directions', 'log_columns'):
        if key in kw:
            parts.append(f'{key} = ' + ('character(0)' if not kw[key] else _r_vec(kw[key])))
    if 'n_mads' in kw:
        parts.append(f'nmads = {kw["n_mads"]}')
    return ', ' + ', '.join(parts)


def _r_vec(v):
    return 'NULL' if v is None else 'c(' + ','.join(f'"{x}"' for x in v) + ')'


@pytest.mark.parametrize('name', list(CASES))
def test_split_by_ident_matches_r(tmp_path, name):
    kw = CASES[name]
    counts, obs = _data()
    assert _unique_within_sample(obs)
    m = sp.coo_matrix(counts.T)
    pd.DataFrame({'i': m.row + 1, 'j': m.col + 1, 'x': m.data}).to_csv(tmp_path / 'm.tsv', sep='\t', index=False)
    obs.drop(columns='sample_id').rename(columns=_R_NAMES).rename_axis('cell').reset_index().to_csv(tmp_path / 'obs.tsv', sep='\t', index=False, float_format='%.17g')
    (tmp_path / 'oracle.R').write_text(f'''suppressPackageStartupMessages({{library(Seurat); library(Matrix); library(jsonlite)}})
source("{R_SOURCE}")
source("{R_SOURCE.with_name('run_qc_report.R')}")
t <- read.delim("m.tsv"); obs <- read.delim("obs.tsv", stringsAsFactors = FALSE, check.names = FALSE)
genes <- c({",".join(f'"{g}"' for g in GENES)})
mat <- sparseMatrix(i = t$i, j = t$j, x = t$x, dims = c(length(genes), nrow(obs)), dimnames = list(genes, obs$cell))
md <- data.frame(obs[-1], row.names = obs$cell, check.names = FALSE)
s <- suppressWarnings(CreateSeuratObject(mat, meta.data = md[c("batch", "celltype", "sample", "pct_mt")]))
s$orig.ident <- md$orig.ident
stopifnot(all.equal(unname(s$nCount_RNA), md$nCount_RNA))
r <- split_seurat_by_ident(s, identity_column = "{_R_NAMES.get(kw['identity_column'], kw['identity_column'])}", species = "{ {'human': 'hsa', 'mouse': 'mm'}[kw['species']] }",
  keep_metadata_columns = {_r_vec(kw['keep_metadata_columns'])},
  preserve_existing_mitochondrial = {str(kw['preserve_existing_mitochondrial']).upper()}, verbose = FALSE{_r_qc_args(kw)})
out <- lapply(r, function(o) {{
  d <- o@meta.data
  list(cells = colnames(o), columns = colnames(d),
       values = lapply(d, function(v) if (is.double(v)) ifelse(is.na(v), "NA", sprintf("%.17g", v)) else as.character(v)))
}})
writeLines(toJSON(list(names = names(r), samples = unname(out)), auto_unbox = FALSE), "out.json")
''')
    proc = subprocess.run([RSCRIPT, '--vanilla', 'oracle.R'], cwd=tmp_path, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-3000:]
    want = json.loads((tmp_path / 'out.json').read_text())

    a = ad.AnnData(sp.csr_matrix(counts), obs=obs.copy(), var=pd.DataFrame(index=GENES))
    a.layers['counts'] = a.X.copy()
    with pytest.warns(UserWarning, match='split_by_ident inherits'):
        got = split_by_ident(a, source='layer:counts', **kw)
    assert list(got) == want['names']
    for key, child, rs in zip(got, got.values(), want['samples']):
        assert child.obs_names.tolist() == rs['cells']
        assert child.obs.columns.tolist() == [_PY_NAMES.get(c, c) for c in rs['columns']]
        for rcol in rs['columns']:
            values = rs['values'][rcol]
            col = _PY_NAMES.get(rcol, rcol)
            series = child.obs[col]
            if pd.api.types.is_float_dtype(series):
                expected = np.array([np.nan if v == 'NA' else float(v) for v in values])
                np.testing.assert_allclose(series.to_numpy(float), expected, rtol=1e-14, atol=0,
                                           equal_nan=True, err_msg=f'{key}.{col}')
            else:
                assert [str(v) for v in series] == values, f'{key}.{col}'
    assert a.obs_names.tolist() == obs.index.tolist()               # input untouched
    if kw.get('run_qc'):                                            # QC actually removed cells
        assert sum(c.n_obs for c in got.values()) < len(obs)
        with pytest.warns(UserWarning, match='split_by_ident inherits'):
            both = split_by_ident(a, source='layer:counts', return_qc_report=True, **kw)
        assert set(both) == {'objects', 'qc_reports'} and list(both['qc_reports']) == list(got)
        for key, child in both['objects'].items():
            assert child.obs_names.tolist() == got[key].obs_names.tolist()


def test_rename_and_prefix_helpers_match_r(tmp_path):
    names = ['CC_2_CC_2_AAACGAATCGGCTCTT-1', 'S.1__TTTG-12', 'GGGA-3', 'x_S.1_ACGT-2']
    ident = ['CC_2', 'S.1', 'GGGA', 'S.1']
    (tmp_path / 'oracle.R').write_text(f'''suppressPackageStartupMessages({{library(Seurat); library(Matrix)}})
source("{R_SOURCE}")
cells <- c({",".join(f'"{x}"' for x in names)})
m <- Matrix(1, nrow = 2, ncol = 4, sparse = TRUE, dimnames = list(c("A", "B"), cells))
s <- suppressWarnings(CreateSeuratObject(m)); s$orig.ident <- c({",".join(f'"{x}"' for x in ident)})
writeLines(colnames(rename_seurat_cells_to_barcode(s)), "barcode.txt")
writeLines(colnames(remove_seurat_cell_prefix(s)), "ident.txt")
# R defect: an explicit prefix builds one pattern but indexes patterns[[cell]].
bad <- tryCatch({{ remove_seurat_cell_prefix(s, prefix = "CC"); "ok" }}, error = function(e) conditionMessage(e))
writeLines(bad, "prefix.txt")
dup <- tryCatch({{ rename_seurat_cells_to_barcode(RenameCells(s, new.names = c("a_AC-1", "b_AC-1", "GG-1", "TT-1"))); "ok" }},
  error = function(e) "error")
writeLines(dup, "dup.txt")
''')
    proc = subprocess.run([RSCRIPT, '--vanilla', 'oracle.R'], cwd=tmp_path, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-3000:]
    read = lambda f: (tmp_path / f).read_text().split()
    a = ad.AnnData(sp.csr_matrix(np.ones((4, 2))), obs=pd.DataFrame({'sample_id': ident}, index=names),
                   var=pd.DataFrame(index=['A', 'B']))
    assert rename_cells_to_barcode(a).obs_names.tolist() == read('barcode.txt')
    assert remove_cell_prefix(a).obs_names.tolist() == read('ident.txt')
    assert 'subscript out of bounds' in (tmp_path / 'prefix.txt').read_text()
    # Python follows the documented intent (^prefix_* on every cell).
    assert remove_cell_prefix(a, prefix='CC').obs_names.tolist() == \
        ['2_CC_2_AAACGAATCGGCTCTT-1', 'S.1__TTTG-12', 'GGGA-3', 'x_S.1_ACGT-2']
    assert a.obs_names.tolist() == names
    assert read('dup.txt') == ['error']
    b = a.copy()
    b.obs_names = ['a_AC-1', 'b_AC-1', 'GG-1', 'TT-1']
    with pytest.raises(ValueError, match='duplicated across 2 cells'):
        rename_cells_to_barcode(b)
    b.obs_names = ['a_AC-1', 'nobarcode', 'GG-1', 'TT-1']
    with pytest.raises(ValueError, match='cannot extract a terminal barcode from 1'):
        rename_cells_to_barcode(b)


def test_split_by_ident_validation():
    counts, obs = _data()
    a = ad.AnnData(sp.csr_matrix(counts), obs=obs.copy(), var=pd.DataFrame(index=GENES))
    with pytest.raises(ValueError, match='identity_column'):
        split_by_ident(a, source='X', identity_column='nope')
    with pytest.raises(ValueError, match='requested metadata columns are missing'):
        split_by_ident(a, source='X', keep_metadata_columns=['nope'])
    with pytest.raises(ValueError, match='required metadata columns are missing: nFeature_RNA'):
        split_by_ident(ad.AnnData(a.X, obs=obs.drop(columns='nFeature_RNA'), var=a.var), source='X')
    blank = a.copy()
    blank.obs.loc[blank.obs_names[2], 'sample_id'] = ' '
    with pytest.raises(ValueError, match='empty'):
        split_by_ident(blank, source='X')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        got = split_by_ident(a, source='X', species='human')
    assert all('sample' not in c.obs for c in got.values())          # R crops `sample` unless kept
