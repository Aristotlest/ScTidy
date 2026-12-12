"""bulk_limma.as_expression_matrix: contracts and an R oracle that sources
r_scripts/as_expression_matrix.R in the reference R environment (R 4.6.2; generated in tmp_path only)."""
from tests import _paths
import os
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
import pytest

from sctidy.stats.bulk_limma import as_expression_matrix

RSCRIPT = _paths.RSCRIPT
R_SOURCE = _paths.r_script('as_expression_matrix.R')


def _frame():
    rng = np.random.default_rng(20261121)
    return pd.DataFrame({
        'S2': rng.gamma(2., 50., 7),
        'gene': [f'G{i}' for i in (5, 1, 7, 2, 9, 3, 4)],
        'S1': rng.integers(0, 500, 7),
        'S3': np.r_[0., rng.gamma(1., 3., 6)],
    })


def test_preserves_order_and_names_and_returns_new_frame():
    df = _frame()
    out = as_expression_matrix(df, gene_column='gene')
    assert list(out.index) == list(df.gene) and list(out.columns) == ['S2', 'S1', 'S3']
    assert (out.dtypes == float).all()
    np.testing.assert_array_equal(out.to_numpy(), df[['S2', 'S1', 'S3']].to_numpy(float))
    out.iloc[0, 0] = -1
    assert df.loc[0, 'S2'] != -1
    pd.testing.assert_frame_equal(as_expression_matrix(df, gene_column=1), as_expression_matrix(df, gene_column='gene'))
    logged = as_expression_matrix(df, gene_column='gene', log_transform=True)
    np.testing.assert_allclose(logged.to_numpy(), np.log2(df[['S2', 'S1', 'S3']].to_numpy(float) + 1))
    ints = pd.DataFrame({'id': [10, 2], 'a': [1., 2.]})
    assert list(as_expression_matrix(ints).index) == ['10', '2']


@pytest.mark.parametrize('mutate, message', [
    (lambda d: d.iloc[:0], 'at least one row'),
    (lambda d: d[['gene']], 'at least one row'),
    (lambda d: d.rename(columns={'S1': 'S2'}), 'unique'),
    (lambda d: d.rename(columns={'S1': ' '}), 'non-empty'),
    (lambda d: d.assign(gene=['G1'] * 7), 'unique'),
    (lambda d: d.assign(gene=[None] + ['G%d' % i for i in range(6)]), 'non-missing'),
    (lambda d: d.assign(gene=[1.5 + i for i in range(7)]), 'strings or integers'),
    (lambda d: d.assign(S1=['x'] * 7), 'numeric'),
    (lambda d: d.assign(S1=[True] * 7), 'numeric'),
    (lambda d: d.assign(S3=np.r_[np.nan, np.ones(6)]), 'finite'),
])
def test_rejects_invalid_input_like_r(mutate, message):
    with pytest.raises(ValueError, match=message):
        as_expression_matrix(mutate(_frame()), gene_column='gene')


def test_rejects_bad_arguments():
    df = _frame()
    for bad in (7, -1, True, 'missing', 1.0):
        with pytest.raises(ValueError, match='gene_column'):
            as_expression_matrix(df, gene_column=bad)
    with pytest.raises(ValueError, match='log_transform'):
        as_expression_matrix(df, gene_column='gene', log_transform=1)
    with pytest.raises(ValueError, match='non-negative'):
        as_expression_matrix(df.assign(S3=-df.S3 - 1), gene_column='gene', log_transform=True)


@pytest.mark.skipif(not (os.path.exists(RSCRIPT) and R_SOURCE.exists()), reason='reference Rscript or r_scripts missing')
@pytest.mark.parametrize('log_transform', [False, True])
def test_matches_r_as_expression_matrix(tmp_path, log_transform):
    df = _frame()
    df.to_csv(tmp_path / 'in.tsv', sep='\t', index=False, float_format='%.17g')
    flag = 'TRUE' if log_transform else 'FALSE'
    (tmp_path / 'oracle.R').write_text(f'''
source("{R_SOURCE}")
d <- read.delim("in.tsv", check.names = FALSE, stringsAsFactors = FALSE)
m <- as_expression_matrix(d, gene_column = "gene", log_transform = {flag})
p <- as_expression_matrix(d, gene_column = 2L, log_transform = {flag})
stopifnot(identical(m, p))
out <- data.frame(gene = rownames(m), apply(m, 2, sprintf, fmt = "%.17g"), check.names = FALSE)
write.table(out, "out.tsv", sep = "\\t", quote = FALSE, row.names = FALSE)
''')
    proc = subprocess.run([RSCRIPT, '--vanilla', 'oracle.R'], cwd=tmp_path, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    want = pd.read_csv(tmp_path / 'out.tsv', sep='\t', index_col='gene', float_precision='round_trip')
    got = as_expression_matrix(df, gene_column='gene', log_transform=log_transform)
    assert list(got.index) == list(want.index) and list(got.columns) == list(want.columns)
    np.testing.assert_allclose(got.to_numpy(), want.to_numpy(float), rtol=4e-16, atol=0)
