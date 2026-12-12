"""DESeq2 1.54.0 poscounts size factors used by the pseudobulk DESeq2 route (native port).

(a) R oracle: sctidy._kernels.deseq2_size_factors.deseq2_poscounts_size_factors equals
    sizeFactors(estimateSizeFactors(dds, type = "poscounts")) of DESeq2 1.54.0
    (rtol 1e-14) on a 4 x 5 reproducer, a random sparse matrix with many genes
    whose log nonzero geometric mean is <= 0, and a matrix with all-zero genes.
    For integer counts that log mean is >= 0, so "<= 0" means exactly 0 (every
    positive count is 1); PyDESeq2 0.5.4 'poscounts' drops those genes.
(b) Route: run_pseudobulk_de and run_pseudobulk_design_de fit the native DESeq2
    port (sctidy._vendor.deseq2) with exactly these size factors (size factors
    and baseMean; until batch 19 the PyDESeq2 dataset was inspected instead).

Synthetic data only; R runs in a temporary directory with --vanilla.
"""
from tests import _oracle
from tests import _paths
import importlib.util
import json
import os
import subprocess
import warnings
from unittest.mock import patch

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from sctidy._kernels.deseq2_size_factors import deseq2_poscounts_size_factors

RSCRIPT = _paths.RSCRIPT
HAS_R = os.path.exists(RSCRIPT)
needs_r = pytest.mark.skipif(not HAS_R, reason=f'R reference Rscript missing: {RSCRIPT}')


def _repro():
    # samples x genes; PyDESeq2 0.5.4 'poscounts' drops g0-g2 (log geo mean <= 0), DESeq2 keeps them.
    return np.array([[1, 0, 0, 5, 10], [0, 1, 0, 6, 12], [0, 0, 1, 5, 30], [2, 0, 0, 7, 9]])


def _sparse_low():
    rng = np.random.default_rng(1601)
    n, p = 9, 400
    mean = rng.gamma(0.4, 3.0, p)[None, :] * rng.uniform(0.5, 2.0, n)[:, None]
    x = rng.poisson(mean)
    x[rng.uniform(size=x.shape) < 0.5] = 0
    return x


def _with_all_zero():
    rng = np.random.default_rng(1602)
    x = rng.negative_binomial(3, 3 / (3 + rng.gamma(0.8, 6.0, 120)[None, :]), size=(6, 120))
    x[:, [0, 17, 64, 119]] = 0
    return x


CASES = {'repro_4x5': _repro, 'sparse_low_geomean': _sparse_low, 'all_zero_genes': _with_all_zero}


def _r_size_factors(tmp_path, counts):
    np.savetxt(tmp_path / 'counts.tsv', counts.T, fmt='%d', delimiter='\t')  # genes x samples
    (tmp_path / 'oracle.R').write_text('''
suppressPackageStartupMessages(library(DESeq2))
m <- as.matrix(read.delim("counts.tsv", header = FALSE))
dimnames(m) <- list(paste0("g", seq_len(nrow(m))), paste0("s", seq_len(ncol(m))))
storage.mode(m) <- "integer"
dds <- suppressMessages(DESeqDataSetFromMatrix(m, data.frame(row.names = colnames(m), x = rep(1, ncol(m))), ~1))
sf <- sizeFactors(estimateSizeFactors(dds, type = "poscounts"))
writeLines(c(as.character(packageVersion("DESeq2")), sprintf("%.17g", sf)), "out.txt")
''')
    proc = subprocess.run([RSCRIPT, '--vanilla', 'oracle.R'], cwd=tmp_path, capture_output=True,
                          text=True, env=_paths.r_env())
    assert proc.returncode == 0, proc.stderr[-3000:]
    lines = (tmp_path / 'out.txt').read_text().split()
    return lines[0], np.array([float(v) for v in lines[1:]])


@needs_r
@pytest.mark.parametrize('case', sorted(CASES))
def test_helper_matches_deseq2_1_54_0(tmp_path, case):
    counts = CASES[case]()
    version, expected = _r_size_factors(tmp_path, counts)
    assert version == '1.54.0'
    sf, log_geo = deseq2_poscounts_size_factors(counts)
    np.testing.assert_allclose(sf, expected, rtol=1e-14, atol=0)
    all_zero = (counts == 0).all(axis=0)
    assert np.isneginf(log_geo[all_zero]).all() and np.isfinite(log_geo[~all_zero]).all()
    if case == 'sparse_low_geomean':
        # Genes with log geometric mean 0 exist and are used (PyDESeq2 0.5.4 drops them).
        assert (log_geo == 0).sum() > 20
    if case == 'repro_4x5':
        np.testing.assert_allclose(sf, [0.834, 0.992, 0.992, 1.219], atol=6e-4)


def test_helper_input_errors():
    with pytest.raises(ValueError, match='every gene contains at least one zero'):
        deseq2_poscounts_size_factors(np.zeros((3, 4)))
    with pytest.raises(ValueError, match='finite and nonnegative'):
        deseq2_poscounts_size_factors(np.array([[1, -1], [2, 3]]))
    with pytest.raises(ValueError, match='no positive count'):
        deseq2_poscounts_size_factors(np.array([[1, 2], [0, 0]]))


def _pb():
    rng = np.random.default_rng(1603)
    n_genes = 80
    mu = np.tile(rng.gamma(0.5, 20.0, n_genes), (8, 1)) * rng.uniform(0.6, 1.6, 8)[:, None]
    mu[4:, :6] *= 4
    x = rng.negative_binomial(5, 5 / (5 + mu)).astype(np.int64)
    obs = pd.DataFrame({'sample_id': [f's{i}' for i in range(8)], 'group': 'T',
                        'condition': ['control'] * 4 + ['treated'] * 4,
                        'donor': [f'd{i}' for i in range(8)]}, index=[f's{i}' for i in range(8)])
    return ad.AnnData(X=x, obs=obs, var=pd.DataFrame(index=[f'g{i}' for i in range(n_genes)]))


def _capture_native():
    """Record every native DESeq2 fit made during a route call."""
    import sctidy._vendor.deseq2 as deseq2_pkg
    from sctidy._vendor.deseq2 import _core
    seen = []

    def spy(*args, **kwargs):
        out = _core.deseq2_wald(*args, **kwargs)
        seen.append(out)
        return out
    return seen, patch.object(deseq2_pkg, 'deseq2_wald', spy)


R_BASEMEAN = r'''
suppressPackageStartupMessages(library(DESeq2))
m <- t(sctidy_in("counts")); storage.mode(m) <- "integer"
dimnames(m) <- list(paste0("g", seq_len(nrow(m))), paste0("s", seq_len(ncol(m))))
dds <- estimateSizeFactors(DESeqDataSetFromMatrix(m, data.frame(row.names = colnames(m), x = rep(1, ncol(m))), ~1),
                           type = "poscounts")
# getBaseMeansAndVariances: rowMeans(counts(object, normalized = TRUE))
sctidy_out("baseMean", rowMeans(counts(dds, normalized = TRUE)))
'''


@needs_r
def test_routes_use_deseq2_poscounts_size_factors(tmp_path):
    from sctidy.stats.differential_expression import run_pseudobulk_de
    from sctidy.stats.pseudobulk_design import build_pseudobulk_design, run_pseudobulk_design_de
    pb = _pb()
    x = np.asarray(pb.X)
    keep = (x >= 1).sum(axis=0) >= 1
    expected, _ = deseq2_poscounts_size_factors(x[:, keep])
    # PyDESeq2 0.5.4 'poscounts' (the former backend) logmeans; genes with logmeans <= 0 are dropped there, used here.
    logmeans = np.log(np.where(x[:, keep] > 0, x[:, keep], 1)).mean(axis=0)
    assert (logmeans <= 0).any()

    seen, spy = _capture_native()
    with spy, warnings.catch_warnings(record=True):
        res = run_pseudobulk_de(pb, source='X', group='T', condition='condition', biological_unit='donor',
                                reference='control', contrast='treated', min_count=1, min_samples=1)
    design = build_pseudobulk_design(pb.obs, condition='condition', biological_unit='donor',
                                     design_mode='independent',
                                     categorical_references={'condition': 'control'})['design_matrix']
    contrast = {c: float(c != design.columns[0]) for c in design.columns}
    with spy, warnings.catch_warnings(record=True):
        res2 = run_pseudobulk_design_de(pb, source='X', group='T', condition='condition',
                                        biological_unit='donor', design_mode='independent', design=design,
                                        contrast=contrast, min_count=1, min_samples=1)
    assert len(seen) == 2
    # baseMean: R rowMeans of the normalised counts (formerly NumPy (x / sf).mean(0), as PyDESeq2 computes it)
    base_mean = _oracle.run_r(R_BASEMEAN, inputs={'counts': np.ascontiguousarray(x[:, keep])},
                              packages={'DESeq2': '1.54.0'}, workdir=tmp_path).outputs['baseMean']
    for fit, result in zip(seen, (res, res2)):
        np.testing.assert_array_equal(fit['size_factors'], expected)
        np.testing.assert_array_equal(result.base_mean[keep].to_numpy(), _oracle.to_float(base_mean))
        assert result.attrs['size_factors_fit_type'] == 'poscounts'
        assert result.attrs['size_factors_rule'] == 'DESeq2 1.54.0 estimateSizeFactors(type="poscounts")'
