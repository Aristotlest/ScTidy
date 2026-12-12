"""DESeq2 1.54.0 R oracle for the pseudobulk DESeq2 route (test-only; not packaged).

``deseq2_r`` runs ``DESeq(test = "Wald", fitType = "parametric", sfType = "poscounts",
betaPrior = FALSE, minReplicatesForReplace = 7, useT = FALSE, minmu = 0.5)`` and
``results(contrast = <numeric>, alpha, independentFiltering = TRUE, pAdjustMethod = "BH")`` on
the r46 Rscript through the shared harness ``_oracle``.

With ``formula`` the design is a formula over ``coldata`` (DESeq2's two-group Cook heuristic,
results.R 571-592, applies when it has one two-level factor); otherwise the explicit design
matrix ``x`` is passed as ``full`` with ``design = ~ 1`` (no heuristic), as the route does for
``run_pseudobulk_design_de``, paired and covariate designs.  With ``fit_type='parametric'`` DESeq2
substitutes its locfit local trend when the parametric fit fails (``extra['fitType'] == 'local'``), as
the port does.
"""
import numpy as np
import pandas as pd

from tests import _oracle

PKG = {'DESeq2': '1.54.0'}
STATS = ['base_mean', 'log2_fold_change', 'lfc_se', 'stat', 'p_value', 'fdr']
# R DESeq2 results() names -> scTidy output column names (R output keeps its own names).
R_TO_API = {'baseMean': 'base_mean', 'log2FoldChange': 'log2_fold_change', 'lfcSE': 'lfc_se',
            'pvalue': 'p_value', 'padj': 'fdr'}

R_CODE = r'''
suppressPackageStartupMessages(library(DESeq2))
C <- t(sctidy_in("counts")); storage.mode(C) <- "integer"
rownames(C) <- paste0("g", seq_len(nrow(C))); colnames(C) <- paste0("s", seq_len(ncol(C)))
fo <- sctidy_in("formula"); con <- sctidy_in("contrast")
args <- list(test = "Wald", fitType = sctidy_in("fit_type"), sfType = "poscounts", betaPrior = FALSE,
             minReplicatesForReplace = 7, useT = FALSE, minmu = 0.5, quiet = TRUE)
if (nzchar(fo)) {
  cd <- sctidy_in("coldata"); rownames(cd) <- colnames(C)
  dds <- DESeqDataSetFromMatrix(C, cd, design = as.formula(fo))
} else {
  X <- sctidy_in("x"); colnames(X) <- paste0("c", seq_len(ncol(X)))
  dds <- DESeqDataSetFromMatrix(C, data.frame(row.names = colnames(C), dummy = rep(1, ncol(C))), design = ~ 1)
  args$full <- X
}
dds <- do.call(DESeq, c(list(dds), args))
res <- results(dds, contrast = con, alpha = sctidy_in("alpha"), independentFiltering = TRUE,
               pAdjustMethod = "BH")
mc <- mcols(dds)
sctidy_out("res", data.frame(baseMean = res$baseMean, log2FoldChange = res$log2FoldChange,
  lfcSE = res$lfcSE, stat = res$stat, pvalue = res$pvalue, padj = res$padj))
sctidy_out("extra", list(sizeFactors = unname(sizeFactors(dds)), dispersion = mc$dispersion,
  replace = if (is.null(mc$replace)) NULL else as.logical(mc$replace),
  fitType = attr(dispersionFunction(dds), "fitType")))
'''


def deseq2_r(counts, contrast, alpha, workdir, *, x=None, coldata=None, formula='', fit_type='parametric'):
    """R DESeq2 on ``counts`` (samples x genes); returns ``(results DataFrame, extra dict)``."""
    counts = np.ascontiguousarray(np.asarray(counts, dtype=np.int64))
    inputs = {'counts': counts, 'contrast': np.asarray(contrast, dtype=float), 'alpha': float(alpha),
              'formula': formula, 'fit_type': fit_type}
    if formula:
        inputs['coldata'] = coldata.reset_index(drop=True)
    else:
        inputs['x'] = np.asarray(x, dtype=float)
    out = _oracle.run_r(R_CODE, inputs=inputs, packages=PKG, workdir=workdir).outputs
    return out['res'].rename(columns=R_TO_API), out['extra']


def compare_route(label, got, want, alpha, rtol=1e-10):
    """Route statistics vs R (rtol, NaN pattern equal) and identical fdr < alpha selection."""
    got = got.reset_index(drop=True)
    want = want.reset_index(drop=True)
    for name in STATS:
        a, b = got[name].to_numpy(dtype=float), want[name].to_numpy(dtype=float)
        np.testing.assert_array_equal(np.isnan(a), np.isnan(b), err_msg=f'{label} {name} NaN pattern')
        _oracle.compare(f'{label} {name}', a, b, rtol=rtol, atol=0)
    sel_a = set(np.flatnonzero(np.nan_to_num(got['fdr'].to_numpy(dtype=float), nan=2.0) < alpha))
    sel_b = set(np.flatnonzero(np.nan_to_num(want['fdr'].to_numpy(dtype=float), nan=2.0) < alpha))
    assert sel_a == sel_b, f'{label}: selected genes differ'
