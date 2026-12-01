"""Pure-Python port of the edgeR 5.0.0 quasi-likelihood F-test (see NOTICE and SOURCE_MANIFEST.json).

Ported: glmQLFit (legacy=FALSE) with its Cox-Reid common dispersion, average
QL dispersion and bias-adjusted QL deviance, glmQLFit (legacy=TRUE) with the
zero-adjusted residual df, estimateDisp (design path; common, trended and
tagwise dispersions by weighted likelihood empirical Bayes), glmFit/predFC
(with starting coefficients), glmLRT, aveLogCPM and glmQLFTest (coefficients
or contrasts; TREAT/upshot when lfc > 0; Poisson bound for legacy fits).
Numerical kernels are numba ports of the edgeR C sources.
"""
from .dispersion import estimate_disp
from .glm import ave_log_cpm, glm_fit, glm_lrt
from .ql import contrast_as_coef, glm_ql_fit, glm_ql_fit_legacy, glm_ql_ftest

__all__ = ['ave_log_cpm', 'glm_fit', 'glm_lrt', 'glm_ql_fit', 'glm_ql_fit_legacy', 'glm_ql_ftest',
           'contrast_as_coef', 'estimate_disp']
__version__ = '5.0.0'
