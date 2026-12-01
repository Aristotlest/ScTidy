"""Native port of the DESeq2 1.54.0 Wald pipeline (private; see NOTICE and SOURCE_MANIFEST.json).

Ported: ``DESeq(test = "Wald", fitType = "parametric", sfType = "poscounts", betaPrior = FALSE,
minReplicatesForReplace = 7, useT = FALSE, minmu = 0.5)`` and ``results(contrast = <numeric>,
independentFiltering = TRUE, pAdjustMethod = "BH")`` for an explicit model matrix, with R 4.6.2's
``optim(method = "L-BFGS-B")``, the nmath densities and the LINPACK QR they call.  Numerical kernels run
under numba when available (pure-Python fallback with identical results).
"""
from ._core import BACKEND, DISPERSION_RULE, VERSION, deseq2_wald

__all__ = ['deseq2_wald', 'VERSION', 'BACKEND', 'DISPERSION_RULE']
__version__ = VERSION
