"""Shared private validators for the pySCENIC and Monocle2 plots.

The R-parity AUC heatmap of plot_pyscenic_auc_ggplot.R is
``sc_regulon_auc_plotting.prepare_pyscenic_auc`` + ``plot_pyscenic_auc``;
the former duplicate ``prepare_pyscenic_auc_heatmap`` was removed. This module
hosts ``_facet_factor`` and ``_positive_int``.
"""

from sctidy._utils.checks import _positive_integral as _positive_int  # noqa: F401  (shared helper)
from sctidy._utils.facets import (  # noqa: F401  (shared helper; moved)
    _FACET_NAME_ERROR,
    _FACET_LABEL_ERROR,
    _facet_factor,
)



