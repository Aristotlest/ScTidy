"""Pinned pyUCell 0.8.0 CPU-derived backend (see NOTICE and SOURCE_MANIFEST.json)."""
from .ranks import get_rankings
from .scoring import compute_scores_from_ranks, compute_ucell_scores

__all__ = ["get_rankings", "compute_ucell_scores", "compute_scores_from_ranks"]
__version__ = "0.8.0"
