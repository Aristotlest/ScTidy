# Copyright (c) 2013 Spotify AB; Apache License 2.0 (see ../scrublet/_annoy/LICENSE).
"""Annoy 1.17.3 built like RcppAnnoy for Seurat ``FindNeighbors(nn.method='annoy')``.

Same unmodified sources as ``sctidy._vendor.scrublet._annoy``; only the compiler
flags differ (see ``setup.py``).
"""
from .annoylib import Annoy as AnnoyIndex

__all__ = ['AnnoyIndex']
