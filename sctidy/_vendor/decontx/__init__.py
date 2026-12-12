"""Vendored DecontX model (decontX-python 0.3.0, MIT; port of celda DecontX, MIT).

Only the model and its numba kernels are included; the AnnData wrapper of the
upstream package (``core.py``) is replaced by ``sctidy.workflows.ambient_workflow``.
See NOTICE and SOURCE_MANIFEST.json.
"""
__version__ = '0.3.0'

from .model import DecontXModel

__all__ = ['DecontXModel']
