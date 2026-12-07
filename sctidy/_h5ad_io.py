"""Let anndata's h5ad/zarr writers store ``ScTidyDict`` like a plain ``dict`` (private).

anndata picks a writer by the exact value type, so a ``ScTidyDict`` stored in
``uns`` (``obj.uns['qc'] = qc``) would raise ``IORegistryError`` in
``write_h5ad``/``write_zarr``/``sc.write``. :func:`register` adds ``ScTidyDict``
to anndata's IO registry with the ``dict`` encoding and writer, so the file is
identical to one written from a plain dict and reads back as a plain dict.

The registry is anndata-internal (``anndata._io.specs.registry._REGISTRY``; no
public API in anndata 0.12). If it is missing or changed, :func:`register`
warns once and returns False; ``ScTidyObject.write_h5ad`` then converts
``ScTidyDict`` values in ``uns`` to dicts itself (``_boundary.plain_dicts``).
"""
import sys
import warnings

_state = None          # None: not tried; True: registered; False: unavailable


def registered():
    """True once ScTidyDict is registered with anndata's writers."""
    return _state is True


def register():
    """Register ScTidyDict with anndata's h5ad and zarr writers (idempotent).

    Does nothing until anndata is imported. Returns True when registered.
    """
    global _state
    if _state is not None:
        return _state
    if 'anndata' not in sys.modules:
        return False
    try:
        from anndata._io.specs import methods
        from anndata._io.specs.registry import _REGISTRY
        from anndata.compat import H5Group, ZarrGroup
        from sctidy.sc_tidy_dict import ScTidyDict
        spec = _REGISTRY.write_specs[dict]
        for group in (H5Group, ZarrGroup):
            if (group, dict, frozenset()) not in _REGISTRY.write:
                raise LookupError(f'no dict writer for {group.__name__}')
            if (group, ScTidyDict, frozenset()) not in _REGISTRY.write:
                _REGISTRY.register_write(group, ScTidyDict, spec)(methods.write_mapping)
    except Exception as exc:   # anndata internals moved: fall back, never break import
        _state = False
        warnings.warn(f'could not register ScTidyDict with the anndata writers ({type(exc).__name__}: '
                      f'{exc}); ScTidyObject.write_h5ad converts ScTidyDict values in uns to dict, '
                      'other writers need dict values', UserWarning, stacklevel=2)
        return False
    _state = True
    return True
