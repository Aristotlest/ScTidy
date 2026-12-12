"""scTidy types at the public function boundary (private).

``sctidy_io`` decorates a public function so that a user call passes and
receives scTidy types while the function body computes on native objects:

- inputs: every ``sctidy_object`` argument (also inside dict/list/tuple
  arguments) is replaced by its AnnData, and every ``sctidy_dict`` by a plain
  ``dict`` (so a dict the body stores in ``uns`` stays writable to h5ad);
- output: AnnData becomes ``sctidy_object``, ``dict`` becomes ``sctidy_dict``,
  recursively through dict values and list/tuple items; an AnnData that is the
  inner object of an input wrapper (in-place edit) comes back as that same
  wrapper. DataFrames, figures, ``None`` and other values are unchanged.

Calls from outside the ``sctidy`` package are always converted. A call from
inside the package is converted only when it passes a ``sctidy_object`` (e.g. a
``sctidy_object`` method delegating with ``self``); otherwise arguments and
results pass through untouched, so internal code keeps working on AnnData and
plain dicts.
"""
import sys
import warnings
from functools import wraps
from typing import Callable, overload

from sctidy._utils.typing import Function
from sctidy.core.tidy_dict import sctidy_dict

__all__ = ['plain_dicts', 'sctidy_io', 'to_sctidy', 'unwrap_sctidy']

#: Code objects of pass-through wrapper frames; ``_tidy_frame._caller_env`` skips them.
PASSTHROUGH_CODES = set()


def _types():
    """(AnnData, sctidy_object) classes, or None for a class whose module is not loaded."""
    adata = getattr(sys.modules.get('anndata'), 'AnnData', None)
    wrapper = getattr(sys.modules.get('sctidy.core.tidy_object'), 'sctidy_object', None)
    return adata, wrapper


#: Code objects of decorator wrappers that stand between a caller and sctidy_io
#: (``plot_data``); the caller check looks through them to the real caller.
_TRANSPARENT_CODE = set()


def _from_package(frame):
    while frame is not None and frame.f_code in _TRANSPARENT_CODE:
        frame = frame.f_back
    if frame is None:
        return False
    name = frame.f_globals.get('__name__') or ''
    return name == 'sctidy' or name.startswith('sctidy.')


class _NoWrapper:                      # stands in before sctidy.core.tidy_object is imported
    pass


def unwrap_sctidy(value, wrappers=None):
    """``value`` with sctidy_object -> AnnData and sctidy_dict -> dict (dict/list/tuple searched).

    ``wrappers`` (a dict), when given, collects ``id(adata) -> wrapper`` so that an
    in-place result can be mapped back to the caller's wrapper.
    """
    _, wrapper_cls = _types()
    return _unwrap(value, wrapper_cls or _NoWrapper, wrappers)


def _unwrap(value, wrapper_cls, wrappers):
    if isinstance(value, wrapper_cls):
        inner = value.adata
        if wrappers is not None:
            wrappers.setdefault(id(inner), value)
        return inner
    kind = type(value)
    if kind is dict or kind is sctidy_dict:
        new = {k: _unwrap(v, wrapper_cls, wrappers) for k, v in value.items()}
        if kind is dict and all(new[k] is v for k, v in value.items()):
            return value
        return new                      # sctidy_dict -> plain dict (h5ad-writable if stored in uns)
    if kind is list or kind is tuple:
        new = [_unwrap(v, wrapper_cls, wrappers) for v in value]
        return value if all(a is b for a, b in zip(new, value)) else kind(new)
    return value


def plain_dicts(value):
    """``value`` with every sctidy_dict (also nested in dicts/lists/tuples) as a plain dict.

    Returns ``value`` itself when it holds no sctidy_dict. Used before writing ``uns``
    to h5ad/zarr, whose writers only know ``dict``.
    """
    kind = type(value)
    if kind is dict or kind is sctidy_dict:
        new = {k: plain_dicts(v) for k, v in value.items()}
        if kind is dict and all(new[k] is v for k, v in value.items()):
            return value
        return new
    if kind is list or kind is tuple:
        new = [plain_dicts(v) for v in value]
        return value if all(a is b for a, b in zip(new, value)) else kind(new)
    return value


def to_sctidy(value, wrappers=None):
    """``value`` with AnnData -> sctidy_object and dict -> sctidy_dict, recursively.

    Values inside dicts, lists and tuples are converted; the AnnData is shared, not
    copied. ``wrappers`` maps ``id(adata)`` to an existing wrapper to return instead.
    """
    adata_cls, wrapper_cls = _types()
    if adata_cls is not None and wrapper_cls is None:
        from sctidy.core.tidy_object import sctidy_object as wrapper_cls  # also registers h5ad IO
    return _convert(value, adata_cls, wrapper_cls, wrappers or {})


def _convert(value, adata_cls, wrapper_cls, wrappers):
    if adata_cls is not None and isinstance(value, adata_cls):
        known = wrappers.get(id(value))
        if known is not None and known.adata is value:
            return known
        try:
            return wrapper_cls(value, validate=False)
        except (TypeError, ValueError) as exc:
            warnings.warn(f'AnnData result returned unwrapped (not a valid sctidy_object: {exc})',
                          UserWarning, stacklevel=4)
            return value
    kind = type(value)
    if kind is dict or kind is sctidy_dict:
        return sctidy_dict((k, _convert(v, adata_cls, wrapper_cls, wrappers)) for k, v in value.items())
    if kind is list or kind is tuple:
        return kind(_convert(v, adata_cls, wrapper_cls, wrappers) for v in value)
    return value


_WRAP_MODES = ('always', 'input')


@overload
def sctidy_io(function: Function, *, unwrap: bool = ..., wrap: str = ...) -> Function: ...
@overload
def sctidy_io(function: None = None, *, unwrap: bool = ...,
              wrap: str = ...) -> Callable[[Function], Function]: ...


def sctidy_io(function=None, *, unwrap=True, wrap='always'):
    """Decorator: scTidy types at the user boundary, native objects inside (see module doc).

    Apply it outermost (above ``single_threaded``) so that the caller seen here is
    the real caller. ``@sctidy_io(unwrap=False)`` is for a function that itself
    replaces a wrapper's AnnData in place (``filter_qc(inplace=True)``): its
    ``sctidy_object`` arguments are passed through unchanged (``sctidy_dict``
    arguments still become plain dicts) and only the result is converted.

    ``wrap='input'`` keeps the shape of the input: scTidy inputs are accepted and
    the result is converted only when an argument held a ``sctidy_object`` or
    ``sctidy_dict``; an all-native call (AnnData, dict, DataFrame) gets the native
    result back, from any caller. Used for AnnData-native accessors and editors
    whose AnnData -> AnnData contract is public.
    """
    if wrap not in _WRAP_MODES:
        raise ValueError(f'wrap must be one of {_WRAP_MODES}')
    if function is None:
        return lambda f: sctidy_io(f, unwrap=unwrap, wrap=wrap)

    @wraps(function)
    def wrapper(*args, **kwargs):
        wrappers = {}
        tidy = wrap == 'input' and (_has_sctidy(args) or _has_sctidy(kwargs))
        args = _boundary_args(args, wrappers, unwrap)
        kwargs = _boundary_args(kwargs, wrappers, unwrap)
        if wrap == 'input':
            if not tidy:
                return function(*args, **kwargs)    # native in -> native out
        elif not wrappers and _from_package(sys._getframe(1)):
            return function(*args, **kwargs)        # internal call on native objects
        return to_sctidy(function(*args, **kwargs), wrappers)
    wrapper._sctidy_io = True
    return wrapper


def _has_sctidy(value):
    """True when ``value`` is, or holds in a dict/list/tuple, a sctidy_object or sctidy_dict."""
    _, wrapper_cls = _types()
    if wrapper_cls is not None and isinstance(value, wrapper_cls):
        return True
    kind = type(value)
    if kind is sctidy_dict:
        return True
    if kind is dict:
        return any(_has_sctidy(v) for v in value.values())
    if kind is list or kind is tuple:
        return any(_has_sctidy(v) for v in value)
    return False


def _boundary_args(value, wrappers, unwrap):
    if unwrap:
        return unwrap_sctidy(value, wrappers)
    _, wrapper_cls = _types()
    if wrapper_cls is not None:                     # record wrappers, keep them in place
        _unwrap(value, wrapper_cls, wrappers)
    return plain_dicts(value)


PASSTHROUGH_CODES.add(sctidy_io(lambda: None).__code__)
