"""ScTidy: tidy scientific analysis facades for native AnnData workflows.

Submodules are imported explicitly, e.g. ``from sctidy.sc_qc import ...``.
Importing the package itself is lightweight; heavy scientific dependencies are
loaded only when a submodule (or a lazily exported name) is accessed.
"""

__version__ = '0.1.1'

_LAZY_EXPORTS = {'ScTidyObject': 'sctidy.sc_tidy_object'}

__all__ = ['__version__', *_LAZY_EXPORTS]


def __getattr__(name):
    # PEP 562 lazy export; unknown names must raise AttributeError so that
    # ``from sctidy import <submodule>`` falls back to importing the submodule.
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
    from importlib import import_module
    value = getattr(import_module(target), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_LAZY_EXPORTS))
