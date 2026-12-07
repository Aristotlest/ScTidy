"""Attach ``peek`` (``df.peek()``) and the ``df.tidy`` verb namespace to pandas.

``df.tidy.<verb>(...)`` is ``sctidy.verbs.<verb>(df, ...)`` for the verbs that
take a table (``filter``, ``mutate``, ``summarise`` ...); ``@name`` resolves in
the caller's scope as with the function form. The namespace avoids clashing
with pandas' own ``filter``, ``rename``, ``count`` and ``join``.

Registered once pandas is loaded: at ``import sctidy`` when pandas is already
imported, otherwise on the first top-level ``sctidy`` name or ScTidyObject use.
An existing ``peek`` or ``tidy`` attribute on pandas (from pandas itself or
another package) is never replaced.
"""
import sys
import warnings

_registered = False

#: Verbs offered as ``df.tidy.<verb>``: those of ``sctidy.verbs`` that take a table first.
TIDY_VERBS = ('filter', 'arrange', 'select', 'mutate', 'count', 'group_by', 'summarise', 'distinct',
              'rename', 'slice_head', 'slice_sample', 'join', 'separate', 'unite', 'bind_rows',
              'pivot_longer', 'pivot_wider', 'set_group_order')


def _peek(self, n=10, *, max_columns=20, width=100):
    """Print the first ``n`` rows with a type row under the header; return None (sctidy ``peek``)."""
    from sctidy.object_display import peek
    return peek(self, n=n, max_columns=max_columns, width=width)


def _forwarder(verb):
    def method(self, /, *args, **kwargs):
        from sctidy import verbs
        return getattr(verbs, verb)(self._frame, *args, **kwargs)
    method.__name__ = method.__qualname__ = verb
    method.__doc__ = (f'``df.tidy.{verb}(...)`` is ``sctidy.verbs.{verb}(df, ...)``; '
                      f'see ``help(sctidy.verbs.{verb})``.')
    return method


class TidyAccessor:
    """``df.tidy``: sctidy tidy verbs as DataFrame methods (``df.tidy.filter('x > @cut')``).

    Each method is ``sctidy.verbs.<verb>(df, ...)`` and returns what that verb returns
    (a new DataFrame, or a ``GroupedFrame`` for ``group_by``); ``df`` is never modified.
    """

    __slots__ = ('_frame',)

    def __init__(self, frame):
        self._frame = frame

    def __dir__(self):
        return sorted(set(TIDY_VERBS))

    def __repr__(self):
        return f'<sctidy tidy verbs for a {type(self._frame).__name__}: {", ".join(TIDY_VERBS)}>'


for _verb in TIDY_VERBS:
    setattr(TidyAccessor, _verb, _forwarder(_verb))
del _verb


def _passthrough_codes():
    from sctidy._boundary import PASSTHROUGH_CODES
    PASSTHROUGH_CODES.add(TidyAccessor.filter.__code__)   # one code object shared by all forwarders


def register():
    """Add ``peek`` (DataFrame, Series) and the ``tidy`` accessor (DataFrame) once pandas is imported."""
    global _registered
    if _registered:
        return
    pd = sys.modules.get('pandas')
    if pd is None:
        return
    _registered = True
    for cls in (pd.DataFrame, pd.Series):
        current = getattr(cls, 'peek', None)
        if current is None:
            cls.peek = _peek
        elif current is not _peek:
            warnings.warn(f'pandas.{cls.__name__} already has a peek attribute; sctidy did not replace it '
                          '(use sctidy.object_display.peek(df) instead)', UserWarning, stacklevel=2)
    current = getattr(pd.DataFrame, 'tidy', None)   # a registered accessor reads as its class
    if current is None:
        _passthrough_codes()
        pd.api.extensions.register_dataframe_accessor('tidy')(TidyAccessor)
    elif current is not TidyAccessor:
        warnings.warn('pandas.DataFrame already has a tidy attribute; sctidy did not replace it '
                      '(use the sctidy.verbs functions instead)', UserWarning, stacklevel=2)
