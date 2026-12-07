"""Attach ``peek`` as a pandas DataFrame/Series method (``df.peek()``).

Registered once pandas is loaded: at ``import sctidy`` when pandas is already
imported, otherwise on the first top-level ``sctidy`` name or ScTidyObject use.
An existing ``peek`` attribute on pandas (from pandas itself or another
package) is never replaced.
"""
import sys
import warnings

_registered = False


def _peek(self, n=10, *, max_columns=20, width=100):
    """Print the first ``n`` rows with a type row under the header; return None (sctidy ``peek``)."""
    from sctidy.object_display import peek
    return peek(self, n=n, max_columns=max_columns, width=width)


def register():
    """Add ``peek`` to ``pandas.DataFrame`` and ``pandas.Series`` once pandas is imported."""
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
