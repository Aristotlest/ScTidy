"""Attach ``peek`` (``df.peek()``) and the ``f_``-prefixed tidy verbs to pandas.

``df.f_<verb>(...)`` is ``sctidy.verbs.<verb>(df, ...)`` for the verbs that
take a table (``f_filter``, ``f_mutate``, ``f_summarise`` ...); ``@name``
resolves in the caller's scope as with the function form. The ``f_`` prefix
keeps them apart from pandas' own ``filter``, ``rename``, ``count`` and
``join``; each returns a new DataFrame (``f_group_by`` a ``GroupedFrame``), so
calls chain: ``df.f_filter('x > @cut').f_arrange('x')``.

Registered once pandas is loaded: at ``import sctidy`` when pandas is already
imported, otherwise on the first top-level ``sctidy`` name or ScTidyObject use.
An existing attribute of the same name on pandas (from pandas itself or
another package) is never replaced.
"""
import sys
import warnings

_registered = False

#: Verbs attached as ``DataFrame.f_<verb>``: those of ``sctidy.verbs`` that take a table first.
TABLE_VERBS = ('filter', 'arrange', 'select', 'mutate', 'count', 'group_by', 'summarise', 'distinct',
               'rename', 'slice_head', 'slice_sample', 'join', 'separate', 'unite', 'bind_rows',
               'pivot_longer', 'pivot_wider', 'set_group_order')
PREFIX = 'f_'


def _peek(self, n=10, *, max_columns=20, width=100):
    """Print the first ``n`` rows with a type row under the header; return None (sctidy ``peek``)."""
    from sctidy.object_display import peek
    return peek(self, n=n, max_columns=max_columns, width=width)


def _forwarder(verb):
    def method(self, /, *args, **kwargs):
        from sctidy import verbs
        return getattr(verbs, verb)(self, *args, **kwargs)
    method.__name__ = method.__qualname__ = PREFIX + verb
    method.__doc__ = (f'``df.{PREFIX}{verb}(...)`` is ``sctidy.verbs.{verb}(df, ...)``; '
                      f'see ``help(sctidy.verbs.{verb})``.')
    method._sctidy_verb = verb
    return method


#: ``f_<verb>`` name -> method; all share one code object.
VERB_METHODS = {PREFIX + verb: _forwarder(verb) for verb in TABLE_VERBS}


def _attach(cls, name, value):
    """Set ``cls.name = value`` unless another attribute already has that name; True if it is ours."""
    current = getattr(cls, name, None)
    if current is None:
        setattr(cls, name, value)
        return True
    return current is value


def register():
    """Add ``peek`` (DataFrame, Series) and the ``f_`` verbs (DataFrame) once pandas is imported."""
    global _registered
    if _registered:
        return
    pd = sys.modules.get('pandas')
    if pd is None:
        return
    _registered = True
    for cls in (pd.DataFrame, pd.Series):
        if not _attach(cls, 'peek', _peek):
            warnings.warn(f'pandas.{cls.__name__} already has a peek attribute; sctidy did not replace it '
                          '(use sctidy.object_display.peek(df) instead)', UserWarning, stacklevel=2)
    from sctidy._boundary import PASSTHROUGH_CODES
    PASSTHROUGH_CODES.add(next(iter(VERB_METHODS.values())).__code__)   # skipped by _caller_env
    taken = [name for name, method in VERB_METHODS.items() if not _attach(pd.DataFrame, name, method)]
    if taken:
        warnings.warn(f'pandas.DataFrame already has {", ".join(taken)}; sctidy did not replace them '
                      '(use the sctidy.verbs functions instead)', UserWarning, stacklevel=2)
