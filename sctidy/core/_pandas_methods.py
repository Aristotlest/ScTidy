"""Attach ``peek`` (``df.peek()``) and the table verbs of ``sctidy.core.verbs`` to pandas.

``df.<verb>(...)`` is ``sctidy.core.verbs.<verb>(df, ...)`` for the verbs that take a
table (``df.mutate``, ``df.arrange``, ``df.summarise`` ...). The four verbs whose
names pandas already uses for something else get an ``f_`` prefix instead:
``df.f_filter``, ``df.f_count``, ``df.f_rename``, ``df.f_join`` (pandas' own
``filter``/``count``/``rename``/``join`` are untouched). ``@name`` resolves in
the caller's scope as with the function form. Each returns a new DataFrame
(``group_by`` a ``GroupedFrame``), so calls chain:
``df.f_filter('x > @cut').arrange('x')``.
``df.colnames`` and ``df.rownames`` are read-only properties giving the column
and row names as lists (``obj.metadata.colnames``); ``df.type`` is the class name
(``'DataFrame'``) and ``df.shape`` is pandas' own ``(rows, columns)`` tuple. A
column named ``type`` is then read with ``df['type']``.

Registered once pandas is loaded: at ``import sctidy`` when pandas is already
imported, otherwise on the first top-level ``sctidy`` name or sctidy_object use.
An existing attribute of the same name on pandas (from pandas itself or
another package) is never replaced.
"""
import sys
import warnings

_registered = False

#: Verbs of ``sctidy.core.verbs`` that take a table first, attached as DataFrame methods.
TABLE_VERBS = ('filter', 'arrange', 'select', 'mutate', 'count', 'group_by', 'summarise', 'distinct',
               'rename', 'slice_head', 'slice_sample', 'join', 'separate', 'unite', 'bind_rows',
               'pivot_longer', 'pivot_wider', 'set_group_order')
#: Verbs whose names pandas.DataFrame already uses; attached as ``f_<verb>`` instead (fixed list,
#: so the method names do not depend on the installed pandas version).
PANDAS_NAMES = ('filter', 'count', 'rename', 'join')
PREFIX = 'f_'


def method_name(verb):
    """DataFrame method name of ``verb``: ``f_<verb>`` for the pandas names, else ``verb``."""
    return PREFIX + verb if verb in PANDAS_NAMES else verb


def _peek(self, n=10, *, max_columns=20, width=100):
    """Print the first ``n`` rows with a type row under the header; return ``self`` (sctidy ``peek``)."""
    from sctidy.core.object_display import peek
    return peek(self, n=n, max_columns=max_columns, width=width)


def _forwarder(verb):
    def method(self, /, *args, **kwargs):
        from sctidy.core import verbs
        return getattr(verbs, verb)(self, *args, **kwargs)
    name = method_name(verb)
    method.__name__ = method.__qualname__ = name
    method.__doc__ = (f'``df.{name}(...)`` is ``sctidy.core.verbs.{verb}(df, ...)``; '
                      f'see ``help(sctidy.core.verbs.{verb})``.')
    method._sctidy_verb = verb
    return method


#: DataFrame method name -> method; all share one code object.
VERB_METHODS = {method_name(verb): _forwarder(verb) for verb in TABLE_VERBS}

#: Read-only DataFrame properties: ``df.colnames`` / ``df.rownames`` (lists, like R).
NAME_PROPERTIES = ('colnames', 'rownames')


def _name_property(name):
    def get(self):
        from sctidy.core import verbs
        return getattr(verbs, name)(self)
    return property(get, doc=f'``df.{name}`` is ``sctidy.core.verbs.{name}(df)``: a list (read only).')


def _type(self):
    return type(self).__name__


#: ``df.type``: the class name, like ``sctidy_object.type`` / ``sctidy_dict.type`` (read only).
TYPE_PROPERTY = property(_type, doc="``df.type`` is the class name, ``'DataFrame'`` (read only).")

PROPERTIES = {**{name: _name_property(name) for name in NAME_PROPERTIES}, 'type': TYPE_PROPERTY}


def _attach(cls, name, value):
    """Set ``cls.name = value`` unless another attribute already has that name; True if it is ours."""
    current = getattr(cls, name, None)
    if current is None:
        setattr(cls, name, value)
        return True
    return current is value


def register():
    """Add ``peek`` (DataFrame, Series) and the table verbs (DataFrame) once pandas is imported."""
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
                          '(use sctidy.core.object_display.peek(df) instead)', UserWarning, stacklevel=2)
    from sctidy.core.function_params import _attach_function
    for method in (_peek, *VERB_METHODS.values()):
        _attach_function(method)                                        # df.f_filter.params()
    from sctidy.core._boundary import PASSTHROUGH_CODES
    PASSTHROUGH_CODES.add(next(iter(VERB_METHODS.values())).__code__)   # skipped by _caller_env
    taken = [name for name, method in {**VERB_METHODS, **PROPERTIES}.items()
             if not _attach(pd.DataFrame, name, method)]
    if taken:
        warnings.warn(f'pandas.DataFrame already has {", ".join(taken)}; sctidy did not replace them '
                      '(use the sctidy.core.verbs functions instead)', UserWarning, stacklevel=2)
