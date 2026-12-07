"""``ScTidyDict``: the dict type returned by ScTidy functions with several results.

A plain ``dict`` subclass, so every dict operation, ``json``/``pickle`` and
``isinstance(x, dict)`` keep working. It adds :meth:`ScTidyDict.pick_sub_dict`.
This module imports nothing heavy (no pandas, AnnData or SciPy).
"""

__all__ = ['ScTidyDict']

_MISSING = ('error', 'ignore')


class ScTidyDict(dict):
    """Dict of named results (``dict`` subclass) with ``pick_sub_dict``.

    ScTidy functions that return several results return a ``ScTidyDict``; AnnData values inside it
    are ``ScTidyObject`` and nested dicts are ``ScTidyDict`` too. It is otherwise a normal dict.

    Examples
    --------
    >>> from sctidy.sc_tidy_dict import ScTidyDict
    >>> results = ScTidyDict(plots=plots, thresholds=thresholds)
    """

    __slots__ = ()

    def pick_sub_dict(self, keys, *, missing='error'):
        """Sub-dictionary with the given keys, in the order given.

        Parameters
        ----------
        keys : required
            One key (a string) or a list/tuple of keys.
        missing : default 'error'
            ``'error'`` raises ``KeyError`` listing every key that is not present; ``'ignore'``
            skips missing keys.

        Returns
        -------
        ``ScTidyDict`` — The selected entries; values are the same objects (not copies).

        Examples
        --------
        >>> from sctidy.sc_tidy_dict import ScTidyDict
        >>> plots = ScTidyDict(scatter=1, violin=2, density=3).pick_sub_dict(['violin', 'scatter'])
        """
        if missing not in _MISSING:
            raise ValueError(f"missing must be 'error' or 'ignore', not {missing!r}")
        if isinstance(keys, (str, bytes)):
            keys = [keys]
        elif isinstance(keys, (dict, set, frozenset)) or not hasattr(keys, '__iter__'):
            raise TypeError('keys must be one key (str) or a list/tuple of keys')
        keys = list(keys)
        absent = [k for k in keys if k not in self]
        if absent and missing == 'error':
            raise KeyError(f'keys not present: {absent!r}; available: {list(self)!r}')
        return ScTidyDict((k, self[k]) for k in dict.fromkeys(keys) if k in self)
