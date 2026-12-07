"""``ScTidyDict``: the dict type returned by ScTidy functions with several results.

A plain ``dict`` subclass, so every dict operation, ``json``/``pickle`` and
``isinstance(x, dict)`` keep working. It adds :meth:`ScTidyDict.pick_sub_dict` and, for a
``{sample_id: object}`` dict, :meth:`ScTidyDict.remove_sample_doublets`.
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

    def remove_sample_doublets(self, *, source='layer:counts', library_column='sample_id',
                               unassessed='keep', scdblfinder_arguments=None):
        """remove_sample_doublets on this ``{sample_id: object}`` dict.

        Parameters
        ----------
        source : default 'layer:counts'
            Integer counts source passed to ``run_scdblfinder`` (``'X'``, ``'raw'`` or
            ``'layer:<key>'``).
        library_column : default 'sample_id'
            Obs column of capture-library labels; must exist in every object.
        unassessed : default 'keep'
            Cells with NA class (libraries below ``min_cells``): ``'keep'``, ``'drop'`` or
            ``'error'``, as in ``remove_doublets``.
        scdblfinder_arguments : default None
            Optional dict of further ``run_scdblfinder`` keyword arguments (e.g.
            ``{'expected_doublet_rate': 0.06, 'random_seed': 1}``); ``source``, ``library_column``
            and ``inplace`` are not allowed here.

        Returns
        -------
        ``ScTidyDict`` ``{sample_id: ScTidyObject}`` in the same order.

        Examples
        --------
        >>> cleaned = samples.remove_sample_doublets(source='layer:counts', library_column='sample_id')
        """
        from sctidy._boundary import to_sctidy
        from sctidy.sc_doublets import remove_sample_doublets
        return to_sctidy(remove_sample_doublets(self, source=source, library_column=library_column,
                                                unassessed=unassessed,
                                                scdblfinder_arguments=scdblfinder_arguments))
