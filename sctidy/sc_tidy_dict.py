"""``ScTidyDict``: the dict type returned by ScTidy functions with several results.

A plain ``dict`` subclass, so every dict operation, ``json``/``pickle`` and
``isinstance(x, dict)`` keep working. It adds :meth:`ScTidyDict.pick_sub_dict` and, for a
``{sample_id: object}`` dict, :meth:`ScTidyDict.write_h5ad` and
:meth:`ScTidyDict.remove_doublets_scdblfinder`.
This module imports nothing heavy (no pandas, AnnData or SciPy).
"""

__all__ = ['ScTidyDict']

_MISSING = ('error', 'ignore')


class ScTidyDict(dict):
    """Dict of named results (``dict`` subclass) with ``pick_sub_dict``.

    ScTidy functions that return several results return a ``ScTidyDict``; AnnData values inside it
    are ``ScTidyObject`` and nested dicts are ``ScTidyDict`` too. It is otherwise a normal dict;
    ``results.type`` is the class name ``'ScTidyDict'`` (read only).

    Examples
    --------
    >>> from sctidy.sc_tidy_dict import ScTidyDict
    >>> results = ScTidyDict(plots=plots, thresholds=thresholds)
    """

    __slots__ = ()

    @property
    def type(self):
        """Class name, ``'ScTidyDict'`` (read only)."""
        return type(self).__name__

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

    def write_h5ad(self, directory, *, overwrite=False, **kwargs):
        """Writes a ``{key: object}`` dict to a directory: one ``.h5ad`` per key plus a manifest.

        Parameters
        ----------
        directory : required
            Output directory; created if absent (its parent must exist).
        overwrite : default False
            Python bool. ``False`` raises ``FileExistsError`` when the manifest or any target file
            already exists; ``True`` replaces them. Other files are never deleted.
        **kwargs
            Passed to ``AnnData.write_h5ad`` for every file (e.g. ``compression='gzip'``).

        Returns
        -------
        ``None``.

        Examples
        --------
        >>> samples.write_h5ad('samples_h5ad')
        """
        from sctidy._h5ad_io import write_dict
        write_dict(self, directory, overwrite=overwrite, **kwargs)

    def remove_doublets_scdblfinder(self, *, source='layer:counts', library_column='sample_id',
                                    unassessed='keep', expected_doublet_rate=None,
                                    cluster_column=None, n_features=1352, n_components=20,
                                    n_artificial=None, n_iter=3, min_cells=30, random_seed=42,
                                    overwrite=False):
        """remove_doublets_scdblfinder on this ``{sample_id: object}`` dict.

        Parameters
        ----------
        source : default 'layer:counts'
            Integer counts source: ``'X'``, ``'raw'`` or ``'layer:<key>'``.
        library_column : default 'sample_id'
            Obs column of capture-library labels; must exist in every object.
        unassessed : default 'keep'
            Cells with NA class (libraries below ``min_cells``): ``'keep'``, ``'drop'`` or
            ``'error'``, as in ``remove_doublets``.
        expected_doublet_rate : default None
            Rate strictly between 0 and 1, as a scalar or a mapping covering exactly the observed
            libraries of each object. ``None`` uses the 10x heuristic ``0.008 * n_library_cells /
            1000`` and warns; other chemistries require an explicit rate.
        cluster_column : default None
            Optional obs column of cluster labels; enables the scDblFinder cluster-based doublet
            simulation. ``None`` uses random-pair simulation.
        n_features : default 1352
            Integer >= 3: number of features selected for scoring.
        n_components : default 20
            Integer >= 2: number of principal components (capped by the data size).
        n_artificial : default None
            Integer >= 10: number of artificial doublets. ``None`` uses ``min(25000, max(1500,
            ceil(0.8 * n_cells), 10 * n_clusters**2))`` (the cluster term only with
            ``cluster_column``).
        n_iter : default 3
            Integer >= 1: number of classifier training iterations.
        min_cells : default 30
            Integer >= 10: minimum number of nonzero cells for a library to be scored.
        random_seed : default 42
            Integer in [0, 2**32-1]; a per-library seed is derived from it and the library label.
        overwrite : default False
            Python bool. Must be ``True`` when scDblFinder columns or record already exist.

        Returns
        -------
        ``ScTidyDict`` ``{sample_id: ScTidyObject}`` in the same order.

        Examples
        --------
        >>> cleaned = samples.remove_doublets_scdblfinder(expected_doublet_rate=0.06)
        """
        from sctidy._boundary import to_sctidy
        from sctidy.sc_doublets import remove_doublets_scdblfinder
        return to_sctidy(remove_doublets_scdblfinder(
            self, source=source, library_column=library_column, unassessed=unassessed,
            expected_doublet_rate=expected_doublet_rate, cluster_column=cluster_column,
            n_features=n_features, n_components=n_components, n_artificial=n_artificial,
            n_iter=n_iter, min_cells=min_cells, random_seed=random_seed, overwrite=overwrite))
