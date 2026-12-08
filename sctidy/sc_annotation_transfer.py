"""Exact shared-barcode label transfer; no prediction, registry or persistence."""
from collections.abc import Sequence

import numpy as np
import pandas as pd

from sctidy.sc_integration import _copy_uns
from sctidy.sc_subcluster import _detach
from sctidy.sc_tidy_object import sctidy_object
from sctidy.single_cell import _ids, _validate, transfer_annotations
from sctidy._threads import single_threaded


def _native(value):
    a = value.adata if isinstance(value, sctidy_object) else value
    _validate(a)
    if a.isbacked:
        raise ValueError('backed AnnData is unsupported; call .to_memory() explicitly')
    if not a.n_obs or not a.n_vars:
        raise ValueError('empty objects are unsupported')
    return a


def _candidate(a):
    """Detach ordinary metadata, restoring aligned frames from the actual input."""
    result = _detach(a.copy())
    # AnnData native copying can lose DataFrame attrs in aligned mappings.
    for axis in ('obsm', 'varm'):
        for key, value in getattr(a, axis).items():
            if isinstance(value, pd.DataFrame):
                getattr(result, axis)[key] = _copy_uns(value)
    if a.raw is not None:
        result.raw.var.attrs = _copy_uns(a.raw.var.attrs)
        for key, value in a.raw.varm.items():
            result.raw.varm[key] = _copy_uns(value)
    return result


@single_threaded
def transfer_cell_labels(data, source, *, columns, overwrite=True,
                         unmatched='keep', source_only='error',
                         missing_labels='error', inplace=False,
                         output_column=None, fallback_column=None):
    """Transfer selected obs columns by exact shared IDs, preserving data axes.

    Supply output_column and fallback_column together to map one renamed source
    column onto parent annotations. Unmatched parents retain fallback values;
    source_only='ignore' also permits no shared cells in this mode. Unlike R,
    category levels and NA remain typed, not string-coerced.
    Default returns an independent object of the data's type. Inplace changes
    only data.obs, once all ordinary preparation has succeeded. Categorical
    reconciliation follows single_cell.transfer_annotations. See
    docs/ANNOTATION_TRANSFER.md for policy and ordinary-copy boundaries.

    Parameters
    ----------
    data : required
        Target in-memory AnnData or ``sctidy_object`` (not backed, not empty).
    source : required
        In-memory AnnData or ``sctidy_object`` providing the labels.
    columns : required
        Non-empty sequence of unique ``source.obs`` column names (not a single string; ``'obs_id'``
        not allowed).
    overwrite : default True
        Bool; required to replace existing target columns of the same name.
    unmatched : default 'keep'
        Target cells without a source match: ``'keep'`` (retain existing values, NA in new columns)
        or ``'error'``.
    source_only : default 'error'
        Source cells absent from the target: ``'error'`` or ``'ignore'``.
    missing_labels : default 'error'
        NA or empty-string labels in shared source cells: ``'error'`` or ``'propagate'``.
    inplace : default False
        Bool; commit the new ``obs`` to ``data`` and return it (views rejected).
    output_column : default None
        With ``fallback_column``, write the single selected source column under this new name;
        unmatched cells take the fallback value.
    fallback_column : default None
        Existing target ``obs`` column whose values are kept for unmatched cells; must be given
        together with ``output_column``.

    Returns
    -------
    Object of ``data``'s type with the transferred ``obs`` columns.

    Examples
    --------
    >>> from sctidy.sc_annotation_transfer import transfer_cell_labels
    >>> adata = transfer_cell_labels(adata, annotated_adata, columns=['celltype'], source_only='ignore')
    """
    a, b = _native(data), _native(source)
    for name, value in (('overwrite', overwrite), ('inplace', inplace)):
        if not isinstance(value, bool):
            raise TypeError(f'{name} must be bool')
    for name, value, allowed in (
        ('unmatched', unmatched, ('keep', 'error')),
        ('source_only', source_only, ('error', 'ignore')),
        ('missing_labels', missing_labels, ('error', 'propagate')),
    ):
        if not isinstance(value, str) or value not in allowed:
            raise ValueError(f'{name} must be one of {allowed}')
    if a.is_view and inplace:
        raise ValueError('inplace data view is unsupported; use default copy')
    if (isinstance(columns, (str, bytes)) or
            not isinstance(columns, (Sequence, pd.Index, np.ndarray))):
        raise ValueError('columns must be an explicit nonempty sequence of names')
    names = _ids(columns, 'columns').tolist()
    if not names or 'obs_id' in names:
        raise ValueError('columns must be nonempty and cannot include obs_id')
    if not pd.Index(names).isin(b.obs.columns).all():
        raise ValueError('unknown source columns')
    if (output_column is None) != (fallback_column is None):
        raise ValueError('output_column and fallback_column must be supplied together')
    if output_column is not None:
        if len(names) != 1:
            raise ValueError('renamed fallback transfer requires exactly one source column')
        if (not isinstance(output_column, str) or not output_column.strip()
                or output_column == 'obs_id' or output_column == fallback_column):
            raise ValueError('output_column must be a new non-ID name distinct from fallback_column')
        if not isinstance(fallback_column, str) or fallback_column not in a.obs:
            raise ValueError('fallback_column must name data metadata')
        from sctidy.sc_tidy_object import _record, _mapping
        if output_column == _mapping(_record(a), 'defaults').get('idents'):
            raise ValueError('output cannot overwrite active identities')
    destinations = names if output_column is None else [output_column]
    if not overwrite and any(name in a.obs for name in destinations):
        raise ValueError('existing columns require overwrite=True')
    shared = b.obs_names.isin(a.obs_names)
    if not shared.any() and output_column is None:
        raise ValueError('no shared barcodes')
    if source_only == 'error' and not shared.all():
        raise ValueError('source contains source-only barcodes')
    if unmatched == 'error' and not a.obs_names.isin(b.obs_names).all():
        raise ValueError('data contains unmatched barcodes')
    selected = b[shared, :].copy()
    # get_metadata intentionally normalizes categories; restore declared source levels.
    for name in names:
        original = b.obs[name]
        if isinstance(original.dtype, pd.CategoricalDtype):
            selected.obs[name] = pd.Categorical(
                selected.obs[name], categories=original.cat.categories,
                ordered=original.cat.ordered)
    if missing_labels == 'error' and selected.obs[names].isna().to_numpy().any():
        raise ValueError('missing labels in selected shared cells')
    # R map_seurat_subcluster_annotations.R also rejects empty strings (!nzchar).
    if missing_labels == 'error' and any(
            (selected.obs[name].astype(object) == '').to_numpy().any() for name in names):
        raise ValueError('empty-string labels in selected shared cells')

    candidate = _candidate(a)
    # Only the existing update path aligns/reconciles columns; never update a.
    if output_column is None:
        transfer_annotations(candidate, selected, columns=names,
                             overwrite=overwrite, inplace=True)
    else:
        values = candidate.obs[fallback_column].copy(deep=True)
        incoming = selected.obs[names[0]]
        if isinstance(values.dtype, pd.CategoricalDtype):
            extra = [v for v in pd.unique(incoming.dropna()) if v not in values.cat.categories]
            values = values.cat.add_categories(extra)
        values.loc[selected.obs_names] = incoming.to_numpy()
        from sctidy.single_cell import set_metadata
        frame = pd.DataFrame({'obs_id': candidate.obs_names, output_column: values.array})
        set_metadata(candidate, frame, columns=[output_column],
                     overwrite=overwrite, inplace=True)
    candidate.obs = _copy_uns(candidate.obs)
    # Construct the facade before the commit, so validation cannot fail after it.
    result = sctidy_object(candidate) if isinstance(data, sctidy_object) else candidate
    if inplace:
        a.obs = candidate.obs
        return data
    return result
