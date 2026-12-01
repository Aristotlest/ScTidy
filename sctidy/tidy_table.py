"""Pandas-only metadata helpers shared by ``single_cell`` and the tidy verbs.

Table operations (filter, select, mutate, rename, arrange, distinct, join, ...)
are the tidy verbs in ``sctidy.verbs``, which accept DataFrames directly. The
helpers here detach pandas buffers and object cells where practical; pandas
deep copies do not recursively isolate arbitrary nested/custom Python objects.
"""
import copy
import pandas as pd


def _metadata_columns(frame):
    if not frame.columns.is_unique:
        raise ValueError('duplicate column names')
    if any(not isinstance(c, str) or not c for c in frame.columns):
        raise ValueError('column names must be nonempty strings')


def _copy_metadata(frame):
    """Detach object cells as well as pandas buffers, without touching matrices.

    pandas deep copies (including copy.deepcopy(DataFrame)) do not recursively
    copy Python objects in cells. Keep extension/categorical dtypes intact.
    This is for ordinary metadata; arbitrary custom deepcopy implementations
    are not an isolation or side-effect guarantee.
    """
    _metadata_columns(frame)
    result = frame.copy(deep=True)
    for name in frame.columns:
        if pd.api.types.is_object_dtype(frame[name].dtype):
            try:
                values = [copy.deepcopy(value) for value in frame[name]]
            except Exception as exc:
                raise TypeError(f'cannot deepcopy metadata column {name!r}') from exc
            result[name] = pd.Series(values, index=frame.index, dtype=object)
    return result
