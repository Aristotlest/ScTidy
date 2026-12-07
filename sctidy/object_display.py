"""Bounded, stdout-only inspection of native objects; imports only stdlib."""
import datetime as _datetime
import inspect as _inspect
import itertools as _itertools
import sys as _sys
import types as _types

__all__ = ['glimpse', 'peek']


def _type_name(obj):
    cls = type(obj)
    module = type.__getattribute__(cls, '__module__')
    name = type.__getattribute__(cls, '__qualname__')
    return name if module == 'builtins' else module + '.' + name


def _loaded(obj, module, name):
    package = _sys.modules.get(module)
    cls = getattr(package, name, None) if package is not None else None
    return isinstance(cls, type) and issubclass(type(obj), cls)


def _clip(text, width):
    # Escape control characters so a value cannot introduce extra terminal lines.
    text = ''.join(c if c.isprintable() else ascii(c)[1:-1] for c in text)
    return text if len(text) <= width else text[:width - 3] + '...'


def _preview(obj, count, width, depth=0, seen=()):
    kind = type(obj)
    if kind is str:
        return _clip(repr(obj[:width]) + ('...' if len(obj) > width else ''), width)
    if kind is bytes:
        return _clip(repr(obj[:width]) + ('...' if len(obj) > width else ''), width)
    if obj is None or kind in (bool, float, complex):
        return repr(obj)
    if kind is int:
        return repr(obj) if obj.bit_length() <= width * 3 else '<int: large magnitude>'
    if kind in (_datetime.date, _datetime.datetime, _datetime.time, _datetime.timedelta):
        return _clip(repr(obj), width)
    pd = _sys.modules.get('pandas')
    if pd is not None:
        if obj is pd.NA:
            return '<NA>'
        if obj is pd.NaT:
            return 'NaT'
        if kind in (pd.Timestamp, pd.Timedelta):
            return _clip(repr(obj), width)
    if _loaded(obj, 'numpy', 'generic'):
        if _loaded(obj, 'numpy', 'str_'):
            return _preview(str(obj[:width]), count, width)
        if _loaded(obj, 'numpy', 'bytes_'):
            return _preview(bytes(obj[:width]), count, width)
        if obj.dtype.kind in 'biufcmM':
            return _clip(repr(obj), width)
        return '<' + _type_name(obj) + '>'
    if kind in (dict, list, tuple, set, frozenset, range):
        if id(obj) in seen:
            return '<cycle>'
        if depth >= 3:
            return '<' + kind.__name__ + ' len=' + str(len(obj)) + '>'
        if kind is range:
            return _clip(repr(obj), width)
        opening, closing = ('{', '}') if kind in (dict, set, frozenset) else ('[', ']') if kind is list else ('(', ')')
        pieces = []
        source = obj.items() if kind is dict else obj
        for value in _itertools.islice(source, count):
            if kind is dict:
                key, value = value
                text = _preview(key, count, width, depth + 1, seen + (id(obj),)) + ': '
            else:
                text = ''
            text += _preview(value, count, width, depth + 1, seen + (id(obj),))
            pieces.append(text)
            if sum(map(len, pieces)) >= width:
                break
        if len(obj) > len(pieces):
            pieces.append('...')
        return _clip(opening + ', '.join(pieces) + closing, width)
    return '<' + _type_name(obj) + '>'


def _values(obj, count, width):
    size = len(obj)
    values = [_preview(obj[i], count, width) for i in range(min(size, count))]
    if size > count:
        values.append('...')
    return _clip('[' + ', '.join(values) + ']', width)


def _dtype(dtype, count, width):
    if _loaded(dtype, 'pandas', 'CategoricalDtype'):
        categories = dtype.categories
        return ('category ordered=' + str(dtype.ordered) + ' categories=' +
                ('None' if categories is None else _values(categories, count, width)))
    return _clip(str(dtype), width)


def _table_lines(obj, count, columns, width, values=True, prefix=''):
    yield prefix + 'shape=' + str(obj.shape)
    yield prefix + 'index=' + _type_name(obj.index) + '; columns=' + _type_name(obj.columns)
    for position in range(min(len(obj.columns), columns)):
        series = obj.iloc[:, position]
        # Separate dtype from values: long labels/values cannot hide the dtype.
        yield (prefix + '[' + str(position) + '] ' + _preview(obj.columns[position], count, max(10, width // 3)) +
               ' dtype=' + _dtype(series.dtype, count, width))
        if values:
            yield prefix + '  values=' + _values(series.array, count, width)
    if len(obj.columns) > columns:
        yield prefix + '... columns omitted'


def _signature(obj, count, width):
    try:
        signature = _inspect.signature(obj, follow_wrapped=False, eval_str=False)
    except (ValueError, TypeError):
        return '(signature unavailable)'
    parts = []
    for param in _itertools.islice(signature.parameters.values(), count):
        prefix = '*' if param.kind is param.VAR_POSITIONAL else '**' if param.kind is param.VAR_KEYWORD else ''
        text = prefix + param.name + ':' + param.kind.name
        if param.default is not param.empty:
            text += '=' + _preview(param.default, count, width)
        parts.append(text)
    if len(signature.parameters) > count:
        parts.append('...')
    return _clip('(' + ', '.join(parts) + ')', width)


def glimpse(obj, *, max_items=5, max_columns=20, width=100):
    """Print a bounded native-object summary to current stdout and return None.

    No display hooks, scientific imports, mutation, saving, or iterator consumption.
    Unknown objects receive only a type summary; third-party coverage is finite.

    Parameters
    ----------
    obj : required
        Object to summarise.
    max_items : default 5
        Positive integer: maximum values/items previewed per column or container.
    max_columns : default 20
        Positive integer: maximum columns or mapping keys listed.
    width : default 100
        Integer >= 40: maximum characters per printed line.

    Returns
    -------
    ``None`` (output is printed).

    Examples
    --------
    >>> from sctidy.object_display import glimpse
    >>> glimpse(obj, max_items=3)
    """
    for name, value in (('max_items', max_items), ('max_columns', max_columns), ('width', width)):
        if type(value) is not int:
            raise TypeError(name + ' must be a positive integer (not bool)')
        if value < (40 if name == 'width' else 1):
            raise ValueError(name + (' must be >= 40' if name == 'width' else ' must be positive'))

    def emit(text):
        print(_clip(text, width))

    emit('type=' + _type_name(obj))
    if _loaded(obj, 'anndata', 'AnnData'):
        emit('n_obs=' + str(obj.n_obs) + ' n_vars=' + str(obj.n_vars) + ' shape=' + str(obj.shape))
        emit('isbacked=' + str(obj.isbacked) + ' is_view=' + str(obj.is_view))
        for name in ('obs', 'var'):
            emit(name + ':')
            for line in _table_lines(getattr(obj, name), max_items, max_columns, width, values=False, prefix='  '):
                emit(line)
        for name in ('layers', 'obsm'):
            mapping = getattr(obj, name)
            keys = list(_itertools.islice(mapping.keys(), max_columns))
            emit(name + ' keys=' + _preview(keys, max_columns, width) + (' ...' if len(mapping) > max_columns else ''))
    elif _loaded(obj, 'scipy.sparse', 'spmatrix') or _loaded(obj, 'scipy.sparse', 'sparray'):
        emit('shape=' + str(obj.shape) + ' dtype=' + str(obj.dtype))
        emit('format=' + obj.format + ' nnz=' + str(obj.nnz))
    elif _loaded(obj, 'pandas', 'DataFrame'):
        for line in _table_lines(obj, max_items, max_columns, width):
            emit(line)
    elif (_loaded(obj, 'pandas', 'Series') or _loaded(obj, 'pandas', 'Index') or
          _loaded(obj, 'pandas', 'Categorical') or
          _loaded(obj, 'pandas.api.extensions', 'ExtensionArray')):
        emit('shape=' + str(obj.shape) + ' length=' + str(len(obj)))
        if _loaded(obj, 'pandas', 'Series') or _loaded(obj, 'pandas', 'Index'):
            emit('name=' + _preview(obj.name, max_items, width))
        if _loaded(obj, 'pandas', 'MultiIndex'):
            emit('names=' + _preview(list(obj.names[:max_columns]), max_columns, width))
            for level in range(min(obj.nlevels, max_columns)):
                emit('level[' + str(level) + '] dtype=' + _dtype(obj.levels[level].dtype, max_items, width))
        emit('dtype=' + _dtype(obj.dtype, max_items, width))
        data = obj.array if _loaded(obj, 'pandas', 'Series') else obj
        emit('values=' + _values(data, max_items, width))
    elif _loaded(obj, 'numpy', 'ndarray'):
        emit('shape=' + str(obj.shape) + ' dtype=' + str(obj.dtype))
        # Convert only a few flat offsets into coordinates. Never flatten/copy data.
        values = []
        np = _sys.modules['numpy']
        masked = _loaded(obj, 'numpy.ma', 'MaskedArray')
        for offset in range(min(obj.size, max_items)):
            index = np.unravel_index(offset, obj.shape) if obj.ndim else ()
            value = obj[index]
            values.append('<masked>' if masked and value is np.ma.masked else _preview(value, max_items, width))
        if obj.size > max_items:
            values.append('...')
        emit('values=[' + ', '.join(values) + ']')
    elif type(obj) in (_types.FunctionType, _types.BuiltinFunctionType):
        emit('name=' + obj.__module__ + '.' + obj.__qualname__ if obj.__module__ else 'name=' + obj.__qualname__)
        emit('signature=' + _signature(obj, max_items, width))
    else:
        if type(obj) in (dict, list, tuple, set, frozenset, range, str, bytes):
            emit('length=' + str(len(obj)))
        emit('value=' + _preview(obj, max_items, width))
    return None


def _type_tag(series):
    """Short column type tag shown under the column name (tibble-like)."""
    dtype = series.dtype
    if _loaded(dtype, 'pandas', 'CategoricalDtype'):
        return '<ord>' if dtype.ordered else '<fct>'
    kind = getattr(dtype, 'kind', 'O')
    if kind == 'b':
        return '<lgl>'
    if kind in 'iu':
        return '<int>'
    if kind == 'f':
        return '<dbl>'
    if kind == 'c':
        return '<cpl>'
    if kind == 'M':
        return '<dttm>'
    if kind == 'm':
        return '<drtn>'
    if _loaded(dtype, 'pandas', 'StringDtype'):
        return '<chr>'
    if kind == 'O':
        infer = _sys.modules['pandas'].api.types.infer_dtype
        return '<chr>' if infer(series, skipna=True) == 'string' else '<obj>'
    return '<' + _clip(str(dtype), 12) + '>'


def peek(obj, *, n=10, max_columns=20, width=100):
    """Print the first ``n`` rows of a DataFrame with a type row under the header; return None.

    Display only: no mutation, saving or display hooks. A Series is shown as one column.
    Type tags: <chr> text, <int> integer, <dbl> float, <lgl> boolean, <fct>/<ord>
    categorical, <dttm> datetime, <drtn> timedelta, <cpl> complex, <obj> mixed objects.

    Parameters
    ----------
    obj : required
        pandas DataFrame or Series.
    n : default 10
        Positive integer: number of leading rows shown.
    max_columns : default 20
        Positive integer: maximum columns shown (fewer if they do not fit in ``width``).
    width : default 100
        Integer >= 40: maximum characters per printed line.

    Returns
    -------
    ``None`` (output is printed).

    Examples
    --------
    >>> from sctidy.object_display import peek
    >>> peek(df, n=5)
    >>> obj.metadata.peek(5)   # same output, as a DataFrame method
    """
    for name, value in (('n', n), ('max_columns', max_columns), ('width', width)):
        if type(value) is not int:
            raise TypeError(name + ' must be a positive integer (not bool)')
        if value < (40 if name == 'width' else 1):
            raise ValueError(name + (' must be >= 40' if name == 'width' else ' must be positive'))
    if _loaded(obj, 'pandas', 'Series'):
        obj = obj.to_frame(name=0 if obj.name is None else obj.name)
    elif not _loaded(obj, 'pandas', 'DataFrame'):
        raise TypeError('peek shows a pandas DataFrame or Series; got ' + _type_name(obj) +
                        ' (use glimpse for other objects, or pass e.g. adata.obs)')
    n_rows, n_cols = obj.shape
    head = obj.iloc[:n]
    shown = len(head)
    cell = max(10, width // 3)
    index = [_clip(str(v), cell) for v in head.index]
    index_width = max([len(v) for v in index] + [0])
    columns, used = [], index_width
    for position in range(min(n_cols, max_columns)):
        series = head.iloc[:, position]
        if _loaded(series.dtype, 'pandas', 'CategoricalDtype'):
            series = series.astype(object)   # to_string would append a Categories footer
        values = (series.to_string(index=False, header=False).split('\n')[:shown] if shown else [])
        values = [_clip(v.strip(), cell) for v in values]
        label = _clip(str(obj.columns[position]), cell)
        tag = _type_tag(obj.iloc[:, position])
        size = max([len(label), len(tag)] + [len(v) for v in values])
        if columns and used + 1 + size > width:
            break
        columns.append((label, tag, values, size))
        used += 1 + size
    print('# DataFrame: ' + str(n_rows) + ' x ' + str(n_cols))
    print(' ' * index_width + ''.join(' ' + label.rjust(size) for label, _, _, size in columns))
    print(' ' * index_width + ''.join(' ' + tag.rjust(size) for _, tag, _, size in columns))
    for row in range(shown):
        print(index[row].ljust(index_width) +
              ''.join(' ' + values[row].rjust(size) for _, _, values, size in columns))
    if n_rows > shown:
        print('# ... ' + str(n_rows - shown) + ' more rows')
    if len(columns) < n_cols:
        rest = [str(c) for c in obj.columns[len(columns):len(columns) + max_columns]]
        more = ', '.join(rest) + (', ...' if n_cols - len(columns) > max_columns else '')
        print(_clip('# ... ' + str(n_cols - len(columns)) + ' more columns: ' + more, width))
    return None
