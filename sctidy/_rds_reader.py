"""Minimal pure-Python reader for R ``saveRDS`` files (private).

Scope is deliberately narrow: what the NicheNet v2 prior files need. Supported
are XDR (big-endian binary) serialization versions 2 and 3, gzip-compressed or
uncompressed; NULL, symbols, pairlists (attributes), character, logical,
integer, double and raw vectors, lists, and the ALTREP classes R writes for
compact integer/real sequences and wrapped vectors. Any other SEXP type raises
``ValueError`` naming its type code; nothing is guessed. This is a data reader,
not an R interpreter: closures, environments, S4 objects, bytecode and
external pointers are rejected.

Values are returned as :class:`RObject` nodes. ``NA`` handling:

* double: ``NaN`` (R's ``NA_real_`` and ``NaN`` both become ``NaN``; the
  payload is kept so :func:`real_is_na` can tell them apart);
* integer/logical: the raw ``int32`` vector with ``NA_INTEGER`` (``-2**31``)
  kept, see :data:`NA_INTEGER`;
* character: ``None``.

:func:`to_pandas` converts data frames (including tibbles) to
:class:`pandas.DataFrame` and matrices with ``dimnames`` to a DataFrame.
"""
from dataclasses import dataclass, field
import gzip
import struct

import numpy as np

NA_INTEGER = -2 ** 31
_NA_REAL_LOW_WORD = 1954

# SEXP type codes (R serialize.c / Rinternals.h)
NILSXP, SYMSXP, LISTSXP, CLOSXP, ENVSXP = 0, 1, 2, 3, 4
CHARSXP, LGLSXP, INTSXP, REALSXP, CPLXSXP, STRSXP = 9, 10, 13, 14, 15, 16
VECSXP, EXPRSXP, RAWSXP, S4SXP = 19, 20, 24, 25
ALTREP_SXP, ATTRLISTSXP, ATTRLANGSXP = 238, 239, 240
BASEENV_SXP, EMPTYENV_SXP, GLOBALENV_SXP, NILVALUE_SXP, REFSXP = 241, 242, 253, 254, 255
MISSINGARG_SXP, UNBOUNDVALUE_SXP = 251, 252

_TYPE_NAMES = {
    0: 'NILSXP', 1: 'SYMSXP', 2: 'LISTSXP', 3: 'CLOSXP', 4: 'ENVSXP', 5: 'PROMSXP',
    6: 'LANGSXP', 7: 'SPECIALSXP', 8: 'BUILTINSXP', 9: 'CHARSXP', 10: 'LGLSXP',
    13: 'INTSXP', 14: 'REALSXP', 15: 'CPLXSXP', 16: 'STRSXP', 17: 'DOTSXP', 18: 'ANYSXP',
    19: 'VECSXP', 20: 'EXPRSXP', 21: 'BCODESXP', 22: 'EXTPTRSXP', 23: 'WEAKREFSXP',
    24: 'RAWSXP', 25: 'S4SXP', 238: 'ALTREP_SXP', 239: 'ATTRLISTSXP', 240: 'ATTRLANGSXP',
    241: 'BASEENV_SXP', 242: 'EMPTYENV_SXP', 243: 'BCREPREF', 244: 'BCREPDEF',
    245: 'GENERICREFSXP', 246: 'CLASSREFSXP', 247: 'PERSISTSXP', 248: 'PACKAGESXP',
    249: 'NAMESPACESXP', 250: 'BASENAMESPACE_SXP', 251: 'MISSINGARG_SXP',
    252: 'UNBOUNDVALUE_SXP', 253: 'GLOBALENV_SXP', 254: 'NILVALUE_SXP', 255: 'REFSXP',
}

# CHARSXP encoding bits in the "levels" field
_LATIN1_MASK, _UTF8_MASK, _BYTES_MASK, _ASCII_MASK = 1 << 2, 1 << 3, 1 << 1, 1 << 6


@dataclass
class RObject:
    """One deserialized R value: SEXP type code, payload and attributes."""

    sexptype: int
    value: object
    attributes: dict = field(default_factory=dict)

    @property
    def type_name(self):
        return _TYPE_NAMES.get(self.sexptype, str(self.sexptype))

    def attr(self, name, default=None):
        return self.attributes.get(name, default)

    @property
    def r_class(self):
        cls = self.attributes.get('class')
        return [] if cls is None else list(cls.value)


@dataclass(frozen=True)
class _Symbol:
    name: str


class RdsError(ValueError):
    """Unsupported or malformed R serialization stream."""


def _unsupported(code):
    raise RdsError(f'unsupported R SEXP type {code} ({_TYPE_NAMES.get(code, "unknown")}) '
                   'in rds stream; only plain vectors, lists, symbols, pairlists and '
                   'compact/wrapped ALTREP vectors are supported')


class _Reader:
    def __init__(self, buffer):
        self.buf = memoryview(buffer)
        self.pos = 0
        self.refs = []
        self.native_encoding = 'utf-8'

    def _int(self):
        (value,) = struct.unpack_from('>i', self.buf, self.pos)
        self.pos += 4
        return value

    def _length(self):
        n = self._int()
        if n == -1:
            upper, lower = self._int(), self._int()
            n = (upper << 32) + (lower & 0xFFFFFFFF)
        if n < 0:
            raise RdsError('negative vector length in rds stream')
        return n

    def _take(self, nbytes):
        end = self.pos + nbytes
        if end > len(self.buf):
            raise RdsError('truncated rds stream')
        chunk = self.buf[self.pos:end]
        self.pos = end
        return chunk

    def header(self):
        if bytes(self._take(2)) != b'X\n':
            raise RdsError('only XDR binary rds streams are supported (format "X")')
        version = self._int()
        self._int()           # writer R version
        self._int()           # minimal reader R version
        if version == 3:
            nelen = self._int()
            encoding = bytes(self._take(nelen)).decode('ascii', 'replace')
            self.native_encoding = _python_codec(encoding)
        elif version != 2:
            raise RdsError(f'unsupported serialization version {version}')
        return version

    def _attributes(self):
        pairlist = self.item()
        out = {}
        node = pairlist
        while node is not None and node.sexptype == LISTSXP:
            tag, car, cdr = node.value
            out[tag.name if isinstance(tag, _Symbol) else str(tag)] = car
            node = cdr
        return out

    def _charsxp(self, levels):
        n = self._int()
        if n == -1:
            return None
        raw = bytes(self._take(n))
        if levels & _LATIN1_MASK:
            return raw.decode('latin-1')
        if levels & (_UTF8_MASK | _ASCII_MASK):
            return raw.decode('utf-8')
        if levels & _BYTES_MASK:
            raise RdsError('bytes-encoded CHARSXP is unsupported')
        try:
            return raw.decode(self.native_encoding)
        except UnicodeDecodeError:
            return raw.decode('utf-8')

    def _strings(self, n):
        # Hot loop: inline CHARSXP decoding (no refs/attributes on CHARSXP).
        buf, pos = self.buf, self.pos
        unpack = struct.unpack_from
        out = np.empty(n, dtype=object)
        cache = {}
        native = self.native_encoding
        for i in range(n):
            flags, length = unpack('>ii', buf, pos)
            pos += 8
            if flags & 0xFF != CHARSXP:
                self.pos = pos - 8
                raise RdsError(f'expected CHARSXP in character vector, got type {flags & 0xFF}')
            if length == -1:
                out[i] = None
                continue
            raw = bytes(buf[pos:pos + length])
            pos += length
            levels = flags >> 12
            key = (levels & (_LATIN1_MASK | _BYTES_MASK), raw)
            value = cache.get(key)
            if value is None:
                if levels & _LATIN1_MASK:
                    value = raw.decode('latin-1')
                elif levels & _BYTES_MASK:
                    self.pos = pos
                    raise RdsError('bytes-encoded CHARSXP is unsupported')
                elif levels & (_UTF8_MASK | _ASCII_MASK):
                    value = raw.decode('utf-8')
                else:
                    try:
                        value = raw.decode(native)
                    except UnicodeDecodeError:
                        value = raw.decode('utf-8')
                cache[key] = value
            out[i] = value
        if pos > len(buf):
            raise RdsError('truncated rds stream')
        self.pos = pos
        return out

    def item(self):
        flags = self._int()
        code = flags & 0xFF
        levels = flags >> 12
        has_attr = bool(flags & (1 << 9))
        has_tag = bool(flags & (1 << 10))
        if code == NILVALUE_SXP:
            return None
        if code == REFSXP:
            index = flags >> 8
            if index == 0:
                index = self._int()
            return self.refs[index - 1]
        if code in (EMPTYENV_SXP, BASEENV_SXP, GLOBALENV_SXP, UNBOUNDVALUE_SXP,
                    MISSINGARG_SXP):
            _unsupported(code)
        if code == SYMSXP:
            name = self.item()          # CHARSXP printname
            symbol = _Symbol(name.value if isinstance(name, RObject) else str(name))
            self.refs.append(symbol)
            return symbol
        if code in (LISTSXP, ATTRLISTSXP):
            attributes = self._attributes() if has_attr else {}
            tag = self.item() if has_tag else None
            car = self.item()
            cdr = self.item()
            return RObject(LISTSXP, (tag, car, cdr), attributes)
        if code == ALTREP_SXP:
            return self._altrep()
        if code == CHARSXP:
            return RObject(CHARSXP, self._charsxp(levels))
        if code in (LGLSXP, INTSXP):
            n = self._length()
            value = np.frombuffer(self._take(4 * n), dtype='>i4').astype(np.int32)
        elif code == REALSXP:
            n = self._length()
            value = np.frombuffer(self._take(8 * n), dtype='>f8').astype(np.float64)
        elif code == RAWSXP:
            n = self._length()
            value = np.frombuffer(self._take(n), dtype=np.uint8).copy()
        elif code == STRSXP:
            value = self._strings(self._length())
        elif code in (VECSXP, EXPRSXP):
            n = self._length()
            value = [self.item() for _ in range(n)]
        else:
            _unsupported(code)
        attributes = self._attributes() if has_attr else {}
        return RObject(code, value, attributes)

    def _altrep(self):
        info = self.item()
        state = self.item()
        attr = self.item()
        cls = _pairlist_values(info)
        name = cls[0].name if cls and isinstance(cls[0], _Symbol) else '?'
        attributes = {}
        node = attr
        while isinstance(node, RObject) and node.sexptype == LISTSXP:
            tag, car, cdr = node.value
            attributes[tag.name if isinstance(tag, _Symbol) else str(tag)] = car
            node = cdr
        if name in ('compact_intseq', 'compact_realseq'):
            n, start, step = (float(x) for x in state.value[:3])
            seq = start + step * np.arange(int(n), dtype=np.float64)
            if name == 'compact_intseq':
                return RObject(INTSXP, seq.astype(np.int32), attributes)
            return RObject(REALSXP, seq, attributes)
        if name.startswith('wrap_') and isinstance(state, RObject) and state.sexptype in (VECSXP, LISTSXP):
            # wrap_real/wrap_integer/wrap_string (sort(), sorted columns): state is (vector, meta),
            # written as a list or as a pairlist (R >= 3.5 serializes it as a pairlist).
            inner = state.value[0] if state.sexptype == VECSXP else state.value[1]
            merged = dict(inner.attributes)
            merged.update(attributes)
            return RObject(inner.sexptype, inner.value, merged)
        if (name == 'deferred_string' and isinstance(state, RObject) and state.sexptype == LISTSXP
                and state.value[1].sexptype in (INTSXP, REALSXP)):
            # as.character() of an integer or double vector, expanded as R prints it.
            source = state.value[1]
            if source.sexptype == INTSXP:
                values = np.array([None if x == NA_INTEGER else str(int(x)) for x in source.value],
                                  dtype=object)
            else:
                values = np.array([_r_double_text(x, na) for x, na in
                                   zip(source.value, real_is_na(source.value))], dtype=object)
            return RObject(STRSXP, values, attributes)
        raise RdsError(f'unsupported R SEXP type {ALTREP_SXP} (ALTREP_SXP class {name!r}) '
                       'in rds stream')


def _r_double_text(value, na):
    """R as.character() of one double: 15 significant digits, fixed unless scientific is shorter."""
    if na:
        return None
    if np.isnan(value):
        return 'NaN'
    if np.isinf(value):
        return 'Inf' if value > 0 else '-Inf'
    if value == 0:
        return '0'
    digits = 15
    sci = f'{value:.{digits - 1}e}'
    mantissa, exponent = sci.split('e')
    if '.' in mantissa:
        mantissa = mantissa.rstrip('0').rstrip('.')
    exp = int(exponent)
    sci_text = f'{mantissa}e{"-" if exp < 0 else "+"}{abs(exp):02d}'
    significant = len(mantissa.replace('-', '').replace('.', ''))
    decimals = max(0, significant - 1 - exp)
    fixed_text = f'{value:.{decimals}f}'
    return fixed_text if len(fixed_text) <= len(sci_text) else sci_text


def _pairlist_values(node):
    out = []
    while isinstance(node, RObject) and node.sexptype == LISTSXP:
        out.append(node.value[1])
        node = node.value[2]
    return out


def _python_codec(name):
    key = name.strip().upper().replace('_', '-')
    if key in ('UTF-8', 'UTF8'):
        return 'utf-8'
    if key in ('LATIN1', 'ISO-8859-1', 'ISO8859-1'):
        return 'latin-1'
    if key in ('CP1252', 'WINDOWS-1252'):
        return 'cp1252'
    try:
        import codecs
        return codecs.lookup(name).name
    except LookupError:
        return 'utf-8'


def read_rds(path):
    """Deserialize an ``.rds`` file into an :class:`RObject` tree."""
    with open(path, 'rb') as handle:
        magic = handle.read(2)
    if magic == b'\x1f\x8b':
        with gzip.open(path, 'rb') as handle:
            data = handle.read()
    elif magic == b'X\n':
        with open(path, 'rb') as handle:
            data = handle.read()
    else:
        raise RdsError('rds file is neither gzip-compressed nor uncompressed XDR '
                       '(bzip2/xz/ascii formats are unsupported)')
    reader = _Reader(data)
    reader.header()
    result = reader.item()
    if reader.pos != len(reader.buf):
        raise RdsError('trailing bytes after the rds object')
    return result


def real_is_na(values):
    """Mask of R ``NA_real_`` (payload 1954) within a double vector, excluding NaN."""
    bits = np.asarray(values, dtype=np.float64).view(np.uint64)
    return np.isnan(values) & ((bits & 0xFFFFFFFF) == _NA_REAL_LOW_WORD)


def _row_names(obj, n):
    rn = obj.attr('row.names')
    if rn is None:
        return None
    if rn.sexptype == INTSXP:
        values = rn.value
        if len(values) == 2 and values[0] == NA_INTEGER:
            return None            # compact automatic row names c(NA, -n)
        return None if np.array_equal(values, np.arange(1, n + 1)) else [str(x) for x in values]
    if rn.sexptype == STRSXP:
        return list(rn.value)
    return None


def column_to_numpy(obj):
    """Plain NumPy/pandas-compatible vector for one atomic R vector."""
    if obj.sexptype == REALSXP:
        return obj.value
    if obj.sexptype == INTSXP:
        mask = obj.value == NA_INTEGER
        if mask.any():
            import pandas as pd
            return pd.arrays.IntegerArray(np.where(mask, 0, obj.value).astype(np.int32), mask)
        return obj.value
    if obj.sexptype == LGLSXP:
        if (obj.value == NA_INTEGER).any():
            import pandas as pd
            return pd.array([None if x == NA_INTEGER else bool(x) for x in obj.value],
                            dtype='boolean')
        return obj.value.astype(bool)
    if obj.sexptype == STRSXP:
        return obj.value
    raise RdsError(f'cannot convert R type {obj.type_name} to a column')


def to_pandas(obj):
    """Convert a data.frame/tibble or a matrix with dimnames to a DataFrame."""
    import pandas as pd
    if obj.sexptype == VECSXP and 'data.frame' in obj.r_class:
        names = list(obj.attr('names').value)
        n = len(obj.value[0].value) if obj.value else 0
        columns = {}
        for name, column in zip(names, obj.value):
            if column.sexptype not in (REALSXP, INTSXP, LGLSXP, STRSXP):
                raise RdsError(f'data.frame column {name!r} has unsupported type {column.type_name}')
            if column.sexptype == INTSXP and 'factor' in column.r_class:
                levels = list(column.attr('levels').value)
                codes = np.where(column.value == NA_INTEGER, -1, column.value - 1)
                columns[name] = pd.Categorical.from_codes(codes, categories=levels)
            else:
                columns[name] = column_to_numpy(column)
        frame = pd.DataFrame(columns)
        index = _row_names(obj, n)
        if index is not None:
            frame.index = pd.Index(index)
        return frame
    dim = obj.attr('dim')
    if dim is not None and obj.sexptype in (REALSXP, INTSXP, LGLSXP) and len(dim.value) == 2:
        nrow, ncol = (int(x) for x in dim.value)
        values = column_to_numpy(obj)
        if not isinstance(values, np.ndarray):
            raise RdsError('matrices with NA integers/logicals are unsupported')
        matrix = np.asarray(values).reshape((ncol, nrow)).T     # R is column-major
        dimnames = obj.attr('dimnames')
        rows = cols = None
        if dimnames is not None:
            rn, cn = dimnames.value
            rows = None if rn is None else list(rn.value)
            cols = None if cn is None else list(cn.value)
        return pd.DataFrame(matrix, index=rows, columns=cols, copy=False)
    raise RdsError(f'cannot convert R object of type {obj.type_name} '
                   f'(class {obj.r_class}) to a DataFrame')
