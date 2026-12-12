"""Pure-Python RDS reader: R ALTREP vectors (sort() wrappers, deferred as.character()).

The RDS bytes were written by R 4.4.3 (saveRDS, version 3, gzip) and are embedded here; the
expected strings are R's own as.character() output (identical in R 4.6.2). No R is needed.
"""
import base64

from sctidy.io._rds_reader import read_rds

_RDS = {
    'wrap_real': 'H4sIAAAAAAAAA4vgYmBgYGZgYWFmYGYFMhlYQ0PcdC2AjHdAzATEjAwsDJxAmrO8KLEgvig1MQdNgiUpsTgVKsYLFmdg4APif1AxEJvZ/gMDGDgwQGkeBhjghZsHwf8A5HAFkJQAAAA=',
    'wrap_int': 'H4sIAAAAAAAAA4vgYmBgYGZgYWFmYGYFMhlYQ0PcdC2AjHdAzATEjAwsDJxAmqe8KLEgPjOvJDU9tQhNjiUpsTgVKsYLFofQ/5DEmKHiTFA2L9wMCP4HAGwYAeWLAAAA',
    'defer_real': 'H4sIAAAAAAAAA4vgYmBgYGZgYWFmYGYFMhlYQ0PcdC2AjHdAzATEjAwsDJxAmj8lNS21qCg1Jb64pCgzLx1NmiUpsTgVKsYLFmdgEADif1AxPiAWsv/BAAYOEIrB+vichTyTnJQdfmRBxP+pgGlnnuyvaiYMDHZPfmzteJzx0V7K7NFrGWdd+6uhYHBI3KPsBVBd/QeQavZF9VBzIXwGhv9QGgYcIiG0s2B3yCet1wz2l41BwATJrSDwDwC+redUDgEAAA==',
    'defer_int': 'H4sIAAAAAAAAA4vgYmBgYGZgYWFmYGYFMhlYQ0PcdC2AjHdAzATEjAwsDJxAmj8lNS21qCg1Jb64pCgzLx1NmiUpsTgVKsYLFmdgEADif0hizCDxBiDx////v0jqQOAfAFhOdrSKAAAA',
    'sorted_df': 'H4sIAAAAAAAAA4vgYmBgYGZgYWFmYGYFMhlYQ0PcdC2AYsJADhMQv4PSjAwsDJxAmrO8KLEgvig1MQdNgiUpsTgVKsYLFmdg4APif1AxEJvZ/gMDGDgwQGkOBhjghZsHwSB9AhDXgc1nTIQxkmCMZKCtyE5gzUvMTS2G6mPCog9NeXJOYjFMOUyQKyWxJFEvrQhoEppyzqL8cj2YDWDXNgCJ/////wW5FgCAyvIeSgEAAA==',
}
# R: as.character(c(1.5, 2, 1e-20, 1e5, 123456, 1e15, 1e-5, 0.0001, 1/3, -2.5e10, NA, NaN, Inf,
#                   -Inf, 0, 100, 1234567890123456, 0.1 + 0.2))
_DEFERRED_REAL = ['1.5', '2', '1e-20', '1e+05', '123456', '1e+15', '1e-05', '1e-04', '0.333333333333333', '-2.5e+10', None, 'NaN', 'Inf', '-Inf', '0', '100', '1234567890123456', '0.3']

def _read(name, tmp_path):
    path = tmp_path / f'{name}.rds'
    path.write_bytes(base64.b64decode(_RDS[name]))
    assert path.read_bytes()[:2] == b'\x1f\x8b'           # gzip, as saveRDS writes
    return read_rds(path)


def test_sort_wrappers_written_as_pairlists(tmp_path):
    real = _read('wrap_real', tmp_path)                 # sort(c(3.5, 1, 2))
    assert real.sexptype == 14 and real.value.tolist() == [1.0, 2.0, 3.5]
    integer = _read('wrap_int', tmp_path)               # sort(c(3L, 1L, 2L))
    assert integer.sexptype == 13 and integer.value.tolist() == [1, 2, 3]
    frame = _read('sorted_df', tmp_path)                # data.frame(a = sort(...), b = letters[1:3])
    assert [column.value.tolist() for column in frame.value] == [[1.0, 2.0, 3.0], ['a', 'b', 'c']]


def test_deferred_strings_of_integers_and_doubles(tmp_path):
    assert _read('defer_int', tmp_path).value.tolist() == ['1', None, '-3']   # as.character(c(1L, NA, -3L))
    assert _read('defer_real', tmp_path).value.tolist() == _DEFERRED_REAL
