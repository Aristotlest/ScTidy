"""The shared private checks keep the behaviour of every module copy they replaced."""
import numpy as np
import pytest

from sctidy._utils import checks as _checks
import sctidy.stats.fgsea_gsea as fgsea_gsea
import sctidy.stats.gsva_analysis as gsva_analysis
import sctidy.stats.preranked_gsea as preranked_gsea
import sctidy.annotation.cnv as sc_cnv
import sctidy.io.input_checks as sc_input
import sctidy.qc.metrics as sc_qc
import sctidy.regulon.auc_plotting as sc_regulon_auc_plotting
import sctidy.pp.sctransform as sc_sctransform
import sctidy.spatial.banksy as spatial_banksy
import sctidy.pp.ucell_scoring as ucell_scoring

ODD = [True, False, np.bool_(True), 0, 1, 3, -1, np.int64(2), 2.0, 2.5, np.nan, np.inf, 'X', 'raw',
       'layer:', 'layer: ', 'layer:counts', 'obsm:x', None, [1]]


def _outcome(fn, *args):
    try:
        return ('ok', fn(*args))
    except Exception as error:  # noqa: BLE001 - compare the exact error
        return (type(error), str(error))


@pytest.mark.parametrize('value', ODD, ids=repr)
def test_python_bool(value):
    got = _outcome(_checks._python_bool, value, 'flag')
    if type(value) is bool:
        assert got == ('ok', value)
    else:
        assert got == (TypeError, 'flag must be Python bool')
    assert sc_cnv._bool is _checks._python_bool


@pytest.mark.parametrize('value', ODD, ids=repr)
def test_positive_integer_checks(value):
    integral = not isinstance(value, (bool, np.bool_)) and isinstance(value, (int, np.integer))
    got = _outcome(_checks._positive_integral, value, 'n')
    assert got == (('ok', int(value)) if integral and value >= 1
                   else (ValueError, 'n must be a positive integer'))
    got = _outcome(_checks._positive_python_int, value, 'n')
    plain = isinstance(value, int) and not isinstance(value, bool)
    assert got == (('ok', None) if plain and value >= 1
                   else (ValueError, 'n must be a positive integer.'))
    got = _outcome(_checks._integral_at_least, value, 'n', 2)
    assert got == (('ok', int(value)) if integral and value >= 2
                   else (ValueError, 'n must be an integer >= 2'))
    assert ucell_scoring._positive_int is _checks._positive_integral
    assert gsva_analysis._positive_int is preranked_gsea._positive_int is _checks._positive_python_int
    assert fgsea_gsea._int is sc_sctransform._int is _checks._integral_at_least


@pytest.mark.parametrize('value', ODD, ids=repr)
def test_flags_and_whole_numbers(value):
    is_bool = isinstance(value, (bool, np.bool_))
    assert _outcome(_checks._bool_flag, value, 'f') == (
        ('ok', bool(value)) if is_bool else (ValueError, 'f must be bool'))
    assert _outcome(_checks._r_logical_flag, value, 'f') == (
        ('ok', bool(value)) if is_bool else (ValueError, '`f` must be TRUE or FALSE.'))
    real = not is_bool and isinstance(value, (int, float, np.integer))
    expected = bool(real and np.isfinite(value) and float(value) == np.floor(value))
    assert bool(_checks._whole_number(value)) is expected
    assert sc_sctransform._flag is _checks._bool_flag
    assert sc_regulon_auc_plotting._whole is _checks._whole_number


@pytest.mark.parametrize('value', ODD, ids=repr)
def test_source_checks(value):
    spec = isinstance(value, str) and (value in ('X', 'raw') or value.startswith('layer:'))
    assert _outcome(_checks._source_spec, value) == (
        ('ok', value) if spec else (ValueError, "source must be 'X', an existing 'layer:<key>', or 'raw'"))
    named = isinstance(value, str) and (value in ('X', 'raw') or
                                        (value.startswith('layer:') and bool(value[6:].strip())))
    assert bool(_checks._is_source_name(value)) is named
    assert sc_cnv._source is spatial_banksy._source is _checks._source_spec
    assert sc_qc._source_name is sc_input._source_name is _checks._is_source_name


def test_warn_user_points_outside_the_package():
    with pytest.warns(UserWarning, match='careful') as record:
        _checks._warn_user('careful')
    assert record[0].filename == __file__
