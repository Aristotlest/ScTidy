"""One contract for every module-level scalar check named ``_bool``, ``_positive_int`` or ``_real``.

The copies differ in wording, exception type and range options, which is allowed. They must agree
on the input types: NumPy scalars are accepted like Python scalars, ``bool`` is never a number,
NaN/inf are never real numbers, and a returned value is a Python scalar. ``KNOWN`` lists the
copies that exist today; a new module-level copy fails ``test_no_new_copies`` (use
``sctidy._checks`` instead), and a removed copy must be removed from ``KNOWN``.
"""
import ast
import importlib
import inspect
from pathlib import Path

import numpy as np
import pytest

PACKAGE = Path(__file__).resolve().parents[1] / 'sctidy'
NAMES = ('_bool', '_positive_int', '_real')
KNOWN = {
    '_bool': {'gene_positions', 'sc_annotated_heatmap', 'scanpy_workflow', 'verbs'},
    '_positive_int': {'sc_ambient_rna', 'sc_markers', 'sc_regulon_cistarget', 'sc_regulon_io',
                      'scanpy_workflow', 'trajectory_sample_statistics'},
    '_real': {'fgsea_gsea', 'marker_similarity', 'sc_cellphonedb', 'sc_expression_comparison',
              'sc_fastmnn', 'sc_nichenet', 'sc_regulon_cistarget', 'sc_sample_density',
              'sc_singler', 'sc_snn_clustering', 'sc_workflow', 'trajectory_differential_expression',
              'visualization'},
}
# Same name, different job: checks a whole numeric column, not one scalar argument.
NOT_SCALAR = {('_real', 'sc_regulon_evidence')}


def _defined():
    found = {name: set() for name in NAMES}
    for path in sorted(PACKAGE.glob('*.py')):
        for node in ast.parse(path.read_text()).body:
            if isinstance(node, ast.FunctionDef) and node.name in NAMES:
                if (node.name, path.stem) not in NOT_SCALAR:
                    found[node.name].add(path.stem)
    return found


def _copies(name):
    return [pytest.param(getattr(importlib.import_module(f'sctidy.{module}'), name), id=module)
            for module in sorted(KNOWN[name])]


def _call(check, value):
    """Call with the label and, for range variants, a range that contains 1."""
    parameters = list(inspect.signature(check).parameters.values())[2:]
    extra = {}
    for p in parameters:
        if p.default is inspect.Parameter.empty:
            extra[p.name] = {'low': 0, 'high': 10}.get(p.name, 0)
    return check(value, 'x', **extra)


def _accepts(check, value):
    try:
        return True, _call(check, value)
    except (TypeError, ValueError):
        return False, None


def test_no_new_copies():
    assert _defined() == KNOWN


@pytest.mark.parametrize('check', _copies('_bool'))
@pytest.mark.parametrize('value', [True, False, np.bool_(True), np.bool_(False)], ids=repr)
def test_bool_accepts_numpy_bool(check, value):
    ok, result = _accepts(check, value)
    assert ok
    assert result is None or (type(result) is bool and result == bool(value))


@pytest.mark.parametrize('check', _copies('_bool'))
@pytest.mark.parametrize('value', [0, 1, np.int64(1), 1.0, 'True', 'False', None], ids=repr)
def test_bool_rejects_non_bool(check, value):
    assert not _accepts(check, value)[0]


@pytest.mark.parametrize('check', _copies('_positive_int'))
@pytest.mark.parametrize('value', [5, np.int64(5), np.int32(5), np.uint8(5)], ids=repr)
def test_positive_int_accepts_numpy_integers(check, value):
    ok, result = _accepts(check, value)
    assert ok
    assert result is None or (type(result) is int and result == 5)


@pytest.mark.parametrize('check', _copies('_positive_int'))
@pytest.mark.parametrize('value', [True, np.bool_(True), 5.0, np.float64(5.0), 0, -1, '5', None],
                         ids=repr)
def test_positive_int_rejects_bool_float_and_nonpositive(check, value):
    assert not _accepts(check, value)[0]


@pytest.mark.parametrize('check', _copies('_real'))
@pytest.mark.parametrize('value', [1, 1.0, np.float64(1.0), np.float32(1.0), np.int64(1)], ids=repr)
def test_real_accepts_numpy_numbers(check, value):
    ok, result = _accepts(check, value)
    assert ok
    assert result is None or (type(result) is float and result == 1.0)


@pytest.mark.parametrize('check', _copies('_real'))
@pytest.mark.parametrize('value', [True, np.bool_(True), np.nan, np.inf, -np.inf, '1', None],
                         ids=repr)
def test_real_rejects_bool_and_nonfinite(check, value):
    assert not _accepts(check, value)[0]
