"""Every tutorial notebook: one argument per line in analysis calls, saved outputs."""
import ast
from pathlib import Path

import nbformat
import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted([*ROOT.glob('examples/*.ipynb'), *ROOT.glob('notebooks/*.ipynb')])
# These need local data that cannot ship with the repository (FASTQ + STAR, the CellPhoneDB
# database); their outputs come from the documented local run, not from CI.
LOCAL_DATA = {'fastq_tiny_validation.ipynb', 'cellphonedb_validation.ipynb'}
# Small NumPy/pandas/SciPy and builtin helpers may keep simple arguments on one line,
# e.g. np.arange(12, dtype=float).reshape(4, 3); analysis calls may not.
HELPER_ROOTS = {'np', 'numpy', 'pd', 'sparse', 'scipy', 'rng', 'math', 'random', 'range', 'Path',
                'isinstance', 'getattr', 'hasattr', 'gzip', 'open', 'iter', 'zip', 'enumerate', 'sorted',
                'min', 'max', 'round', 'len', 'print', 'stream', 'json', 'os', 'str', 'int', 'float',
                'list', 'dict', 'tuple', 'set'}


def code_cells(path):
    book = nbformat.read(path, as_version=4)
    return [c for c in book.cells if c.cell_type == 'code']


def root(func):
    while isinstance(func, (ast.Attribute, ast.Call, ast.Subscript)):
        func = func.func if isinstance(func, ast.Call) else func.value
    return func.id if isinstance(func, ast.Name) else None


def constant(node):
    return isinstance(node, ast.Constant) or (isinstance(node, ast.UnaryOp) and isinstance(node.operand, ast.Constant))


def simple(node):
    if isinstance(node, (ast.Tuple, ast.List)):
        return all(simple(e) for e in node.elts)
    if isinstance(node, ast.Lambda):
        return True
    if isinstance(node, ast.BinOp):
        return simple(node.left) and simple(node.right)
    if isinstance(node, ast.Call):
        return exempt(node)
    return (constant(node) or isinstance(node, ast.Name) or
            (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)))


def exempt(call):
    if not call.keywords and all(constant(a) for a in call.args):
        return True
    return root(call.func) in HELPER_ROOTS and all(simple(a) for a in call.args) and \
        all(simple(k.value) for k in call.keywords)


def crowded_calls(source):
    tree = ast.parse(source.replace('>>>', '|  '))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or exempt(node):
            continue
        arguments = [*node.args, *node.keywords]
        if len(arguments) < 2:
            continue
        lines = [a.lineno if isinstance(a, ast.keyword) and a.arg is None else
                 (a.value.lineno if isinstance(a, ast.keyword) else a.lineno) for a in arguments]
        if len(set(lines)) != len(lines) or node.lineno in lines:
            yield ast.get_source_segment(source.replace('>>>', '|  '), node)[:80]


@pytest.mark.parametrize('path', NOTEBOOKS, ids=lambda p: p.name)
def test_one_argument_per_line(path):
    crowded = [c for cell in code_cells(path) for c in crowded_calls(cell.source)]
    assert not crowded, crowded[:3]


@pytest.mark.parametrize('path', [p for p in NOTEBOOKS if p.name not in LOCAL_DATA], ids=lambda p: p.name)
def test_saved_outputs(path):
    cells = code_cells(path)
    assert [c.execution_count for c in cells] == list(range(1, len(cells) + 1)), 'run top to bottom once'
    assert any(c.outputs for c in cells), 'no saved output'
    errors = [c.source[:60] for c in cells for o in c.outputs if o.output_type == 'error']
    assert not errors, errors
