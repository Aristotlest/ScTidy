"""Single-threaded release contract: thread limits, restoration and worker parameters."""
import importlib
import inspect
import os
import subprocess
import sys
import threading
from pathlib import Path

from tests import _package

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import anndata as ad
import numba
from threadpoolctl import threadpool_info, threadpool_limits

from sctidy.core import _threads
from sctidy.core._threads import require_single_thread, single_thread, single_threaded
from sctidy.core.tidy_object import sctidy_object


def pool_threads():
    return sorted({pool['num_threads'] for pool in threadpool_info()})


@pytest.fixture
def two_threads():
    """Start every test from a caller setting above one thread."""
    np.ones((4, 4)) @ np.ones((4, 4))  # make sure BLAS is loaded
    saved = numba.get_num_threads()
    numba.set_num_threads(min(2, numba.config.NUMBA_NUM_THREADS))
    with threadpool_limits(limits=2):
        yield numba.get_num_threads(), pool_threads()
    numba.set_num_threads(saved)


def test_decorated_public_function_runs_single_threaded(two_threads):
    from sctidy.fastq import resources as fastq_resources
    seen = {}
    original = fastq_resources._available_cpus

    def probe():
        seen['pools'] = pool_threads()
        seen['numba'] = numba.get_num_threads()
        return original()
    fastq_resources._available_cpus = probe
    try:
        fastq_resources.resolve_fastq_resources(memory_gb=20)
    finally:
        fastq_resources._available_cpus = original
    assert seen == {'pools': [1], 'numba': 1}
    assert (numba.get_num_threads(), pool_threads()) == two_threads


def test_restored_after_return_and_exception(two_threads):
    @single_threaded
    def ok():
        assert pool_threads() == [1] and numba.get_num_threads() == 1
        return 'done'

    @single_threaded
    def fail():
        assert pool_threads() == [1] and numba.get_num_threads() == 1
        raise KeyError('boom')
    assert ok() == 'done'
    assert (numba.get_num_threads(), pool_threads()) == two_threads
    with pytest.raises(KeyError, match='boom'):
        fail()
    assert (numba.get_num_threads(), pool_threads()) == two_threads
    assert getattr(_threads._local, 'depth', 0) == 0 and _threads._active == 0


def test_nesting_is_a_no_op(two_threads):
    calls = []

    @single_threaded
    def inner():
        calls.append((pool_threads(), numba.get_num_threads(), _threads._local.depth))

    @single_threaded
    def outer():
        inner()
        with single_thread():
            inner()
        calls.append((pool_threads(), numba.get_num_threads(), _threads._local.depth))
    outer()
    assert calls == [([1], 1, 2), ([1], 1, 3), ([1], 1, 1)]
    assert (numba.get_num_threads(), pool_threads()) == two_threads


def test_other_threads_keep_their_numba_setting(two_threads):
    @single_threaded
    def work():
        result = []
        thread = threading.Thread(target=lambda: result.append(getattr(_threads._local, 'depth', 0)))
        thread.start(); thread.join()
        return result
    assert work() == [0]


def test_signatures_and_metadata_preserved():
    from sctidy.trajectory.velocity_analysis import run_velocity
    from sctidy.fastq.resources import resolve_fastq_resources
    for fn in (run_velocity, resolve_fastq_resources, sctidy_object.run_velocity):
        assert hasattr(fn, '__wrapped__')
        assert inspect.signature(fn) == inspect.signature(fn.__wrapped__)
        assert fn.__name__ == fn.__wrapped__.__name__ and fn.__doc__ == fn.__wrapped__.__doc__
        assert fn.__module__ == fn.__wrapped__.__module__


@pytest.mark.parametrize('value', [2, 0, -1, True, False, 1.0, np.bool_(True), None, '1'])
def test_require_single_thread_rejects(value):
    with pytest.raises(ValueError, match=r'n_jobs=.*multi-threaded execution is not supported in this release; use n_jobs=1'):
        require_single_thread(value, 'n_jobs')


@pytest.mark.parametrize('value', [1, np.int64(1)])
def test_require_single_thread_accepts(value):
    out = require_single_thread(value, 'threads')
    assert out == 1 and type(out) is int


class Reached(Exception):
    """Raised by the validator spy after a value of 1 was accepted."""


def _adata():
    x = np.arange(1, 61, dtype=float).reshape(6, 10)
    a = ad.AnnData(x, obs=pd.DataFrame({'lib': ['a'] * 6, 'group': list('ababab')}, index=[f'c{i}' for i in range(6)]),
                   var=pd.DataFrame(index=[f'G{i}' for i in range(10)]))
    a.layers['spliced'] = x.copy(); a.layers['unspliced'] = x.copy()
    return a


def _expression():
    return pd.DataFrame(np.arange(1, 13).reshape(4, 3), index=[f'c{i}' for i in range(4)], columns=['TF_A', 'g1', 'g2'])


def _cases():
    grn_adj = pd.DataFrame({'TF': ['TF_A'], 'target': ['g1'], 'importance': [1.0]})
    bulk = pd.DataFrame(np.arange(1, 13, dtype=float).reshape(3, 4), index=['A', 'B', 'C'], columns=list('wxyz'))
    rank = pd.Series(np.linspace(1, -1, 20), index=[f'G{i}' for i in range(20)])
    return [
        ('qc.doublets', 'run_scdblfinder', 'n_jobs', lambda f, v: f(None, source='X', library_column='lib', n_jobs=v)),
        ('trajectory.velocity_analysis', 'run_velocity', 'n_jobs', lambda f, v: f(_adata(), n_jobs=v)),
        ('trajectory.velocity_analysis', 'run_velocity_batch', 'n_jobs', lambda f, v: f({'a': _adata(), 'b': _adata()}, n_jobs=v)),
        ('trajectory.cellrank_analysis', 'run_cellrank_transition', 'n_jobs', lambda f, v: f(_adata(), n_jobs=v)),
        ('trajectory.cellrank_analysis', 'run_cellrank_fate', 'n_jobs', lambda f, v: f(_adata(), terminal_states=['x'], n_jobs=v)),
        ('pp.ucell_scoring', 'add_ucell_score', 'n_jobs', lambda f, v: f(_adata(), signatures={'s': ['G1']}, n_jobs=v)),
        ('pp.ucell_scoring', 'score_ucell_bulk', 'n_jobs', lambda f, v: f(bulk, signatures={'s': ['A']}, n_jobs=v)),
        ('regulon.inference', 'run_pyscenic_grn', 'n_jobs',
         lambda f, v: f(_expression(), tf_names=['TF_A'], expression_scale='counts', n_jobs=v)),
        ('regulon.cistarget', 'run_pyscenic_cistarget', 'n_jobs',
         lambda f, v: f(_expression(), grn_adj, ranking_paths=['x.feather'], motif_annotations_path='m.tbl',
                        expression_scale='counts', n_jobs=v)),
        ('stats.preranked_gsea', 'run_preranked_gsea', 'n_jobs', lambda f, v: f(rank, gene_sets={'s': ['G1', 'G2']}, n_jobs=v)),
        ('stats.gsva_analysis', 'run_gsva', 'n_jobs', lambda f, v: f(bulk, gene_sets={'s': ['A', 'B']}, n_jobs=v)),
    ]


def _cellphonedb_case(f, v):
    a = _adata()
    return f(a, source='X', groupby='group', species='human', counts_data='hgnc_symbol',
             database_zip='db.zip', n_permutations=60, n_jobs=v)


CASES = _cases() + [('communication.cellphonedb', 'run_cellphonedb_statistical', 'n_jobs', _cellphonedb_case)]


@pytest.mark.parametrize('module,name,parameter,call', CASES, ids=[f'{c[0]}.{c[1]}' for c in CASES])
def test_worker_parameter_rejects_two_accepts_one(monkeypatch, module, name, parameter, call):
    mod = importlib.import_module(f'sctidy.{module}')
    fn = getattr(mod, name)
    assert inspect.signature(fn).parameters[parameter].default == 1
    assert 'only 1 is supported in this release' in ' '.join(fn.__doc__.split())
    with pytest.raises(ValueError, match=f'{parameter}=2: multi-threaded execution is not supported'):
        call(fn, 2)
    seen = []

    def spy(value, label):
        out = require_single_thread(value, label)
        seen.append((label, out))
        raise Reached
    # Stop right after validation so that accepting 1 does not run the backend;
    # complete default-path runs are covered by each module's own tests.
    monkeypatch.setattr(mod, 'require_single_thread', spy)
    with pytest.raises(Reached):
        call(fn, 1)
    assert seen == [(parameter, 1)]


def test_aucell_rejects_two_accepts_one():
    from sctidy.regulon.inference import run_pyscenic_aucell as fn
    x = pd.DataFrame([np.arange(20, 0, -1), np.arange(1, 21), np.ones(20)], index=['c1', 'c2', 'c3'],
                     columns=[f'g{i}' for i in range(20)])
    regulons = pd.DataFrame({'regulon': ['TF(+)'] * 5, 'tf': ['TF'] * 5,
                             'target': [f'g{i}' for i in range(5)], 'weight': [1., 2., 1., 1., 1.]})
    assert inspect.signature(fn).parameters['n_jobs'].default == 1
    assert 'only 1 is supported in this release' in fn.__doc__
    with pytest.raises(ValueError, match='n_jobs=2: multi-threaded'):
        fn(x, regulons, expression_scale='counts', n_jobs=2)
    scores = fn(x, regulons, expression_scale='counts', n_jobs=1)
    assert scores.shape == (3, 1) and scores.dtypes.iloc[0] == np.float64


@pytest.mark.parametrize('method,parameter', [('run_scdblfinder', 'n_jobs'), ('run_velocity', 'n_jobs'),
                                              ('run_cellrank_transition', 'n_jobs'), ('run_cellrank_fate', 'n_jobs')])
def test_object_methods_reject_two(method, parameter):
    obj = sctidy_object(_adata())
    fn = getattr(obj, method)
    assert inspect.signature(fn).parameters[parameter].default == 1
    assert 'only' in fn.__doc__ and f'{parameter}=1' in fn.__doc__
    kwargs = {'run_scdblfinder': dict(source='X', library_column='lib'),
              'run_cellrank_fate': dict(terminal_states=['x'])}.get(method, {})
    with pytest.raises(ValueError, match=f'{parameter}=2: multi-threaded'):
        fn(**kwargs, **{parameter: 2})


def test_linprog_calls_have_no_threads_option():
    import ast
    root = Path(__file__).resolve().parents[1] / 'sctidy'
    found = 0
    for path in root.rglob('*.py'):
        if '_vendor' in path.parts:
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Call) and getattr(node.func, 'id', getattr(node.func, 'attr', None)) == 'linprog':
                found += 1
                assert 'options' not in {k.arg for k in node.keywords}, path
    assert found >= 2


_HIGHS_UNDER_SINGLE_THREAD = """
import numpy as np
from scipy.optimize import linprog
from sctidy.core._threads import single_thread
with single_thread():
    first = linprog(np.zeros(2), A_ub=np.array([[1., 1.]]), b_ub=np.array([1.]),
                    bounds=[(None, None)]*2, method='highs')
assert first.status == 0, first.message
from sctidy.trajectory.monocle2_models import _separated
x = np.linspace(-1, 1, 8); X = np.c_[np.ones(8), x]
assert _separated(X, (x > 0).astype(float), np.ones(8))
assert not _separated(X, np.array([0., 1., 0., 1., 1., 0., 1., 0.]), np.ones(8))
from tests.trajectory import test_monocle3_statistics as t
from sctidy.trajectory.monocle3_models import fit_monocle3_models
binary = fit_monocle3_models(t._binary_separation_fixture(), '~ x', source='layer:binary',
                             expression_family='binomial')
assert binary['table'].loc['g0', 'reason'] == 'complete_or_quasi_separation', binary['table'].loc['g0', 'reason']
assert binary['table'].status.eq('OK').sum() > 10
"""


def test_highs_separation_still_certified_under_single_thread():
    # The first HiGHS LP of a fresh process runs inside the single-thread scope;
    # later separation checks (themselves decorated) must still certify separation.
    here = Path(__file__).resolve().parent
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(here.parent), str(here), os.environ.get('PYTHONPATH', '')]))
    run = subprocess.run([sys.executable, '-B', '-c', _HIGHS_UNDER_SINGLE_THREAD], cwd=here.parent, env=env,
                         capture_output=True, text=True, timeout=300)
    assert run.returncode == 0, run.stderr[-2000:]


def test_public_functions_with_worker_parameters_are_single_threaded():
    # AST scan: every public module-level function with an ``n_jobs`` parameter is wrapped,
    # so its worker parameter cannot start a parallel pool outside the single-thread scope.
    import ast
    missing = []
    for path in _package.source_files(private=False):
        for node in ast.parse(path.read_text(encoding='utf-8')).body:
            if not isinstance(node, ast.FunctionDef) or node.name.startswith('_'):
                continue
            names = {a.arg for a in node.args.args + node.args.kwonlyargs}
            decorators = {ast.unparse(d).split('(')[0].split('.')[-1] for d in node.decorator_list}
            if 'n_jobs' in names and 'single_threaded' not in decorators:
                missing.append(f'{_package.module_name(path)}.{node.name}')
    assert not missing, missing
