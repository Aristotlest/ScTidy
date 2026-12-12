"""Vendored pertpy 1.4.0 Milo (sc_milo): oracle equality, contracts, storage (synthetic only).

The installed pertpy is a test-only oracle. Its package ``__init__`` cannot be
imported in the sctidy environment (mudata 0.4.1 needs ``scverse_misc.Settings``
and ``pertpy.metadata`` needs ``pubchempy``), so the oracle fixture registers
bare ``pertpy``/``pertpy.tools`` package stubs and imports the unmodified
``pertpy/tools/_milo.py`` directly. pertpy 1.4.0 also requires scipy>=1.16 for
the batched ``scipy.linalg.solve`` of its likelihood-ratio test; with an older
scipy the oracle gets the same per-matrix ``_solve`` shim as the vendored copy.
The oracle's DeseqDataSet runs with ``n_cpus=1`` (upstream default: all cores).
"""
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import textwrap
import types
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy.pp.dimensionality import build_neighbors
from sctidy.core.history import get_history, methods_text
from sctidy.stats.milo import (
    RESULT_COLUMNS,
    annotate_milo_nhoods,
    annotate_milo_nhoods_continuous,
    build_milo_nhoods,
    run_milo_da,
)
from sctidy.core.tidy_object import sctidy_object

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / 'sctidy' / '_vendor' / 'milo'
FORBIDDEN = ('pertpy', 'mudata', 'scanpy', 'scverse_misc', 'fast_array_utils', 'seaborn',
             'matplotlib', 'rpy2')
needs_de = pytest.mark.skipif(importlib.util.find_spec('pydeseq2') is None,
                              reason="optional 'sctidy[de]' (pydeseq2) not installed")
needs_formulaic = pytest.mark.skipif(importlib.util.find_spec('formulaic') is None,
                                     reason="optional 'sctidy[de]' (formulaic) not installed")


# ------------------------------------------------------------------ data

def _adata(n_per_sample=90, seed=0):
    """Eight samples (two conditions x four donors), five cell states, B enriched in state 0."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(8):
        condition = 'A' if i < 4 else 'B'
        probs = np.array([0.1, 0.25, 0.25, 0.2, 0.2]) if condition == 'A' else \
            np.array([0.35, 0.2, 0.2, 0.15, 0.1])
        state = rng.choice(5, size=n_per_sample, p=probs)
        for s in state:
            rows.append((f's{i}', condition, f'd{i % 4}', 'b1' if i % 2 else 'b2', s))
    obs = pd.DataFrame(rows, columns=['sample', 'condition', 'donor', 'batch', 'state'])
    centers = rng.normal(size=(5, 8)) * 2.5
    x = (centers[obs['state'].to_numpy()] + rng.normal(size=(len(obs), 8))).astype(np.float32)
    obs['cell_type'] = pd.Categorical([f't{s}' for s in obs.pop('state')])
    obs['score'] = rng.normal(size=len(obs))
    obs['age'] = obs['donor'].map({'d0': 31.0, 'd1': 45.0, 'd2': 52.0, 'd3': 60.0}).astype(float)
    obs.index = [f'c{i}' for i in range(len(obs))]
    a = ad.AnnData(X=sparse.csr_matrix((len(obs), 4), dtype=np.float32), obs=obs)
    a.obsm['X_pca'] = x
    return build_neighbors(a, route='scanpy', reduction='pca', n_neighbors=12)


@pytest.fixture(scope='module')
def cells():
    return _adata()


@pytest.fixture(scope='module')
def nhoods(cells):
    return build_milo_nhoods(cells, neighbors_key='neighbors', prop=0.15, random_seed=3)


# ---------------------------------------------------------------- oracle

@pytest.fixture(scope='module')
def oracle(tmp_path_factory):
    spec = importlib.util.find_spec('pertpy')
    if spec is None or importlib.util.find_spec('mudata') is None:
        pytest.skip('optional upstream pertpy (oracle) not installed')
    import numba
    from sctidy._vendor.milo import _milo as vendored
    before = set(sys.modules)
    with pytest.MonkeyPatch.context() as mp:
        # Keep numba caches of the oracle's njit(cache=True) kernels out of site-packages.
        mp.setattr(numba.config, 'CACHE_DIR', str(tmp_path_factory.mktemp('numba_cache')))
        import scverse_misc
        if not hasattr(scverse_misc, 'Settings'):  # only mudata display settings use it
            import pydantic
            mp.setattr(scverse_misc, 'Settings', pydantic.BaseModel, raising=False)
        root = Path(spec.submodule_search_locations[0])
        for name, path in (('pertpy', root), ('pertpy.tools', root / 'tools')):
            stub = types.ModuleType(name)
            stub.__path__ = [str(path)]
            mp.setitem(sys.modules, name, stub)
        upstream = importlib.import_module('pertpy.tools._milo')
        mp.setattr(upstream, 'solve', vendored._solve)  # scipy<1.16: per-matrix solves
        if importlib.util.find_spec('pydeseq2') is not None:
            import pydeseq2.dds

            class SerialDeseqDataSet(pydeseq2.dds.DeseqDataSet):
                def __init__(self, *args, **kwargs):
                    kwargs.setdefault('n_cpus', 1)
                    kwargs.setdefault('quiet', True)
                    super().__init__(*args, **kwargs)
            mp.setattr(pydeseq2.dds, 'DeseqDataSet', SerialDeseqDataSet)
        yield upstream
    for name in set(sys.modules) - before:
        if name.split('.')[0] == 'pertpy':
            del sys.modules[name]


MIXED_CASES = [
    dict(design='~ condition + (1 | donor)'),
    dict(design='~ condition + (1 | donor)', reml=False),
    dict(design='~ condition + (1 | donor)', model_contrasts='conditionB - conditionA'),
    dict(design='~ batch + condition + (1 | donor)', max_iter=2, tol=1e-10),  # most not converged
]

# Upstream mixed model in its own interpreter: pertpy's numba kernels (np.sum inside
# njit) must be compiled without any earlier fastmath compilation of np.sum in the
# process (numba shares that implementation across callers; see
# tests/test_numba_sum_isolation.py), whatever ran before in this pytest session.
_CLEAN_MIXED_ORACLE = textwrap.dedent('''
    import importlib, importlib.util, pickle, random, sys, types, warnings
    from pathlib import Path
    sys.path.insert(0, sys.argv[1])
    cells_path, cases, out = sys.argv[2], eval(sys.argv[3]), sys.argv[4]
    import numpy as np
    import scverse_misc
    if not hasattr(scverse_misc, 'Settings'):  # only mudata display settings use it
        import pydantic
        scverse_misc.Settings = pydantic.BaseModel
    from sctidy._vendor.milo import _milo as vendored
    root = Path(importlib.util.find_spec('pertpy').submodule_search_locations[0])
    for name, path in (('pertpy', root), ('pertpy.tools', root / 'tools')):
        stub = types.ModuleType(name)
        stub.__path__ = [str(path)]
        sys.modules[name] = stub
    upstream = importlib.import_module('pertpy.tools._milo')
    upstream.solve = vendored._solve  # scipy<1.16: per-matrix solves
    with open(cells_path, 'rb') as fh:
        cells = pickle.load(fh)
    results = []
    for kwargs in cases:
        b = cells.copy()
        b.uns.pop('sctidy', None)
        milo = upstream.Milo()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            milo.make_nhoods(b, neighbors_key=None, prop=0.15, seed=3)
            mdata = milo.count_nhoods(b, sample_col='sample')
            with np.errstate(divide='ignore', invalid='ignore'):
                milo.da_nhoods(mdata, solver='pydeseq2', **kwargs)
        results.append(mdata['milo'].var.copy())
    with open(out, 'wb') as fh:
        pickle.dump(results, fh)
''')


@pytest.fixture(scope='module')
def clean_mixed_oracle(tmp_path_factory, cells):
    """Installed-pertpy mixed-model ``var`` tables for MIXED_CASES, from a fresh interpreter."""
    # Distribution metadata, not find_spec: the module-scoped oracle fixture may keep a
    # spec-less ``pertpy`` stub in sys.modules while this module runs.
    try:
        importlib.metadata.distribution('pertpy')
    except importlib.metadata.PackageNotFoundError:
        pytest.skip('optional upstream pertpy (oracle) not installed')
    if importlib.util.find_spec('mudata') is None:
        pytest.skip('optional upstream pertpy (oracle) not installed')
    if importlib.util.find_spec('formulaic_contrasts') is None:
        pytest.skip('upstream mixed model needs formulaic_contrasts')
    import pickle
    work = tmp_path_factory.mktemp('clean_mixed_oracle')
    with open(work / 'cells.pkl', 'wb') as fh:
        pickle.dump(cells, fh)
    (work / 'oracle.py').write_text(_CLEAN_MIXED_ORACLE)
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               MPLBACKEND='Agg', NUMBA_CACHE_DIR=str(work / 'numba_cache'))
    result = subprocess.run([sys.executable, '-B', '-I', str(work / 'oracle.py'), str(ROOT), str(work / 'cells.pkl'),
                             repr(MIXED_CASES), str(work / 'out.pkl')],
                            cwd=work, env=env, text=True, capture_output=True, timeout=1800)
    assert result.returncode == 0, result.stdout + result.stderr
    with open(work / 'out.pkl', 'rb') as fh:
        return pickle.load(fh)


def _upstream_nhoods(oracle, a, prop, seed):
    b = a.copy()
    b.uns.pop('sctidy', None)
    state = random.getstate()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            oracle.Milo().make_nhoods(b, neighbors_key=None, prop=prop, seed=seed)
    finally:
        random.setstate(state)
    return b


def _upstream_da(oracle, a, prop, seed, sample_column, **kwargs):
    b = _upstream_nhoods(oracle, a, prop, seed)
    milo = oracle.Milo()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        mdata = milo.count_nhoods(b, sample_col=sample_column)
        with np.errstate(divide='ignore', invalid='ignore'):
            milo.da_nhoods(mdata, solver='pydeseq2', **kwargs)
    return mdata['milo']


def _max_diff(actual, expected):
    actual = np.asarray(actual, dtype=float)
    expected = np.asarray(expected, dtype=float)
    np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
    keep = ~np.isnan(expected)
    return float(np.max(np.abs(actual[keep] - expected[keep]))) if keep.any() else 0.0


def _compare_results(results, upstream_var):
    diffs = {}
    expected = upstream_var.rename(columns=RESULT_COLUMNS)
    assert list(results.columns) == list(expected.columns)
    assert list(results.index) == list(expected.index.astype(str))
    for column in results.columns:
        if column == 'index_cell':
            assert list(results[column]) == list(expected[column])
        elif column == 'converged':
            assert results[column].tolist() == [None if pd.isna(v) else bool(v)
                                                for v in expected[column]]
        else:
            diffs[column] = _max_diff(results[column], expected[column])
            assert diffs[column] <= 1e-10, (column, diffs[column])
    return diffs


# ------------------------------------------------------------- equality

@pytest.mark.parametrize('prop,seed', [(0.1, 0), (0.15, 3), (0.3, 11), (0.05, 123)])
def test_nhoods_match_installed_pertpy(oracle, cells, prop, seed):
    expected = _upstream_nhoods(oracle, cells, prop, seed)
    state = random.getstate()
    out = build_milo_nhoods(cells, neighbors_key='neighbors', prop=prop, random_seed=seed)
    assert random.getstate() == state  # the global random module is not reseeded
    actual, reference = out.obsm['nhoods'], sparse.csr_matrix(expected.obsm['nhoods'])
    assert actual.format == 'csr' and actual.shape == reference.shape
    assert actual.dtype == reference.dtype
    np.testing.assert_array_equal(actual.indptr, reference.indptr)
    np.testing.assert_array_equal(actual.indices, reference.indices)
    np.testing.assert_array_equal(actual.data, reference.data)
    np.testing.assert_array_equal(out.obs['nhoods_index_cell'], expected.obs['nhood_ixs_refined'] == 1)
    np.testing.assert_array_equal(out.obs['nhoods_sampled_cell'], expected.obs['nhood_ixs_random'] == 1)
    index = out.obs['nhoods_index_cell'].to_numpy()
    np.testing.assert_array_equal(out.obs['nhoods_kth_distance'].to_numpy()[index],
                                  expected.obs['nhood_kth_distance'].to_numpy()[index])
    assert np.isnan(out.obs['nhoods_kth_distance'].to_numpy()[~index]).all()
    assert out.uns['nhoods']['n_sampled'] == int(round(cells.n_obs * prop))
    assert out.uns['nhoods']['n_nhoods'] == reference.shape[1]


@needs_de
@pytest.mark.parametrize('kwargs', [
    dict(design='~ condition'),
    dict(design='~ batch + condition'),
    dict(design='~ age + condition'),
    dict(design='~ condition', model_contrasts='conditionB - conditionA'),
])
def test_da_pydeseq2_matches_installed_pertpy(oracle, cells, nhoods, kwargs):
    upstream_kwargs = {('subset_samples' if k == 'samples' else k): v for k, v in kwargs.items()}
    expected = _upstream_da(oracle, cells, 0.15, 3, 'sample', **upstream_kwargs)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)  # pydeseq2 trend-fit notices
        out = run_milo_da(nhoods, sample_column='sample', **kwargs)
    diffs = _compare_results(out['results'], expected.var)
    assert {'log_fc', 'log_cpm', 'p_value', 'fdr', 'spatial_fdr'} <= set(diffs)
    counts = out['counts']
    np.testing.assert_array_equal(counts.X.toarray(), expected.X.toarray())
    assert counts.X.dtype == expected.X.dtype
    assert list(counts.obs_names) == list(expected.obs_names)
    assert list(counts.var['index_cell']) == list(expected.var['index_cell'])
    assert counts.n_obs == 8  # all samples


@needs_formulaic
@pytest.mark.parametrize('case', range(len(MIXED_CASES)))
def test_da_mixed_model_matches_installed_pertpy(clean_mixed_oracle, nhoods, case):
    kwargs = MIXED_CASES[case]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)  # upstream separation/convergence notices
        out = run_milo_da(nhoods, sample_column='sample', **kwargs)
    diffs = _compare_results(out['results'], clean_mixed_oracle[case])
    assert {'log_fc', 'se', 't_value', 'p_value', 'donor_variance', 'dispersion',
            'log_likelihood', 'spatial_fdr'} <= set(diffs)
    assert 'fdr' not in out['results'].columns  # upstream mixed model: spatial FDR only
    assert out['results']['converged'].dtype == 'boolean'
    if kwargs.get('max_iter') == 2:
        assert (~out['results']['converged']).sum() > 0


@needs_formulaic
@pytest.mark.parametrize('formula', ['~ condition', '~ condition + 0', '~ batch + condition',
                                     '~ age + condition', '~ batch * condition + 0', '~ 1'])
def test_mixed_design_matrix_identical_to_formulaic_contrasts(cells, formula):
    if importlib.util.find_spec('formulaic_contrasts') is None:
        pytest.skip('formulaic_contrasts (reference) not installed')
    from formulaic.materializers import PandasMaterializer
    from formulaic_contrasts import FormulaicContrasts
    design_df = cells.obs[['condition', 'batch', 'age', 'donor']].drop_duplicates() \
        .reset_index(drop=True)
    design_df['donor'] = design_df['donor'].astype('category')
    ours = PandasMaterializer(design_df).get_model_matrix(formula)
    theirs = FormulaicContrasts(design_df, formula).design_matrix
    assert list(ours.columns) == list(theirs.columns)
    np.testing.assert_array_equal(np.asarray(ours, dtype=float), np.asarray(theirs, dtype=float))
    pd.testing.assert_frame_equal(pd.DataFrame(ours), pd.DataFrame(theirs))


def test_annotations_match_installed_pertpy(oracle, cells, nhoods):
    b = _upstream_nhoods(oracle, cells, 0.15, 3)
    milo = oracle.Milo()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        mdata = milo.count_nhoods(b, sample_col='sample')
    milo.annotate_nhoods(mdata, anno_col='cell_type')
    milo.annotate_nhoods_continuous(mdata, anno_col='score')
    expected = mdata['milo']
    out = annotate_milo_nhoods(nhoods, groupby='cell_type')
    assert list(out['annotation'].index) == list(expected.var_names)
    assert list(out['annotation']['annotation']) == list(expected.var['nhood_annotation'])
    np.testing.assert_array_equal(out['annotation']['annotation_fraction'],
                                  expected.var['nhood_annotation_frac'].to_numpy(dtype=float))
    np.testing.assert_array_equal(out['fractions'].to_numpy(), expected.varm['frac_annotation'])
    assert list(out['fractions'].columns) == list(expected.uns['annotation_labels'])
    mean = annotate_milo_nhoods_continuous(nhoods, value_column='score')
    assert list(mean.columns) == ['mean']
    np.testing.assert_array_equal(mean['mean'], expected.var['nhood_score'].to_numpy(dtype=float))


# ----------------------------------------------------- closure / provenance

def test_runtime_closure_imports_no_upstream_and_vendor_provenance(tmp_path):
    if importlib.util.find_spec('pydeseq2') is None or importlib.util.find_spec('formulaic') is None:
        pytest.skip("optional 'sctidy[de]' not installed")
    script = tmp_path / 'smoke.py'
    script.write_text('import sys\nsys.path.insert(0, ' + repr(str(ROOT)) + ')\n' + textwrap.dedent(f'''
        import importlib.abc
        FORBIDDEN = {set(FORBIDDEN) | {'formulaic_contrasts'}!r}
        class Reject(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in FORBIDDEN:
                    raise AssertionError('Forbidden import: ' + fullname)
        reject = Reject()
        sys.meta_path.insert(0, reject)
        import warnings
        import numpy as np, pandas as pd, anndata as ad
        from scipy import sparse
        from sctidy.stats.milo import build_milo_nhoods, run_milo_da, annotate_milo_nhoods
        rng = np.random.default_rng(2)
        n, k = 240, 8
        x = np.concatenate([rng.normal(0, 1, (n // 2, 3)), rng.normal(4, 1, (n // 2, 3))])
        d = np.sqrt(((x[:, None] - x[None]) ** 2).sum(-1))
        np.fill_diagonal(d, np.inf)
        nn = np.argsort(d, axis=1)[:, :k]
        rows = np.repeat(np.arange(n), k)
        dist = sparse.csr_matrix((d[rows, nn.ravel()], (rows, nn.ravel())), shape=(n, n))
        conn = ((dist + dist.T) > 0).astype(float).tocsr()
        sample = np.array([f's{{i % 6}}' for i in range(n)])
        obs = pd.DataFrame({{'sample': sample,
                            'condition': np.where(np.isin(sample, ['s0', 's1', 's2']), 'A', 'B'),
                            'donor': [f'd{{int(s[1]) % 3}}' for s in sample],
                            'label': np.where(np.arange(n) < n // 2, 'x', 'y')}},
                           index=[f'c{{i}}' for i in range(n)])
        a = ad.AnnData(obs=obs)
        a.obsm['X_pca'] = x
        a.obsp['distances'], a.obsp['connectivities'] = dist, conn
        a.uns['neighbors'] = {{'distances_key': 'distances', 'connectivities_key': 'connectivities',
                              'params': {{'use_rep': 'X_pca', 'n_neighbors': k}}}}
        b = build_milo_nhoods(a, neighbors_key='neighbors', prop=0.2)
        annotate_milo_nhoods(b, groupby='label')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            mixed = run_milo_da(b, sample_column='sample', design='~ condition + (1 | donor)')
        assert 'donor_variance' in mixed['results'].columns
        loaded = {{name.split('.')[0] for name in sys.modules}}
        assert not loaded & FORBIDDEN, loaded & FORBIDDEN
        FORBIDDEN -= {{'formulaic_contrasts', 'matplotlib'}}  # imported by pydeseq2 itself
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            glm = run_milo_da(b, sample_column='sample', design='~ condition')
        assert glm['results']['p_value'].notna().all()
        loaded = {{name.split('.')[0] for name in sys.modules}}
        assert not loaded & FORBIDDEN, loaded & FORBIDDEN
        print('vendored milo smoke passed')
    '''))
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MPLBACKEND='Agg',
               NUMBA_CACHE_DIR=str(tmp_path / 'numba_cache'))
    result = subprocess.run([sys.executable, '-B', '-I', str(script)], cwd=tmp_path, env=env,
                            text=True, capture_output=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == 'vendored milo smoke passed'  # pydeseq2 quiet=True


_SUM_IMPORT = (b'\nfrom ..._utils.numba_sum import sequential_sum as _sequential_sum'
               b'  # scTidy: np.sum in njit -> fastmath-independent sum\n')


def _undo_sum_substitution(source):
    """Upstream bytes of _milo_glmm.py: drop the helper import, '_sequential_sum(' back to 'np.sum('."""
    anchor = b'from scipy import stats\n'
    assert source.count(anchor + _SUM_IMPORT) == 1
    assert source.count(b'_sequential_sum') == 8  # the import and seven calls
    source = source.replace(anchor + _SUM_IMPORT, anchor)
    assert source.count(b'_sequential_sum(') == 7 and b'np.sum(' not in source
    return source.replace(b'_sequential_sum(', b'np.sum(')


def test_vendor_manifest_hashes_and_removed_paths():
    manifest = json.loads((VENDOR / 'SOURCE_MANIFEST.json').read_text())
    assert manifest['upstream'] == 'pertpy' and manifest['version'] == '1.4.0'
    assert manifest['license'] == 'MIT'
    sha = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
           for p in VENDOR.iterdir() if p.is_file() and p.name != 'SOURCE_MANIFEST.json'}
    assert sha == manifest['vendored_sha256']
    assert sha['LICENSE'] == manifest['license_sha256']
    assert set(manifest['changes']) == set(sha) - {'NOTICE'} | {'omitted'}
    assert sha['_types.py'] == manifest['source_sha256']['pertpy/_types.py']
    # _milo_glmm.py differs from upstream only by the documented fastmath-independent sum.
    assert sha['_milo_glmm.py'] != manifest['source_sha256']['pertpy/tools/_milo_glmm.py']
    assert hashlib.sha256(_undo_sum_substitution((VENDOR / '_milo_glmm.py').read_bytes())).hexdigest() \
        == manifest['source_sha256']['pertpy/tools/_milo_glmm.py']
    from sctidy._vendor import milo as backend
    assert backend.__version__ == '1.4.0'
    milo = backend.Milo()
    for name in ('load', 'de_nhoods', 'build_nhood_graph', 'add_nhood_expression', 'group_nhoods',
                 'find_nhood_group_markers', 'plot_da_beeswarm', 'plot_nhood_graph', '_setup_rpy2'):
        assert not hasattr(milo, name), name
    with pytest.raises(ValueError, match="solver must be 'edger' or 'pydeseq2'"):
        _call_solver(backend, 'other')


def _call_solver(backend, solver):
    """da_nhoods on a tiny count table up to the solver branch."""
    obs = pd.DataFrame({'sample': ['a', 'b', 'c', 'd'], 'g': ['x', 'x', 'y', 'y']},
                       index=[f'c{i}' for i in range(4)])
    work = ad.AnnData(obs=obs)
    work.obsm['nhoods'] = sparse.csr_matrix(np.ones((4, 1)))
    work.obs['nhood_ixs_refined'] = [1, 0, 0, 0]
    work.obs['nhood_kth_distance'] = [1.0, 0.0, 0.0, 0.0]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        mdata = backend.Milo().count_nhoods(work, sample_col='sample')
    backend.Milo().da_nhoods(mdata, design='~ g', solver=solver)


@pytest.mark.skipif(importlib.util.find_spec('pertpy') is None, reason='pertpy (oracle) not installed')
def test_unchanged_files_are_byte_identical_to_installed_upstream():
    # Distribution metadata, not find_spec: the module-scoped oracle fixture keeps a
    # spec-less ``pertpy`` stub in sys.modules while this module runs.
    site = Path(importlib.metadata.distribution('pertpy').locate_file(''))
    manifest = json.loads((VENDOR / 'SOURCE_MANIFEST.json').read_text())
    for relative, digest in manifest['source_sha256'].items():
        assert hashlib.sha256((site / relative).read_bytes()).hexdigest() == digest, relative
    for ours, theirs in (('_types.py', 'pertpy/_types.py'), ('LICENSE', 'pertpy-1.4.0.dist-info/licenses/LICENSE')):
        assert (VENDOR / ours).read_bytes() == (site / theirs).read_bytes()
    upstream_glmm = (site / 'pertpy/tools/_milo_glmm.py').read_bytes()
    assert (VENDOR / '_milo_glmm.py').read_bytes() != upstream_glmm
    assert _undo_sum_substitution((VENDOR / '_milo_glmm.py').read_bytes()) == upstream_glmm


# -------------------------------------------------------------- contracts

def _same(a, b):
    assert a.shape == b.shape
    pd.testing.assert_frame_equal(a.obs, b.obs)
    assert set(a.obsm) == set(b.obsm) and set(a.obsp) == set(b.obsp) and set(a.uns) == set(b.uns)
    for key in a.obsm:
        left, right = a.obsm[key], b.obsm[key]
        if sparse.issparse(left):
            assert (left != right).nnz == 0
        else:
            np.testing.assert_array_equal(left, right)
    for key in a.obsp:
        assert (a.obsp[key] != b.obsp[key]).nnz == 0


def test_input_not_mutated_wrapper_inplace_and_overwrite(cells):
    a = cells.copy()
    before = a.copy()
    out = build_milo_nhoods(a, neighbors_key='neighbors')
    assert isinstance(out, ad.AnnData) and out is not a
    _same(a, before)
    out.obs.loc[out.obs_names[0], 'condition'] = 'changed'
    assert a.obs['condition'].iloc[0] != 'changed'
    with pytest.raises(ValueError, match='overwrite=True'):
        build_milo_nhoods(out, neighbors_key='neighbors')
    again = build_milo_nhoods(out, neighbors_key='neighbors', random_seed=5, overwrite=True)
    assert again.uns['nhoods']['random_seed'] == 5
    other = build_milo_nhoods(out, neighbors_key='neighbors', key_added='milo_b')
    assert {'nhoods', 'milo_b'} <= set(other.obsm) and 'milo_b_index_cell' in other.obs
    same = build_milo_nhoods(a, neighbors_key='neighbors', inplace=True)
    assert same is a and 'nhoods' in a.obsm and a.obs['nhoods_index_cell'].dtype == bool
    assert (a.obsm['nhoods'] != out.obsm['nhoods']).nnz == 0
    obj = sctidy_object(cells.copy())
    snapshot = obj.adata.copy()
    wrapped = build_milo_nhoods(obj, neighbors_key='neighbors')
    assert isinstance(wrapped, sctidy_object) and wrapped is not obj
    _same(obj.adata, snapshot)
    assert (wrapped.adata.obsm['nhoods'] != out.obsm['nhoods']).nnz == 0
    kept = build_milo_nhoods(obj, neighbors_key='neighbors', inplace=True)
    assert kept is obj and 'nhoods' in obj.adata.obsm
    # Downstream functions read sctidy_object and AnnData alike and never write.
    snapshot = obj.adata.copy()
    table = annotate_milo_nhoods(obj, groupby='cell_type')['annotation']
    pd.testing.assert_frame_equal(table, annotate_milo_nhoods(obj.adata, groupby='cell_type')['annotation'])
    _same(obj.adata, snapshot)


@needs_de
def test_da_does_not_mutate_and_counts_layout(nhoods):
    before = nhoods.copy()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        out = run_milo_da(sctidy_object(nhoods.copy()), sample_column='sample', design='~ condition')
        direct = run_milo_da(nhoods, sample_column='sample', design='~ condition')
    _same(nhoods, before)
    assert set(out) == {'results', 'counts'}
    pd.testing.assert_frame_equal(out['results'], direct['results'])
    results, counts = out['results'], out['counts']
    assert list(results.columns) == ['index_cell', 'kth_distance', 'log_fc', 'log_cpm', 'p_value',
                                     'fdr', 'spatial_fdr']
    assert len(results) == nhoods.obsm['nhoods'].shape[1] == counts.n_vars
    assert list(results.index) == [str(i) for i in range(len(results))]
    index = nhoods.obs_names[nhoods.obs['nhoods_index_cell'].to_numpy()]
    assert list(results['index_cell']) == list(index)
    assert list(counts.obs_names) == [f's{i}' for i in range(8)]
    assert set(counts.obs.columns) == {'condition', 'sample'}
    np.testing.assert_array_equal(np.asarray(counts.X.sum(axis=0)).ravel(),
                                  np.asarray(nhoods.obsm['nhoods'].sum(axis=0)).ravel())
    assert results['spatial_fdr'].between(0, 1).all()


def test_validation_errors_do_not_mutate(cells, nhoods):
    a = cells.copy()
    before = a.copy()
    bad_nhoods = [
        (dict(neighbors_key='missing'), ValueError, 'neighbors_key'),
        (dict(neighbors_key='neighbors', prop=0), ValueError, 'prop'),
        (dict(neighbors_key='neighbors', prop=1.5), ValueError, 'prop'),
        (dict(neighbors_key='neighbors', prop=True), ValueError, 'prop'),
        (dict(neighbors_key='neighbors', prop=1e-6), ValueError, 'samples no cell'),
        (dict(neighbors_key='neighbors', random_seed=-1), ValueError, 'random_seed'),
        (dict(neighbors_key='neighbors', random_seed=1.5), ValueError, 'random_seed'),
        (dict(neighbors_key='neighbors', key_added='Nhoods'), ValueError, 'snake_case'),
        (dict(neighbors_key='neighbors', key_added='condition'), ValueError, 'key_added'),
        (dict(neighbors_key='neighbors', reduction='X_pca'), ValueError, 'storage key'),
        (dict(neighbors_key='neighbors', reduction='umap'), KeyError, 'unknown reduction'),
        (dict(neighbors_key='neighbors', overwrite=1), TypeError, 'overwrite'),
        (dict(neighbors_key='neighbors', inplace='yes'), TypeError, 'inplace'),
    ]
    for kwargs, error, message in bad_nhoods:
        with pytest.raises(error, match=message):
            build_milo_nhoods(a, **kwargs)
    other = a.copy()
    other.obsm['X_other'] = np.asarray(other.obsm['X_pca'])[:, :3].copy()
    with pytest.raises(ValueError, match='differs from the reduction'):
        build_milo_nhoods(other, neighbors_key='neighbors', reduction='other')
    with pytest.raises(TypeError, match='AnnData or sctidy_object'):
        build_milo_nhoods(np.zeros((3, 3)), neighbors_key='neighbors')
    _same(a, before)

    b = nhoods.copy()
    before = b.copy()
    ok = dict(sample_column='sample', design='~ condition')
    bad_da = [
        (dict(ok, sample_column='missing'), ValueError, 'sample_column'),
        (dict(ok, design='condition'), ValueError, 'formula'),
        (dict(ok, design='~ missing'), ValueError, 'not an obs column'),
        (dict(ok, design='~ condition:batch'), ValueError, 'not an obs column'),
        (dict(ok, design='~ sample'), ValueError, 'sample_column cannot'),
        (dict(ok, design='~ cell_type'), ValueError, 'one value per sample'),
        (dict(ok, design='~ condition + (donor | batch)'), ValueError, 'invalid formula'),
        (dict(ok, nhoods_key='other'), ValueError, 'build_milo_nhoods'),
        (dict(ok, model_contrasts=''), ValueError, 'model_contrasts'),
        (dict(ok, samples=['s0']), TypeError, 'samples'),
        (dict(ok, solver='other'), ValueError, "solver must be 'pydeseq2' or 'edger'"),
        (dict(ok, reml=1), TypeError, 'reml'),
        (dict(ok, max_iter=0), ValueError, 'max_iter'),
        (dict(ok, tol=0.0), ValueError, 'tol'),
    ]
    for kwargs, error, message in bad_da:
        with pytest.raises(error, match=message):
            run_milo_da(b, **kwargs)
    missing = b.copy()
    missing.obs.loc[missing.obs_names[0], 'condition'] = np.nan
    with pytest.raises(ValueError, match='missing values'):
        run_milo_da(missing, **ok)
    numeric_samples = b.copy()
    numeric_samples.obs['sample'] = numeric_samples.obs['sample'].str[1:].astype(int)
    with pytest.raises(ValueError, match='nonempty strings'):
        run_milo_da(numeric_samples, **ok)
    broken = b.copy()
    broken.obs['nhoods_index_cell'] = False
    with pytest.raises(ValueError, match='one index cell per neighbourhood'):
        run_milo_da(broken, **ok)
    with pytest.raises(ValueError, match='numeric'):
        annotate_milo_nhoods(b, groupby='score')
    with pytest.raises(ValueError, match='groupby'):
        annotate_milo_nhoods(b, groupby='missing')
    with pytest.raises(ValueError, match='finite real numeric'):
        annotate_milo_nhoods_continuous(b, value_column='condition')
    flags = b.copy()
    flags.obs['flag'] = True
    with pytest.raises(ValueError, match='finite real numeric'):
        annotate_milo_nhoods_continuous(flags, value_column='flag')
    _same(b, before)


@needs_de
def test_h5ad_round_trip_history_and_methods_text(tmp_path, nhoods):
    path = tmp_path / 'milo.h5ad'
    nhoods.write_h5ad(path)
    back = ad.read_h5ad(path)
    assert (back.obsm['nhoods'] != nhoods.obsm['nhoods']).nnz == 0
    for column in ('nhoods_index_cell', 'nhoods_sampled_cell'):
        assert back.obs[column].dtype == bool
        np.testing.assert_array_equal(back.obs[column], nhoods.obs[column])
    np.testing.assert_array_equal(back.obs['nhoods_kth_distance'], nhoods.obs['nhoods_kth_distance'])
    assert dict(back.uns['nhoods']) == nhoods.uns['nhoods'] == {
        'sctidy_kind': 'milo_nhoods', 'neighbors_key': 'neighbors', 'reduction': 'pca',
        'use_rep': 'X_pca', 'prop': 0.15, 'random_seed': 3, 'n_sampled': 108,
        'n_nhoods': nhoods.obsm['nhoods'].shape[1], 'backend': 'vendored pertpy 1.4.0 (Milo)'}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        from_file = run_milo_da(back, sample_column='sample', design='~ condition')
        in_memory = run_milo_da(nhoods, sample_column='sample', design='~ condition')
    pd.testing.assert_frame_equal(from_file['results'], in_memory['results'])
    counts_path = tmp_path / 'counts.h5ad'
    from_file['counts'].write_h5ad(counts_path)
    counts = ad.read_h5ad(counts_path)
    np.testing.assert_array_equal(counts.X.toarray(), from_file['counts'].X.toarray())
    assert list(counts.obs_names) == list(from_file['counts'].obs_names)
    assert list(get_history(back)['function']) == ['build_neighbors', 'build_milo_nhoods']
    assert list(get_history(counts)['function']) == ['build_neighbors', 'build_milo_nhoods',
                                                     'run_milo_da']
    text = methods_text(counts)
    body, references = text.split('\nReferences\n')
    assert 'Milo (vendored pertpy 1.4.0)' in body
    for shown in ('prop=0.15', 'random_seed=3', "design='~ condition'", "solver='pydeseq2'"):
        assert shown in body
    assert 'neighbors_key' not in body and 'nhoods_key' not in body
    assert 'doi:10.1038/s41587-021-01033-z' in references
