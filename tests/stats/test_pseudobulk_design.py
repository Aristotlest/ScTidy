"""Synthetic contracts and direct R DESeq2 1.54.0 numerical oracles for the native port."""
import inspect
import json
import os
import tempfile
from pathlib import Path
import tomllib
import random
from unittest.mock import patch

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy.stats.differential_expression import _STATS, run_pseudobulk_de
from sctidy.stats.pseudobulk_design import build_pseudobulk_design, run_pseudobulk_design_de

from tests import _deseq2_r
from tests import _oracle  # R oracle module: conftest marks it r_oracle
from tests import _paths

needs_r = pytest.mark.skipif(not os.path.exists(_paths.RSCRIPT), reason=f'R reference Rscript missing: {_paths.RSCRIPT}')


def fixture(kind='additive'):
    n = 12
    cond = ['A'] * 6 + ['B'] * 6
    units = [f'u{i}' for i in range(n)]
    batch = ['x', 'y'] * 6
    if kind == 'three':
        cond = ['A'] * 4 + ['B'] * 4 + ['C'] * 4
    if kind in ('paired', 'incomplete'):
        units = [f'u{i}' for i in range(6)] * 2
    obs = pd.DataFrame({'sample_id': [f's{i}' for i in range(n)], 'group': 'T',
                        'condition': cond, 'unit': units, 'batch': batch,
                        'age': [1, 3, 2, 5, 4, 7, 2, 6, 1, 4, 3, 5]},
                       index=[f'pb{i}' for i in range(n)])
    rng = np.random.default_rng(381)
    mu = np.tile(rng.uniform(30, 150, 64), (n, 1))
    mu[np.array(cond) == 'B', 2:10] *= 3
    mu[np.array(cond) == 'C', 2:10] *= 5
    if kind == 'interaction':
        mu[(np.array(cond) == 'B') & (np.array(batch) == 'y'), 10:18] *= 4
    values = rng.negative_binomial(20, 20 / (20 + mu)).astype(np.int64)
    values[:, :2] = [0, 1]
    pb = ad.AnnData(values, obs=obs, var=pd.DataFrame(index=[f'原始[{i}]' for i in range(64)]))
    return pb[:-1].copy() if kind == 'incomplete' else pb


def built(pb, kind='additive'):
    repeated = kind in ('paired', 'incomplete')
    kw = dict(condition='condition', biological_unit='unit',
              design_mode='subject_fixed_effect' if repeated else 'independent',
              categorical_references={'condition': 'A'})
    if repeated:
        kw['subject_reference'] = 'u0'
    elif kind in ('additive', 'interaction'):
        kw['categorical_references']['batch'] = 'x'
        if kind == 'additive':
            kw['numeric_terms'] = ['age']
        else:
            kw['interactions'] = [('condition', 'batch')]
    return build_pseudobulk_design(pb.obs, **kw)


def contrast_for(design, **weights):
    return pd.Series({c: weights.get(c, 0.) for c in design.columns}, dtype=float)


def run(pb, design, contrast, mode='independent', **kwargs):
    args = dict(source='X', group='T', condition='condition', biological_unit='unit',
                design_mode=mode, design=design, contrast=contrast)
    args.update(kwargs)
    return run_pseudobulk_design_de(pb, **args)


def direct(pb, design, contrast, source='X'):
    # R DESeq2 1.54.0: DESeq(full = <the design matrix>, fitType = "parametric") (no two-group Cook
    # heuristic, as on this route) and results(contrast = <numeric>, alpha = 0.05) on the genes that pass
    # the count filter.  Returns the results and R's final fitType ("local" when the parametric trend
    # failed and DESeq2 substituted locfit).
    x = pb.raw.X if source == 'raw' else pb.X
    features = pb.raw.var_names if source == 'raw' else pb.var_names
    x = x.toarray() if sparse.issparse(x) else np.array(x, copy=True)
    keep = (x >= 10).sum(axis=0) >= 2
    ids = pd.Index(pb.obs.sample_id)
    with tempfile.TemporaryDirectory() as tmp:
        want, extra = _deseq2_r.deseq2_r(x[:, keep], contrast.reindex(design.columns).to_numpy(dtype=float), .05,
                                     tmp, x=design.loc[ids].to_numpy(dtype=float))
    out = pd.DataFrame(np.nan, index=range(len(features)), columns=_STATS)
    out.loc[np.flatnonzero(keep), _STATS] = want[_STATS].to_numpy()
    return out, _oracle.unbox(extra['fitType'])


@needs_r
@pytest.mark.parametrize('kind', ['additive', 'interaction', 'three', 'incomplete', 'paired'])
def test_real_direct_backend(kind):
    pb = fixture(kind)
    b = built(pb, kind)
    d = b['design_matrix']
    weights = {'c0_0': 1.}
    if kind == 'three':
        # C - mean(A, B), not a single coefficient contrast.
        weights = {'c0_0': -.5, 'c0_1': 1.}
    if kind == 'interaction':
        # (B-A in y) - (B-A in x).
        weights = {'i0_0_0': 1.}
    c = contrast_for(d, **weights)
    mode = 'subject_fixed_effect' if kind in ('paired', 'incomplete') else 'independent'
    before, dbefore, cbefore = pb.copy(), d.copy(), c.copy()
    npstate, pyst = np.random.get_state(), random.getstate()
    result = run(pb, d, c, mode)
    trend = result.attrs['dispersion_trend']
    if trend['type'] == 'local':
        # parametric trend failed on this fixture: DESeq2's automatic locfit substitution (ported)
        assert trend['requested'] == 'parametric' and trend['deseq2_type'] == 'local'
    want, r_fit_type = direct(pb, d, c)
    assert trend['type'] == r_fit_type
    np.testing.assert_allclose(result[_STATS], want, rtol=1e-10, atol=1e-10, equal_nan=True)
    _deseq2_r.compare_route(f'run_pseudobulk_design_de {kind}', result.loc[2:, _STATS], want.loc[2:], .05)
    assert result.columns.tolist() == ['feature_id'] + _STATS + ['passed_filter']
    assert result.feature_id.tolist() == pb.var_names.tolist()
    assert result.passed_filter.tolist() == [False, False] + [True] * 62
    assert result.loc[:1, _STATS].isna().all().all()
    reverse = run(pb, d, -c, mode)
    for name in ['log2_fold_change', 'stat']:
        np.testing.assert_allclose(reverse[name], -result[name], rtol=1e-10, atol=1e-10, equal_nan=True)
    for name in ['base_mean', 'lfc_se', 'p_value', 'fdr']:
        np.testing.assert_allclose(reverse[name], result[name], rtol=1e-10, atol=1e-10, equal_nan=True)
    np.testing.assert_array_equal(pb.X, before.X)
    pd.testing.assert_frame_equal(pb.obs, before.obs)
    pd.testing.assert_frame_equal(pb.var, before.var)
    pd.testing.assert_frame_equal(d, dbefore)
    pd.testing.assert_series_equal(c, cbefore)
    assert pb.uns == before.uns
    now = np.random.get_state()
    assert npstate[0] == now[0] and npstate[2:] == now[2:]
    np.testing.assert_array_equal(npstate[1], now[1])
    assert random.getstate() == pyst
    if kind in ('interaction', 'three'):
        subset = slice(10, 18) if kind == 'interaction' else slice(2, 10)
        assert result.log2_fold_change.iloc[subset].median() > .5
    if kind == 'paired':
        paired = run_pseudobulk_de(pb, design_mode='subject_fixed_effect', source='X', group='T', condition='condition',
                    biological_unit='unit', reference='A', contrast='B')
        np.testing.assert_allclose(result[_STATS], paired[_STATS], rtol=1e-8, atol=1e-8, equal_nan=True)


def test_simple_equivalence_and_reordering_raw_layer():
    pb = fixture('simple')
    d = built(pb, 'simple')['design_matrix']
    c = contrast_for(d, c0_0=1.)
    expected = run(pb, d, c)
    simple = run_pseudobulk_de(pb, source='X', group='T', condition='condition',
                               biological_unit='unit', reference='A', contrast='B')
    np.testing.assert_allclose(expected[_STATS], simple[_STATS], rtol=1e-10, atol=1e-10, equal_nan=True)
    pb.uns['user'] = {'nested': [1, {'x': 2}]}
    pb.obs['nested'] = [{'x': [1]} for _ in range(pb.n_obs)]
    pb.var['nested'] = [{'x': [2]} for _ in range(pb.n_vars)]
    pb.layers['counts'] = sparse.csr_matrix(pb.X)
    pb.raw = pb.copy()
    original = pb.copy()
    order = [6, 1, 4, 3, 0, 7, 2, 5, 11, 8, 10, 9]
    genes = list(range(63, -1, -1))
    reordered = pb[order, genes].copy()
    for obj, source in [(reordered, 'layer:counts'), (pb[:, 10:], 'raw')]:
        actual = run(obj, d.iloc[::-1, ::-1], c.iloc[::-1].to_dict(), source=source)
        a = actual.set_index('feature_id').reindex(expected.feature_id)
        np.testing.assert_allclose(a[_STATS], expected[_STATS], rtol=1e-4, atol=1e-4, equal_nan=True)
        assert actual.feature_id.tolist() == (obj.raw.var_names if source == 'raw' else obj.var_names).tolist()
    pd.testing.assert_frame_equal(pb.obs, original.obs)
    pd.testing.assert_frame_equal(pb.var, original.var)
    assert pb.uns == original.uns
    np.testing.assert_array_equal(pb.raw.X, original.raw.X)
    np.testing.assert_array_equal(pb.layers['counts'].data, original.layers['counts'].data)


def test_builder_hand_oracle_punctuation_and_interactions():
    pb = fixture('interaction')
    pb.obs = pb.obs.rename(columns={'condition': '条件 ~ [雪]', 'batch': '批次 + []'})
    pb.obs['条件 ~ [雪]'] = pb.obs['条件 ~ [雪]'].map({'A': '参照[+]', 'B': '比较~'})
    before = pb.obs.copy()
    b = build_pseudobulk_design(pb.obs, condition='条件 ~ [雪]', biological_unit='unit',
            design_mode='independent', categorical_references={'条件 ~ [雪]': '参照[+]', '批次 + []': 'x'},
            numeric_terms=['age'], interactions=[('条件 ~ [雪]', '批次 + []'), ('age', '批次 + []')])
    expected = np.column_stack([np.ones(12), [0] * 6 + [1] * 6, [0, 1] * 6,
                               pb.obs.age, [0] * 6 + [0, 1] * 3, pb.obs.age * np.tile([0, 1], 6)])
    np.testing.assert_array_equal(b['design_matrix'], expected)
    assert b['column_mapping'].loc[1, 'term'] == '条件 ~ [雪]'
    assert b['column_mapping'].loc[1, 'level'] == '比较~'
    assert b['column_mapping'].loc[1, 'reference'] == '参照[+]'
    assert b['column_mapping'].iloc[-1]['left'] == 'n0'
    pd.testing.assert_frame_equal(pb.obs, before)


@pytest.mark.parametrize('change', ['missing', 'extra', 'dup_rows', 'dup_cols', 'na', 'inf', 'bool', 'complex', 'text', 'rank', 'df', 'no_intercept', 'empty_cols'])
def test_bad_design(change):
    pb = fixture('simple'); d = built(pb, 'simple')['design_matrix']; c = contrast_for(d, c0_0=1.)
    if change == 'missing': d = d.iloc[:-1]
    if change == 'extra': d.loc['extra'] = 1.
    if change == 'dup_rows': d.index = ['s0'] * len(d)
    if change == 'dup_cols': d.columns = ['intercept'] * 2
    if change == 'na': d.iloc[0, 0] = np.nan
    if change == 'inf': d.iloc[0, 0] = np.inf
    if change == 'bool': d = d.astype(bool)
    if change == 'complex': d = d.astype(complex)
    if change == 'text': d = d.astype(str)
    if change == 'rank': d['confounded'] = d.c0_0
    if change == 'df': d = pd.DataFrame(np.eye(12), index=d.index, columns=[f'x{i}' for i in range(12)])
    if change == 'no_intercept': d = d[['c0_0']]
    if change == 'empty_cols': d = d.iloc[:, :0]
    with pytest.raises((ValueError, TypeError)):
        run(pb, d, c)


@pytest.mark.parametrize('c', [np.array([0., 1.]), [0., 1.], {}, {'c0_0': 1.},
    {'intercept': 0., 'c0_0': 1., 'extra': 0.}, {'intercept': 0., 'c0_0': np.nan},
    {'intercept': 0., 'c0_0': np.inf}, {'intercept': 0., 'c0_0': 0.},
    {'intercept': False, 'c0_0': True}, {'intercept': '0', 'c0_0': '1'},
    pd.Series([0., 1.], index=['c0_0', 'c0_0'])])
def test_bad_contrast(c):
    pb = fixture('simple'); d = built(pb, 'simple')['design_matrix']
    with pytest.raises((ValueError, TypeError)):
        run(pb, d, c)


@pytest.mark.parametrize('kind', ['duplicate_sample', 'na_sample', 'na_unit', 'na_condition', 'na_group', 'duplicate_metadata',
                                 'independent_repeat', 'technical', 'one_repeated', 'one_unit_condition', 'subject_absent', 'subject_contrast', 'single_unit_support'])
def test_bad_units_metadata(kind):
    pb = fixture('paired' if kind in ('technical', 'one_repeated', 'subject_absent', 'subject_contrast') else 'simple')
    mode = 'subject_fixed_effect' if kind in ('technical', 'one_repeated', 'subject_absent', 'subject_contrast') else 'independent'
    d = built(pb, 'paired' if mode == 'subject_fixed_effect' else 'simple')['design_matrix']
    c = contrast_for(d, c0_0=1.)
    if kind == 'duplicate_sample': pb.obs.loc['pb0', 'sample_id'] = 's1'
    if kind == 'na_sample': pb.obs.loc['pb0', 'sample_id'] = None
    if kind == 'na_unit': pb.obs.loc['pb0', 'unit'] = None
    if kind == 'na_condition': pb.obs.loc['pb0', 'condition'] = None
    if kind == 'na_group': pb.obs.loc['pb0', 'group'] = None
    if kind == 'duplicate_metadata': pb.obs = pd.concat([pb.obs, pb.obs[['condition']]], axis=1)
    if kind == 'independent_repeat': pb.obs.loc['pb0', 'unit'] = 'u1'
    if kind == 'technical': pb.obs.loc['pb1', 'unit'] = 'u0'
    if kind == 'one_repeated': pb.obs['unit'] = ['u0'] + [f'v{i}' for i in range(5)] + ['u0'] + [f'w{i}' for i in range(5)]
    if kind == 'one_unit_condition': pb.obs['condition'] = ['A'] + ['B'] * 11
    if kind == 'subject_absent': d = d[['intercept', 'c0_0']]; c = contrast_for(d, c0_0=1.)
    if kind == 'subject_contrast': c = contrast_for(d, c1_0=1.)
    if kind == 'single_unit_support':
        d['singleton'] = [1.] + [0.] * 11
        c = contrast_for(d, singleton=1.)
    with pytest.raises((ValueError, TypeError)):
        run(pb, d, c, mode)


@pytest.mark.parametrize('key,value', [('condition', 'unit'), ('condition', 'sample_id'), ('biological_unit', 'group'),
    ('design_mode', 'random_effect'), ('sample_column', 'group'), ('group', 'absent'),
    ('min_count', True), ('min_samples', 13), ('max_values', 0), ('alpha', np.nan), ('alpha', True), ('alpha', 1.)])
def test_bad_options(key, value):
    pb = fixture('simple'); d = built(pb, 'simple')['design_matrix']; c = contrast_for(d, c0_0=1.)
    with pytest.raises((ValueError, TypeError)):
        run(pb, d, c, **{key: value})


@pytest.mark.parametrize('bad', [-1., .25, np.nan, np.inf, float(2**63), True, 1j])
def test_counts_validation(bad):
    pb = fixture('simple'); d = built(pb, 'simple')['design_matrix']; c = contrast_for(d, c0_0=1.)
    dtype = bool if isinstance(bad, bool) else complex if isinstance(bad, complex) else float
    pb.X = pb.X.astype(dtype); pb.X[0, 3] = bad
    before = pb.X.copy()
    with pytest.raises(ValueError): run(pb, d, c)
    np.testing.assert_array_equal(pb.X, before)


def test_overflow_resource_and_zero_libraries():
    pb = fixture('simple'); d = built(pb, 'simple')['design_matrix']; c = contrast_for(d, c0_0=1.)
    pb.X = sparse.csr_matrix(pb.X)
    with patch.object(sparse.csr_matrix, 'toarray', side_effect=AssertionError('dense')):
        with pytest.raises(ValueError, match='before densification'): run(pb, d, c, max_values=767)
    for x in [np.full(pb.shape, 2**60, dtype=np.int64),
              sparse.csr_matrix((np.array([2**62, 2**62]), np.array([0, 0]), np.array([0, 2] + [2] * 11)), shape=pb.shape)]:
        pb.X = x
        with pytest.raises(ValueError, match='overflow bound'): run(pb, d, c)
    pb = fixture('simple'); pb.X[0] = 0
    with pytest.raises(ValueError, match='original library'): run(pb, d, c)
    pb.X[0, 0] = 1
    with pytest.raises(ValueError, match='after count filtering'): run(pb, d, c)
    with pytest.raises(ValueError, match='all genes'): run(fixture('simple'), d, c, min_count=100000)


@pytest.mark.parametrize('kwargs', [dict(categorical_references={'condition': 'missing'}),
    dict(numeric_terms=['unit']), dict(numeric_terms=['condition']), dict(numeric_terms=['age', 'age']),
    dict(interactions=[('condition', 'missing')]), dict(interactions=[('condition', 'condition')]),
    dict(interactions=[('condition', 'batch'), ('batch', 'condition')]), dict(interactions='condition:batch'),
    dict(categorical_references={'condition': 'A', 'unit': 'u0'}), dict(subject_reference='u0')])
def test_builder_errors(kwargs):
    pb = fixture('simple')
    args = dict(condition='condition', biological_unit='unit', design_mode='independent',
                categorical_references={'condition': 'A', 'batch': 'x'})
    args.update(kwargs)
    with pytest.raises((ValueError, TypeError)): build_pseudobulk_design(pb.obs, **args)


def test_subject_confounding_and_builder_numeric_na():
    pb = fixture('paired')
    pb.obs['batch'] = pb.obs.condition
    with pytest.raises(ValueError, match='full rank'):
        build_pseudobulk_design(pb.obs, condition='condition', biological_unit='unit',
            design_mode='subject_fixed_effect', subject_reference='u0',
            categorical_references={'condition': 'A', 'batch': 'A'})
    pb = fixture('simple'); pb.obs.loc['pb0', 'age'] = np.nan
    with pytest.raises(ValueError): built(pb)


@pytest.mark.parametrize('source', ['raw', 'layer:missing', 'auto', None])
def test_source_missing(source):
    pb = fixture('simple'); d = built(pb, 'simple')['design_matrix']; c = contrast_for(d, c0_0=1.)
    with pytest.raises(ValueError): run(pb, d, c, source=source)


def test_axis_source_registration_and_backed(tmp_path):
    pb = fixture('simple'); d = built(pb, 'simple')['design_matrix']; c = contrast_for(d, c0_0=1.)
    for axis in ['obs', 'var']:
        broken = pb.copy(); getattr(broken, axis).index = ['dup'] * len(getattr(broken, axis))
        with pytest.raises(ValueError): run(broken, d, c)
    raw = pb.copy(); raw.var = pd.DataFrame(np.zeros((64, 2)), index=raw.var_names, columns=['x', 'x'])
    pb.raw = raw
    with pytest.raises(ValueError): run(pb, d, c, source='raw')
    pb.raw = None
    path = tmp_path / 'synthetic.h5ad'; pb.write_h5ad(path)
    backed = ad.read_h5ad(path, backed='r')
    try:
        with pytest.raises(ValueError, match='to_memory'): run(backed, d, c)
    finally:
        backed.file.close()
    # Existing source registry remains untouched, even on backend failure.
    pb.uns['sctidy'] = {'sources': {'X': {'kind': 'counts'}}}
    before = pb.copy()
    with patch('sctidy._vendor.deseq2.deseq2_wald', side_effect=RuntimeError('sentinel')):
        with pytest.raises(RuntimeError, match='sentinel'): run(pb, d, c)
    assert pb.uns == before.uns


def test_non_native_and_wrong_design_type():
    pb = fixture('simple'); d = built(pb, 'simple')['design_matrix']; c = contrast_for(d, c0_0=1.)
    with pytest.raises(TypeError): run(pd.DataFrame(), d, c)
    with pytest.raises(TypeError): run(pb, d.to_numpy(), c)


def test_module_registration_and_inventory():
    from scripts.source_inventory import inventory
    from sctidy.stats import pseudobulk_design
    root = Path(__file__).resolve().parents[2]
    config = tomllib.loads((root / 'pyproject.toml').read_text())
    # Shipped as part of the sctidy package (packages.find include sctidy*).
    assert config['tool']['setuptools']['packages']['find']['include'] == ['sctidy*']
    assert (root / 'sctidy' / 'stats' / 'pseudobulk_design.py').is_file()
    manifest = json.loads((root / 'docs/api_manifest.json').read_text())
    assert manifest['stats.pseudobulk_design'] == inventory()['stats.pseudobulk_design']
    for name in ['build_pseudobulk_design', 'run_pseudobulk_design_de']:
        assert name + '(' in manifest['stats.pseudobulk_design']['top_level_functions'][name]
        assert inspect.signature(getattr(pseudobulk_design, name))
        assert name in (root / 'docs/PYTHON_R_API_INVENTORY.md').read_text()
        assert name in (root / 'docs/API_REFERENCE.md').read_text()


def test_subject_builder_hand_oracle_and_unique_bridge_failure():
    pb = fixture('paired')
    d = built(pb, 'paired')['design_matrix']
    expected = np.column_stack([np.ones(12), [0] * 6 + [1] * 6,
                               *[(pb.obs.unit == f'u{i}').astype(float) for i in range(1, 6)]])
    np.testing.assert_array_equal(d, expected)
    # Two distinct repeated subjects but only one bridge to C: formally full
    # rank and two units/condition, yet C-A lacks independent repeated support.
    obs = pd.DataFrame({'sample_id': [f's{i}' for i in range(8)], 'group': 'T',
                        'condition': ['A', 'B', 'A', 'B', 'B', 'C', 'C', 'A'],
                        'unit': ['u0', 'u0', 'u1', 'u1', 'u2', 'u2', 'u3', 'u4']},
                       index=[f'pb{i}' for i in range(8)])
    pb = ad.AnnData(fixture().X[:8].copy(), obs=obs)
    b = build_pseudobulk_design(obs, condition='condition', biological_unit='unit',
        design_mode='subject_fixed_effect', subject_reference='u0',
        categorical_references={'condition': 'A'})
    d = b['design_matrix']; c = contrast_for(d, c0_1=1.)
    for scale in [1., 1e-20]:
        with pytest.raises(ValueError, match='adequate independent units'):
            run(pb, d, c * scale, 'subject_fixed_effect')


def test_builder_role_and_numeric_preflight():
    pb = fixture('simple')
    for value in [True, 1j, '1', np.inf, None]:
        frame = pb.obs.copy(); frame['age'] = value
        with pytest.raises(ValueError):
            build_pseudobulk_design(frame, condition='condition', biological_unit='unit',
                design_mode='independent', categorical_references={'condition': 'A'}, numeric_terms=['age'])
    with pytest.raises(ValueError, match='full rank'):
        frame = pb.obs.copy(); frame['batch'] = frame.condition
        build_pseudobulk_design(frame, condition='condition', biological_unit='unit',
            design_mode='independent', categorical_references={'condition': 'A', 'batch': 'A'})


def test_backend_failure_unchanged_and_full_subject_basis_verification():
    pb = fixture('paired'); d = built(pb, 'paired')['design_matrix']; c = contrast_for(d, c0_0=1.)
    # Arbitrary invertible reparameterization still contains subject effects.
    transform = np.eye(d.shape[1]); transform[0, 1] = .25
    transformed = pd.DataFrame(d.to_numpy() @ transform, index=d.index, columns=d.columns)
    transformed_c = pd.Series(transform.T @ c.to_numpy(), index=d.columns)
    before = pb.copy()
    with patch('sctidy._vendor.deseq2.deseq2_wald', side_effect=RuntimeError('sentinel')):
        with pytest.raises(RuntimeError, match='sentinel'):
            run(pb, transformed, transformed_c, 'subject_fixed_effect')
    np.testing.assert_array_equal(pb.X, before.X)
    pd.testing.assert_frame_equal(pb.obs, before.obs)
