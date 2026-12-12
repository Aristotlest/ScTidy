"""find_all_markers(route=...): 0-diff against the pre-merge implementations, method contract.

tests/data/marker_methods_reference.json was written by the implementations that
existed before the two marker routes were merged into ``find_all_markers``:
``route='scanpy'`` cases by the former Scanpy-route marker function (output
columns renamed below) and ``route='seurat'`` cases by the former
``find_all_markers``. Floats are stored with full ``repr`` precision and must
agree within FLOAT_TOLERANCE (p-value columns relatively only); NaN positions,
integers, strings and categories must match exactly. The tolerance absorbs
last-bit differences between CPUs (CI runners differ in the BLAS/SIMD kernels
they select); it is far below any difference the merge could introduce.
"""
import json
import math
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

REFERENCE = Path(__file__).resolve().parents[1] / 'data' / 'marker_methods_reference.json'
FLOAT_TOLERANCE = 1e-12

# Former Scanpy-route column -> current Seurat-style column.
SCANPY_RENAME = {'group': 'cluster', 'feature': 'gene_id', 'log2fc': 'avg_log2_fc', 'pvalue': 'p_value',
                 'pvalue_adj': 'adjusted_p_value', 'pct_in_group': 'pct_1', 'pct_out_group': 'pct_2'}

# Reference Seurat-route columns (Seurat names) -> current scTidy statistic names.
SEURAT_RENAME = {'p_val': 'p_value', 'p_val_adj': 'adjusted_p_value', 'avg_log2FC': 'avg_log2_fc',
                 'avg_logFC': 'avg_log_fc'}

# Case name -> (method, options). Former Scanpy-route option ``min_cells`` is
# ``min_cells_group`` in find_all_markers; the generator maps it back.
CASES = {
    'scanpy_default': ('scanpy', {}),
    'scanpy_sample_symbol': ('scanpy', dict(sample_column='sample', gene_symbol_column='symbol')),
    'scanpy_groups_subsample_top': ('scanpy', dict(groups=['C', 'A'], max_cells_per_ident=20,
                                                   random_seed=7, top_n=3, sample_column='sample')),
    'scanpy_relaxed': ('scanpy', dict(min_pct=0.05, logfc_threshold=0.0, final_min_log2_fc=0.0,
                                      final_min_pct_in_group=0.0, final_min_pct_difference=0.0,
                                      adjusted_p_value_cutoff=1.0, exclude_qc_genes=False,
                                      exclude_ensembl=True, min_cells_group=5)),
    'seurat_default': ('seurat', {}),
    'seurat_options': ('seurat', dict(only_pos=True, max_cells_per_ident=20, random_seed=3,
                                      min_pct=0.05, min_diff_pct=0.02, return_thresh=0.05)),
    'seurat_features_base': ('seurat', dict(features=[f'gene{i}' for i in range(5, 25)],
                                            base=float(np.e), pseudocount=0.5,
                                            logfc_threshold=0.2)),
}


def fixture():
    """Three programs with tied low counts, QC-like names, ENSG IDs and symbols."""
    rng = np.random.default_rng(20261125)
    n_obs, n_vars = 90, 30
    counts = rng.poisson(0.4, size=(n_obs, n_vars)).astype(float)
    counts[:30, :10] += rng.poisson(3, size=(30, 10))
    counts[30:60, 10:20] += rng.poisson(3, size=(30, 10))
    counts[60:, 20:] += rng.poisson(3, size=(30, 10))
    counts[:45, 8:12] += rng.poisson(1, size=(45, 4))
    lognorm = np.log1p(counts / counts.sum(axis=1, keepdims=True) * 1e4)
    names = (['MT-CO1', 'RPL3', 'MALAT1', 'ENSG00000000001', 'ENSG00000000002.4']
             + [f'gene{i}' for i in range(5, n_vars)])
    symbols = ['MT-CO1', 'RPL3', 'MALAT1', 'SYM1', None, 'MT-ND1', 'Rps4'] + [f'S{i}' for i in range(7, n_vars)]
    obs = pd.DataFrame({'g': pd.Categorical(['A'] * 30 + ['B'] * 30 + ['C'] * 30,
                                            categories=['B', 'A', 'C']),
                        'sample': ['s1', 's2', 's3'] * 30},
                       index=[f'cell{i}' for i in range(n_obs)])
    var = pd.DataFrame({'symbol': pd.Series(symbols, index=names, dtype=object)}, index=names)
    a = ad.AnnData(sparse.csr_matrix(counts), obs=obs, var=var)
    a.layers['lognorm'] = sparse.csr_matrix(lognorm)
    return a


def _encode(frame):
    data = {}
    for column in frame.columns:
        values = frame[column].astype(object).tolist()
        data[column] = [None if (v is None or v is pd.NA) else
                        (float(v) if isinstance(v, (float, np.floating)) else
                         int(v) if isinstance(v, (int, np.integer)) else str(v)) for v in values]
    categories = (frame['cluster'].cat.categories.astype(str).tolist()
                  if 'cluster' in frame and isinstance(frame['cluster'].dtype, pd.CategoricalDtype)
                  else None)
    return {'columns': list(frame.columns), 'data': data, 'cluster_categories': categories,
            'attrs_method': frame.attrs.get('method')}


def _assert_column_equal(got, want, column):
    got = list(got)
    assert len(got) == len(want), column
    for g, w in zip(got, want):
        if w is None:
            assert g is None or g is pd.NA or (isinstance(g, float) and np.isnan(g)), column
        elif isinstance(w, float):
            assert isinstance(g, (float, np.floating)), column
            # p-values: relative tolerance only, so values below the tolerance stay checked.
            abs_tol = 0. if column.split(':')[-1].startswith('p_val') else FLOAT_TOLERANCE
            assert (np.isnan(g) and np.isnan(w)) or (not np.isnan(g) and not np.isnan(w) and math.isclose(
                float(g), w, rel_tol=FLOAT_TOLERANCE, abs_tol=abs_tol)), (column, g, w)
        else:
            assert g == w, (column, g, w)


def test_both_methods_match_pre_merge_reference():
    from sctidy.annotation.markers import find_all_markers
    import warnings
    reference = json.loads(REFERENCE.read_text(encoding='utf-8'))
    assert set(reference) == set(CASES)
    a = fixture()
    for case, (method, options) in CASES.items():
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            got = find_all_markers(a, source='layer:lognorm', groupby='g', route=method, **options)
        want = reference[case]
        assert got.attrs['route'] == method
        if method == 'scanpy':
            expected_columns = [SCANPY_RENAME.get(c, c) for c in want['columns']]
            if 'sample_column' not in options:
                expected_columns = [c for c in expected_columns
                                    if c not in ('n_samples_group', 'n_samples_out_group')]
            assert sorted(got.columns) == sorted(expected_columns), case
            columns = {SCANPY_RENAME.get(c, c): c for c in want['columns']}
            got_encoded = _encode(got)['data']
            for new, old in columns.items():
                if new in got:
                    _assert_column_equal(got_encoded[new], want['data'][old], f'{case}:{new}')
        else:
            assert list(got.columns) == [SEURAT_RENAME.get(c, c) for c in want['columns']], case
            encoded = _encode(got)
            assert encoded['cluster_categories'] == want['cluster_categories'], case
            for column in want['columns']:
                _assert_column_equal(encoded['data'][SEURAT_RENAME.get(column, column)],
                                     want['data'][column], f'{case}:{column}')
        assert len(got) > 0, case


def test_method_validation_and_method_specific_parameters():
    import pytest
    from sctidy.annotation.markers import find_all_markers
    a = fixture()
    with pytest.raises(ValueError, match="route must be 'seurat' or 'scanpy'"):
        find_all_markers(a, source='layer:lognorm', groupby='g', route='wilcox')
    for name, value in (('groups', ['A']), ('adjusted_p_value_cutoff', 0.05), ('final_min_log2_fc', 0.25),
                        ('final_min_pct_in_group', 0.1), ('final_min_pct_difference', 0.1),
                        ('exclude_qc_genes', True), ('exclude_ensembl', False), ('top_n', 3)):
        with pytest.raises(ValueError, match=f"{name} only apply to route='scanpy'.*filter_all_markers"):
            find_all_markers(a, source='layer:lognorm', groupby='g', **{name: value})
    for name, value in (('features', ['gene5']), ('min_diff_pct', 0.0), ('only_pos', False),
                        ('return_thresh', 0.01), ('pseudocount', 1.0), ('base', 2.0)):
        with pytest.raises(ValueError, match=f"{name} only apply to route='seurat'"):
            find_all_markers(a, source='layer:lognorm', groupby='g', route='scanpy', **{name: value})


def test_explicit_defaults_equal_resolved_defaults():
    from sctidy.annotation.markers import find_all_markers
    import warnings
    a = fixture()
    pairs = (('seurat', dict(min_pct=0.01, random_seed=1, min_diff_pct=-np.inf, only_pos=False,
                             return_thresh=0.01, pseudocount=1.0, base=2.0)),
             ('scanpy', dict(min_pct=0.1, random_seed=42, adjusted_p_value_cutoff=0.05,
                             final_min_log2_fc=0.25, final_min_pct_in_group=0.1,
                             final_min_pct_difference=0.1, exclude_qc_genes=True,
                             exclude_ensembl=False)))
    for method, explicit in pairs:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            implicit = find_all_markers(a, source='layer:lognorm', groupby='g', route=method)
            spelled = find_all_markers(a, source='layer:lognorm', groupby='g', route=method, **explicit)
        pd.testing.assert_frame_equal(implicit, spelled)


def test_seurat_sample_support_and_symbols_do_not_change_the_test():
    from sctidy.annotation.markers import find_all_markers
    import warnings
    a = fixture()
    a.obs['sample'] = ['s1'] * 30 + ['s1', 's2'] * 15 + ['s3'] * 30      # A: 1, B: 2, C: 1 sample
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        base = find_all_markers(a, source='layer:lognorm', groupby='g', max_cells_per_ident=10)
        extra = find_all_markers(a, source='layer:lognorm', groupby='g', max_cells_per_ident=10,
                                 sample_column='sample', gene_symbol_column='symbol')
    assert list(extra.columns) == list(base.columns) + ['n_samples_group', 'n_samples_out_group',
                                                        'gene_symbol']
    pd.testing.assert_frame_equal(extra[base.columns], base)
    expected = {'A': (1, 3), 'B': (2, 2), 'C': (1, 2)}
    for cluster, n_in, n_out in extra[['cluster', 'n_samples_group', 'n_samples_out_group']].itertuples(index=False):
        assert (n_in, n_out) == expected[cluster]
    assert extra['gene_symbol'].tolist() == a.var['symbol'].reindex(extra['gene_id']).tolist()
    assert extra.attrs['route'] == 'seurat'


def test_filter_all_markers_rejects_scanpy_output_and_consistency_accepts_both():
    import pytest
    from sctidy.annotation.markers import filter_all_markers, find_all_markers, summarize_marker_consistency
    import warnings
    a = fixture()
    scanpy_table = find_all_markers(a, source='layer:lognorm', groupby='g', route='scanpy')
    with pytest.raises(ValueError, match="route='seurat'"):
        filter_all_markers(scanpy_table)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        seurat_table = filter_all_markers(
            find_all_markers(a, source='layer:lognorm', groupby='g', sample_column='sample'),
            exclude_ensembl=False)
    assert {'n_samples_group', 'n_samples_out_group', 'marker_score'} <= set(seurat_table)
    for table in (scanpy_table, seurat_table):
        out = summarize_marker_consistency(a, source='layer:lognorm', groupby='g',
                                           sample_column='sample', markers=table.head(4))
        assert list(out['summary'].columns[:2]) == ['cluster', 'gene_id']
        assert len(out['summary']) == len(table.head(4)[['cluster', 'gene_id']].drop_duplicates())


def test_facade_forwards_method():
    from sctidy.annotation.markers import find_all_markers
    from sctidy.core.tidy_object import sctidy_object
    a = fixture()
    obj = sctidy_object(a)
    pd.testing.assert_frame_equal(
        obj.find_all_markers(source='layer:lognorm', groupby='g', route='scanpy', top_n=2),
        find_all_markers(a, source='layer:lognorm', groupby='g', route='scanpy', top_n=2))


if __name__ == '__main__':          # pragma: no cover - reference generator
    # Run once with the pre-merge package first on sys.path to (re)write REFERENCE.
    import sys
    import warnings
    from sctidy.annotation import markers as sc_markers
    out = {}
    a = fixture()
    for case, (method, options) in CASES.items():
        options = dict(options)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            if method == 'scanpy':
                options['min_cells'] = options.pop('min_cells_group', 3)
                frame = getattr(sc_markers, 'find_' + 'cluster_markers')(
                    a, source='layer:lognorm', groupby='g', **options)
            else:
                frame = sc_markers.find_all_markers(a, source='layer:lognorm', groupby='g', **options)
        out[case] = _encode(frame)
        print(case, frame.shape, file=sys.stderr)
    REFERENCE.write_text(json.dumps(out, indent=1, allow_nan=True) + '\n', encoding='utf-8')


def test_filter_all_markers_converts_natural_log_avg_logfc_to_log2():
    import warnings
    from sctidy.annotation.markers import filter_all_markers, find_all_markers
    a = fixture()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        # logfc_threshold=0: the Seurat pre-filter is applied on the base-specific scale
        log2_table = find_all_markers(a, source='layer:lognorm', groupby='g', logfc_threshold=0)
        ln_table = find_all_markers(a, source='layer:lognorm', groupby='g', logfc_threshold=0,
                                    base=np.e)
    assert 'avg_log_fc' in ln_table and 'avg_log2_fc' not in ln_table
    np.testing.assert_allclose(ln_table['avg_log_fc'].to_numpy() / np.log(2),
                               log2_table['avg_log2_fc'].to_numpy(), rtol=1e-12)
    kw = dict(exclude_ensembl=False, final_min_log2_fc=0.25)
    want = filter_all_markers(log2_table, **kw)
    got = filter_all_markers(ln_table, **kw)
    assert list(got['gene_id']) == list(want['gene_id'])
    np.testing.assert_allclose(got['avg_log2_fc'].to_numpy(), want['avg_log2_fc'].to_numpy(), rtol=1e-12)
    np.testing.assert_allclose(got['marker_score'].to_numpy(), want['marker_score'].to_numpy(), rtol=1e-12)
