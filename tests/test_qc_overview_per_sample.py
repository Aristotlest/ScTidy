"""run_qc_report per-sample overviews and the square-root pct_mt axis of plot_qc_overview."""
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from plotnine import geom_vline, ggplot
from plotnine.composition import Compose

from sctidy.sc_qc_filter import run_qc_report
from sctidy.sc_qc_plotting import _sqrt_breaks, plot_qc_overview
from sctidy.sc_tidy_object import ScTidyObject


def _adata(n_per=200, high_mt_sample=None):
    rng = np.random.default_rng(1)
    ids = ['S2', 'S1', 'S3']                      # unsorted on purpose: keys follow R level order
    n = n_per * len(ids)
    pct = rng.gamma(2., 2., n)
    pct[rng.choice(n, 30, replace=False)] = rng.uniform(30., 80., 30)
    obs = pd.DataFrame({'sample_id': np.repeat(ids, n_per),
                        'nCount_RNA': rng.lognormal(8., .6, n).round(),
                        'nFeature_RNA': rng.lognormal(7., .4, n).round(),
                        'pct_mt': pct}, index=[f'c{i}' for i in range(n)])
    if high_mt_sample is not None:
        obs.loc[obs.sample_id == high_mt_sample, 'pct_mt'] = 60.
    return ad.AnnData(sp.csr_matrix((n, 3), dtype=np.float32), obs=obs)


def _report(a, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return run_qc_report(a, **kw)


def _rows(fig):
    return [[row] if isinstance(row, ggplot) else [row[i] for i in range(len(row))]
            for row in (fig[0], fig[1], fig[2])]


def _vlines(panel):
    return sorted(float(v) for l in panel.layers if isinstance(l.geom, geom_vline)
                  for v in l.geom.data['x'])


def _xlim(panel):
    return tuple(panel.coordinates.limits.x)


def test_plot_keys_and_per_sample_dicts():
    a = _adata()
    plots = _report(a)['plots']
    assert list(plots) == ['scatter', 'violin', 'density', 'before', 'after']
    for stage in ('before', 'after'):
        assert list(plots[stage]) == ['all', 'S1', 'S2', 'S3']
        assert all(isinstance(fig, Compose) for fig in plots[stage].values())


def test_each_sample_uses_its_own_cutoffs_and_shared_axes():
    a = _adata()
    qc = _report(a)
    thr, kept = qc['thresholds'], qc['obj_filtered'].adata
    for sid in ('S1', 'S2', 'S3'):
        before, after = (_rows(qc['plots'][k][sid]) for k in ('before', 'after'))
        upper = float(thr.loc[(thr.metric == 'pct_mt') & (thr.batch == sid), 'upper'].iloc[0])
        mt_before, mt_after = before[0][2], after[0][2]
        assert mt_before.labels.title == 'pct_mt'
        assert mt_before.labels.subtitle.startswith(f'cutoff none to {upper:.4g}\n')
        # pct_mt cutoff drawn at sqrt(upper) on the square-root axis
        np.testing.assert_allclose(_vlines(mt_before), [np.sqrt(upper)], rtol=1e-12)
        # before and after of one sample share every top-panel axis
        assert [_xlim(p) for p in before[0]] == [_xlim(p) for p in after[0]]
        n_before = int((a.obs.sample_id == sid).sum())
        n_after = int((kept.obs.sample_id == sid).sum())
        assert before[2][0].labels.title == f'{sid}: before QC ({n_before} cells)'
        assert after[2][0].labels.title == f'{sid}: after QC ({n_after} cells)'
        # raw-scale row: same cutoff on the raw axis, and the shared range converted back
        raw_before, raw_after = before[1][2], after[1][2]
        assert raw_before.labels.title == 'pct_mt (raw scale)'
        np.testing.assert_allclose(_vlines(raw_before), [upper], rtol=1e-12)
        np.testing.assert_allclose(_xlim(raw_before), np.square(_xlim(mt_before)), rtol=1e-12)
        assert _xlim(raw_before) == _xlim(raw_after)


def test_no_batch_column_keys_by_sample_name_with_fixed_thresholds():
    a = _adata()
    qc = _report(a, sample_name='donorA', batch_column=None, fixed_thresholds={'pct_mt': (None, 20.)})
    assert list(qc['plots']['before']) == ['all', 'donorA']
    mt = _rows(qc['plots']['after']['donorA'])[0][0]
    np.testing.assert_allclose(_vlines(mt), [np.sqrt(20.)], rtol=1e-12)
    assert mt.labels.subtitle.startswith('cutoff none to 20\noutside 0 of ')


def test_sample_without_cells_after_qc_is_none():
    a = _adata(high_mt_sample='S3')
    qc = _report(a, fixed_thresholds={'pct_mt': (None, 50.)})
    assert qc['plots']['after']['S3'] is None
    assert qc['plots']['after']['S1'] is not None
    assert qc['plots']['after']['all'] is not None
    assert qc['plots']['before']['S3'] is not None


def test_sqrt_axis_ticks_are_raw_values_and_can_be_turned_off():
    a = _adata()
    fig = plot_qc_overview(a, thresholds={'pct_mt': (None, 20.)})
    mt = _rows(fig)[0][2]
    assert mt.labels.x == 'pct_mt (sqrt axis)'
    scale = next(s for s in mt.scales if 'x' in s.aesthetics)
    assert list(scale.labels) == [f'{b ** 2:g}' for b in scale.breaks]
    np.testing.assert_allclose(_vlines(mt), [np.sqrt(20.)], rtol=1e-12)
    raw = _rows(plot_qc_overview(a, thresholds={'pct_mt': (None, 20.)}, sqrt_columns=None))[0][2]
    assert raw.labels.x == 'pct_mt'
    np.testing.assert_allclose(_vlines(raw), [20.], rtol=1e-12)


def test_negative_column_keeps_raw_scale():
    a = _adata()
    a.obs['pct_mt'] = a.obs['pct_mt'] - 1.
    mt = _rows(plot_qc_overview(a, thresholds={'pct_mt': (None, 20.)}))[0][2]
    assert mt.labels.x == 'pct_mt'
    np.testing.assert_allclose(_vlines(mt), [20.], rtol=1e-12)


@pytest.mark.parametrize('hi', [np.sqrt(15.), np.sqrt(80.), np.sqrt(100.), 30.])
def test_sqrt_breaks_are_spread_out(hi):
    pos, labels = _sqrt_breaks(0., hi)
    assert len(pos) >= 3
    assert np.all(np.diff(pos) >= .1 * hi - 1e-12)
    np.testing.assert_allclose(np.square(pos), [float(l) for l in labels], rtol=1e-12)


def test_layout_rows_grey_scatters_and_fit():
    from plotnine import geom_abline, geom_hline, geom_point
    a = _adata()
    rows = _rows(plot_qc_overview(a, thresholds={'pct_mt': (None, 20.)}))
    assert [len(r) for r in rows] == [3, 3, 2]
    assert [p.labels.title for p in rows[1]] == ['nFeature_RNA (raw scale)', 'nCount_RNA (raw scale)',
                                                 'pct_mt (raw scale)']
    for p in rows[2]:
        point = next(l for l in p.layers if isinstance(l.geom, geom_point))
        assert point.geom.aes_params['color'] == '#9E9E9E' and 'color' not in point.mapping
    first, second = rows[2]
    assert not any(isinstance(l.geom, geom_abline) for l in first.layers)
    fit = next(l for l in second.layers if isinstance(l.geom, geom_abline))
    x = np.log10(a.obs['nCount_RNA'].to_numpy() + 1.)
    y = np.sqrt(a.obs['pct_mt'].to_numpy())
    slope, intercept = np.polyfit(x, y, 1)
    np.testing.assert_allclose([fit.geom.data['slope'][0], fit.geom.data['intercept'][0]],
                               [slope, intercept], rtol=1e-10)
    r = np.corrcoef(x, y)[0, 1]
    assert f'Pearson r = {r:.3f}' in second.labels.subtitle
    assert f'n = {a.n_obs}' in second.labels.subtitle
    hline = next(l for l in second.layers if isinstance(l.geom, geom_hline))
    assert hline.geom.aes_params['color'] == '#E64B35'


def test_pooled_scatter_cutoffs_use_batch_colours():
    from plotnine import geom_hline, geom_vline
    qc = _report(_adata())
    rows = _rows(qc['plots']['before']['all'])
    for panel in (rows[0][2], rows[2][1]):              # pct_mt density and pct_mt scatter
        lines = [l for l in panel.layers if isinstance(l.geom, (geom_vline, geom_hline))]
        assert lines and all(l.mapping.get('color') == 'batch' for l in lines)


@pytest.mark.parametrize('wrap', [False, True])
def test_obj_filtered_is_sctidyobject_and_keeps_doublet_columns(wrap):
    a = _adata()
    rng = np.random.default_rng(2)
    a.obs['scDblFinder_score'] = rng.uniform(0., 1., a.n_obs)
    a.obs['scDblFinder_class'] = pd.Categorical(
        np.where(a.obs['scDblFinder_score'] > .9, 'doublet', 'singlet'), categories=['singlet', 'doublet'])
    qc = _report(ScTidyObject(a) if wrap else a)
    kept = qc['obj_filtered']
    assert isinstance(kept, ScTidyObject)
    obs = kept.adata.obs
    assert {'scDblFinder_score', 'scDblFinder_class'} <= set(obs.columns)
    pd.testing.assert_series_equal(obs['scDblFinder_score'], a.obs.loc[obs.index, 'scDblFinder_score'])
    assert list(obs['scDblFinder_class'].cat.categories) == ['singlet', 'doublet']
    assert 0 < kept.adata.n_obs < a.n_obs


def test_sample_named_all_is_rejected():
    a = _adata()
    a.obs['sample_id'] = a.obs['sample_id'].replace({'S1': 'all'})
    with pytest.raises(ValueError, match="'all'"):
        _report(a)
