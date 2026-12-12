import numpy as np
import pytest

from sctidy._r.gam_cs import fit_cs


def test_original_mgcv_weighted_matrix():
    import pandas as pd
    from pathlib import Path
    root = Path(__file__).resolve().parents[2] / 'tests/fixtures/gam/run-20261112-weighted-isolation'
    dat = pd.read_csv(root / 'input.csv', float_precision='round_trip')
    ref = pd.read_csv(root / 'reference.csv', float_precision='round_trip')
    limits = {'prediction':1e-5,'se':1e-5,'edf':1e-4,'scale':1e-4,'lambda':1e-3,'negative_reml':1e-4}
    for key, d in dat.groupby('id'):
        r = ref[ref.id == key]
        x, y, w = (d[n].to_numpy() for n in ['x','y','w'])
        _, m = fit_cs(x, y, k=int(d.k.iloc[0]), weights=w)
        pred, _, half = m.predict(None, {'x':np.linspace(-.1,1.1,81)}, ci=True)
        errors = {'prediction':np.max(abs(pred-r.fit.to_numpy()))/np.std(y),
                  'se':np.max(abs(half/1.959963984540054-r.se.to_numpy()))/np.std(y),
                  'edf':abs(m.edf-r.edf.iloc[0]), 'scale':abs(m.scale/r.scale.iloc[0]-1),
                  'lambda':abs(m.overall_penalties[0].lam/r.sp.iloc[0]-1),
                  'negative_reml':abs(-m.get_reml()-r.negative_reml.iloc[0])}
        assert all(np.isfinite(v) and v <= limits[n] for n,v in errors.items()), (key, errors)


@pytest.mark.parametrize('weights', [np.zeros(10), np.full(10, -1.0), np.full(9, 1.0),
                                     np.full(10, np.nan), np.full(10, np.inf)])
def test_weights_validation(weights):
    x = np.linspace(0, 1, 10)
    y = np.sin(x)
    with pytest.raises(ValueError):
        fit_cs(x, y, k=3, weights=weights)


def test_uniform_weights_match_legacy_fit():
    x = np.linspace(0, 1, 60)
    y = np.cos(4*x) + x
    _, a = fit_cs(x, y, k=6)
    _, b = fit_cs(x, y, k=6, weights=np.ones_like(x))
    pa = a.predict(None, {'x': x})[0]
    pb = b.predict(None, {'x': x})[0]
    np.testing.assert_allclose(pa, pb, rtol=1e-11, atol=1e-12)

@pytest.mark.parametrize('mode', ['overall', 'by_state'])
def test_weighted_plot_matches_public_fit(mode):
    import pandas as pd
    from sctidy.trajectory.monocle2_plotting import plot_monocle2_gene_trends
    x = np.linspace(0, 1, 120)
    y = np.sin(6*x) + .03*np.cos(31*x)
    w = np.linspace(.2, 2, len(x)); w[::13] = 0
    ids = [f'c{i}' for i in range(len(x))]
    state = np.where(np.arange(len(x)) < 60, '1', '2')
    meta = pd.DataFrame(dict(cell_id=ids, Pseudotime=x, State=state, precision=w))
    out = plot_monocle2_gene_trends(pd.DataFrame([y],index=['g'],columns=ids), meta,
        pd.DataFrame({'gene_short_name':['G']},index=['g']), ['G'], ['1','2'],
        smooth_method='gam', gam_k=6, trend_mode=mode, gam_weight_column='precision', show_curve_outline=False)
    curves = [layer._data for layer in out.layers[1:]]
    for curve in curves:
        mask = np.ones(len(x),dtype=bool) if mode=='overall' else state==str(curve.state_value.iloc[0])
        _,m = fit_cs(x[mask],y[mask],k=6,weights=w[mask])
        pred,_,_ = m.predict(None,{'x':curve.Pseudotime.to_numpy()})
        np.testing.assert_allclose(curve.expression,pred,atol=1e-12,rtol=0)
    out.draw()
    import matplotlib.pyplot as plt
    plt.close('all')
