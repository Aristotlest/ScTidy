import numpy as np
import pandas as pd
import pytest
from sctidy.trajectory.monocle2_trajectory import fit_monocle2_trajectory


def synthetic():
    rng = np.random.default_rng(173)
    mean = np.geomspace(.3, 60, 160)[:, None]
    size = 1/(.12+1.5/mean)
    mu = mean*np.linspace(.6, 1.8, 36)
    x = pd.DataFrame(rng.negative_binomial(size, size/(size+mu)),
                     index=[f'g{i}' for i in range(160)], columns=[f'c{i}' for i in range(36)])
    m = pd.DataFrame({'celltype': ['early']*18+['late']*18, 'State': 0,
                      'optional': np.nan}, index=x.columns)
    return x, m


def test_auto_counts_ddrtree_order_plot():
    x, m = synthetic()
    with pytest.warns(UserWarning):
        a = fit_monocle2_trajectory(x, m.iloc[::-1], min_cells=2,
            n_principal_points=7, max_iter=5, max_variable_genes_for_de_test=20,
            adjusted_p_value_cutoff=0., random_seed=42)
    assert len(a['differential_test']) <= 20
    assert a['ordering_selection']['selection_policy'] == 'HVG_first1000_no_significance'
    assert len(a['feature_stats']) == len(x)
    assert len(a['cells']) == 36 and len(a['nodes']) == 7 and len(a['edges']) == 6
    assert a['cells']['optional'].isna().all()
    assert (a['cells']['metadata:State'] == 0).all()
    assert a['parameters']['random_seed'] == 42
    assert np.isfinite(a['cells'].Pseudotime).all()
    from sctidy.trajectory.monocle_trajectory_plotting import (
        prepare_monocle_trajectory,
        plot_monocle_trajectory,
    )
    frame = a['cells']
    obj = prepare_monocle_trajectory(frame[['x', 'y']], frame.drop(columns=['x', 'y', 'cell_id']),
                                     nodes=a['nodes'], edges=a['edges'])
    figure = plot_monocle_trajectory(obj, color_column='Pseudotime').draw()
    import matplotlib.pyplot as plt
    plt.close(figure)


def test_explicit_genes_bypass(monkeypatch):
    from sctidy.trajectory import monocle2_differential
    def fail(*args, **kwargs):
        raise AssertionError('DE must not run')
    monkeypatch.setattr(monocle2_differential, 'select_monocle2_ordering_genes', fail)
    x, m = synthetic()
    a = fit_monocle2_trajectory(x, m.drop(columns='celltype'), ordering_genes=x.index[20:60],
                               min_cells=2, n_principal_points=5, max_iter=3, lambda_value=2.,
                               adjusted_p_value_cutoff=-1, cell_type_column='absent')
    assert a['differential_test'] is None and a['ordering_selection'] is None
    assert a['highly_variable_genes'] is None
    assert a['ddrtree']['parameters']['lambda_'] == 2.
