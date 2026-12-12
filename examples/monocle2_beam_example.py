"""Synthetic raw counts -> existing ordering output -> BEAM -> plotnine draw.

Run from the project root with the prescribed Python environment. No real data,
R runtime, file output or trajectory refit. The principal tree is an explicit
synthetic fixture; NB dispersion is a declared synthetic mean-dependent hint.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sctidy.trajectory.monocle2_trajectory import order_monocle2_cells
from sctidy.trajectory.monocle2_beam import (
    build_monocle2_branch_dataset,
    run_monocle2_branch_test,
    identify_monocle2_branch_genes,
)


def run_example():
    rng = np.random.default_rng(711)
    y = np.array([[0, 1, 2, 3, 4, 3, 4], [0, 0, 0, 1, 2, -1, -2]], dtype=float)
    near = np.repeat(np.arange(7), 10)
    z = y[:, near] + rng.normal(0, .04, (2, len(near)))
    ids = pd.Index([f'synthetic_{i}' for i in range(len(near))])
    metadata = pd.DataFrame({'source_label': np.where(near < 3, 'progenitor',
                              np.where(near < 5, 'fate_A', 'fate_B'))}, index=ids)
    fitted = dict(Z=z, Y=y, edges=np.array([[0, 1], [1, 2], [2, 3], [3, 4], [2, 5], [5, 6]]), cell_ids=ids)
    trajectory = order_monocle2_cells(fitted, metadata, root_cell=ids[0])
    sf = pd.Series(np.linspace(.9, 1.1, len(ids)), index=ids)
    pt = trajectory['cells'].Pseudotime.to_numpy()
    mu = np.vstack([15+pt, 12+10*pt*(near >= 5), 20+np.zeros(len(ids))])
    counts = pd.DataFrame(rng.negative_binomial(8, 8/(8+mu*sf.to_numpy())),
                          index=['trend', 'branch', 'flat'], columns=ids)
    dataset = build_monocle2_branch_dataset(trajectory, counts, size_factors=sf,
                                            branch_point='Y_3', branch_labels=['fate_A', 'fate_B'])
    statistics = run_monocle2_branch_test(dataset, dispersion_function=lambda mean: .125+1/mean)
    assert statistics.p_value.notna().all(), statistics.reason
    m = dataset['metadata']
    for label in ['fate_A', 'fate_B']:
        assert set(m.loc[m.Branch == label, 'source_label']) == {'progenitor', label}
    details = statistics.attrs['beam_details']
    predictions = details['predictions']
    from plotnine import ggplot, aes, geom_line, facet_wrap, theme_bw
    plot = (ggplot(predictions, aes('Pseudotime', 'fitted_mean', color='group')) +
            geom_line() + facet_wrap('~gene_id', scales='free_y') + theme_bw())
    figure = plot.draw()  # actual rendering, not merely object construction
    states = trajectory['cells'].groupby('source_label').State.first()
    table = identify_monocle2_branch_genes(
        trajectory, counts, size_factors=sf, state_values=[states['fate_A'], states['fate_B']],
        dispersion_function=lambda mean: .125+1/mean, branch_point='Y_3')
    import matplotlib.pyplot as plt
    plt.close(figure)
    return dict(trajectory=trajectory, branch_dataset=dataset,
                statistics=statistics, descriptive_statistics=table, plot=plot)


if __name__ == '__main__':
    result = run_example()
    print(result['statistics'][['LR', 'df', 'p_value', 'fdr', 'reason']].to_string())
    print('Synthetic nearest-vertex lineage labels verified; plotnine draw completed.')
