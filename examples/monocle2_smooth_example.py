"""Synthetic NB curves, actual plotnine.draw; no saving and no Gaussian refit.

Run from project root with the authorized interpreter and PYTHONPATH=.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from plotnine import ggplot, aes, geom_point, geom_line, facet_wrap, theme_bw
from sctidy.trajectory.monocle2_smooth import fit_monocle2_gene_trends, compare_monocle2_smooth_groups


def main():
    rng = np.random.default_rng(91)
    pt = np.r_[np.linspace(0, 1, 100), np.linspace(.2, .9, 100)]
    group = np.repeat(['control', 'treated'], 100)
    sf = np.exp(.15*np.sin(np.arange(len(pt))))
    mu = np.array([np.exp(1.7+1.1*np.sin(2*np.pi*pt)),
                   np.exp(1.5+pt+3*(group == 'treated')*(pt-.5))])
    counts = pd.DataFrame(rng.negative_binomial(5, 5/(5+mu*sf)),
                          index=['nonlinear', 'interaction'],
                          columns=[f'cell_{i}' for i in range(len(pt))])
    metadata = pd.DataFrame({'Pseudotime': pt, 'group': group}, index=counts.columns)
    size_factors = pd.Series(sf, index=counts.columns)
    common = dict(size_factors=size_factors, dispersion_function=lambda mean: .2, df=3)
    trend = fit_monocle2_gene_trends(counts, metadata, **common)
    comparison = compare_monocle2_smooth_groups(counts, metadata, groupby='group',
                                                test='interaction', **common)
    for name, result in [('trend', trend), ('interaction', comparison)]:
        print(name, result['parameters']['full_model'], 'vs', result['parameters']['reduced_model'])
        print(result['statistics'][['LR', 'df', 'p_value', 'fdr', 'reason']])
        obs = result['observations'].copy()
        pred = result['predictions'].copy()
        obs['group'] = obs.group.fillna('all')
        pred['group'] = pred.group.fillna('all')
        plot = (ggplot(obs, aes('Pseudotime', 'response', color='group'))
                + geom_point(alpha=.2)
                # Already-fitted fixed-size NB means, not geom_smooth/Gaussian GAM.
                + geom_line(data=pred, mapping=aes('Pseudotime', 'fitted_mean', color='group'))
                + facet_wrap('~gene_id', scales='free_y') + theme_bw())
        figure = plot.draw()
        print('plotnine.draw:', type(figure).__name__, 'panels:', len(figure.axes))
        plt.close(figure)
    return {'trend': trend, 'comparison': comparison}


if __name__ == '__main__':
    main()
