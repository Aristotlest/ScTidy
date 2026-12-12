"""Synthetic multi-covariate branch-formula fit -> prediction -> plotnine draw.

No independent-patient inference is implied by cell-wise formula modeling.
No files are saved automatically.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from plotnine import ggplot, aes, geom_line, facet_wrap, theme_bw
from sctidy.trajectory.monocle2_models import (
    fit_monocle2_models,
    predict_monocle2_models,
    run_monocle2_model_tests,
)


def run_example():
    rng = np.random.default_rng(508)
    n = 180
    meta = pd.DataFrame({'pt': np.tile(np.linspace(0, 1, n//3), 3),
                         'branch': np.repeat(['A', 'B', 'C'], n//3),
                         'batch': np.tile(['x', 'y'], n//2),
                         'nuisance': rng.normal(size=n)}, index=[f'cell{i}' for i in range(n)])
    mu = np.exp(1+.8*meta.pt+1.4*meta.pt*(meta.branch == 'B')+.2*(meta.batch == 'y')+.1*meta.nuisance)
    expression = pd.DataFrame([rng.negative_binomial(4,4/(4+mu)) for _ in range(3)],
                              index=['gene_A','gene_B','gene_C'],columns=meta.index)
    formula = '~ ns(pt,df=3)*branch+batch+nuisance'
    fit = fit_monocle2_models(expression,meta,formula,family='nb_fixed',size=4,relative_expression=False)
    test = run_monocle2_model_tests(expression,meta,formula,'~ ns(pt,df=3)+branch+batch+nuisance',
                                family='nb_fixed',size=4,relative_expression=False)
    grid = pd.DataFrame({'pt':np.tile(np.linspace(0,1,60),3),
                         'branch':np.repeat(['A','B','C'],60),'batch':'x','nuisance':0.},
                        index=[f'prediction{i}' for i in range(180)])
    pred = predict_monocle2_models(fit,grid)
    long = pred.rename_axis('gene').reset_index().melt(id_vars='gene',var_name='sample',value_name='expression')
    long = long.merge(grid.rename_axis('sample').reset_index(),on='sample',validate='many_to_one')
    plot = (ggplot(long,aes('pt','expression',color='branch'))+geom_line()+facet_wrap('~gene')+theme_bw())
    figure = plot.draw()
    plt.close(figure)
    return dict(fit=fit, statistics=test, predictions=pred, plot=plot)


if __name__ == '__main__':
    result = run_example()
    print(result['statistics'].to_string())
    print('Synthetic multi-covariate formula predictions rendered with plotnine.draw(); no files saved.')
