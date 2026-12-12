"""Synthetic NB pseudotime + branched heatmaps, true plotnine draw, no saving."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from examples.monocle2_branch_metrics_example import run_example as metrics_example
from sctidy.trajectory.monocle2_heatmap import (
    prepare_monocle2_pseudotime_heatmap,
    prepare_monocle2_branched_heatmap,
    plot_monocle2_heatmap,
)
import matplotlib.pyplot as plt


def run_example():
    metrics = metrics_example()
    workflow = metrics['workflow']
    d = workflow['branch_dataset']
    # Pick ORIGINAL cells once, rather than treating duplicated ancestors as independent cells.
    m = d['metadata']
    keep = ~m.original_cell_id.duplicated()
    import pandas as pd
    raw = pd.DataFrame(d['counts'][:, keep.to_numpy()].toarray(), index=d['gene_ids'], columns=m.index[keep])
    pt = prepare_monocle2_pseudotime_heatmap(raw, m.loc[keep], genes=d['gene_ids'],
        size_factors=d['size_factors'].loc[keep], dispersion_function=lambda mu:.125+1/mu,
        n_grid_points=50, n_clusters=2)
    branch = prepare_monocle2_branched_heatmap(workflow['statistics'], genes=d['gene_ids'],
        ancestor_anchor=metrics['ancestor_anchor'], n_grid_points=50, n_clusters=2)
    plots = [plot_monocle2_heatmap(pt), plot_monocle2_heatmap(branch)]
    for plot in plots:
        figure = plot.draw()
        plt.close(figure)
    return dict(pseudotime=pt, branched=branch, plots=plots, metrics=metrics)


if __name__ == '__main__':
    result = run_example()
    print(result['pseudotime']['gene_modules'].to_string())
    print(result['branched']['gene_modules'].to_string())
    print('Both NB dynamic heatmaps rendered; modules from hierarchical cut_tree, no significance selection.')
