"""Synthetic-only native Monocle3 pipeline; no R calls or automatic file saves."""
from pathlib import Path
import sys
# Direct script execution must not import the sibling trajectory example.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from scipy import sparse
from anndata import AnnData
from sctidy.trajectory.monocle3_preprocessing import preprocess_monocle3_cds, reduce_monocle3_dimension
from sctidy.trajectory.monocle3_clustering import cluster_monocle3_cells
from sctidy.trajectory.monocle3_trajectory import (
    learn_monocle3_graph,
    order_monocle3_cells,
    plot_monocle3_graph,
)
from sctidy.trajectory.monocle3_graph_test import run_monocle3_graph_test
from sctidy.trajectory.monocle3_models import (
    fit_monocle3_models,
    get_monocle3_coefficient_table,
    evaluate_monocle3_fits,
    compare_monocle3_models,
    predict_monocle3_models,
)
from sctidy.trajectory.monocle3_gene_modules import (
    find_monocle3_gene_modules,
    aggregate_monocle3_gene_expression,
)


def run_example():
    rng = np.random.default_rng(53)
    progress = np.linspace(0, 1, 100)
    means = np.exp(1+progress[:, None]*np.linspace(-1, 2, 40))
    a = AnnData(sparse.csr_matrix(rng.poisson(means)),
        obs=pd.DataFrame({'progress': progress, 'group': np.where(progress < .5, 'early', 'late')},
                         index=[f'cell_{i}' for i in range(100)]),
        var=pd.DataFrame(index=[f'gene_{j}' for j in range(40)]))
    a.layers['counts'] = a.X.copy()
    b = preprocess_monocle3_cds(a, source='layer:counts', n_dims=8, random_seed=53)
    b = reduce_monocle3_dimension(b, reduction='monocle3_pca', n_neighbors=10, random_seed=53)
    b = cluster_monocle3_cells(b, reduction='monocle3_umap', k=10, random_seed=53)
    b = learn_monocle3_graph(b, reduction='monocle3_umap',
        n_centers=6, close_loop=False, prune_graph=False, random_seed=53)
    b = order_monocle3_cells(b, root_cells=[b.obs_names[0]])
    graph = run_monocle3_graph_test(b, source='layer:counts', reduction='monocle3_umap',
                       neighbor_graph='principal_graph', k=10)
    modules = find_monocle3_gene_modules(b, k=6, umap_n_neighbors=8, random_seed=53)
    aggregate = aggregate_monocle3_gene_expression(b, modules.set_index('id').module,
        b.obs.group, source='layer:counts')
    full = fit_monocle3_models(b, '~ progress', source='layer:counts')
    reduced = fit_monocle3_models(b, '~ 1', source='layer:counts')
    plot = plot_monocle3_graph(b.uns['monocle3_graph'], b.uns['monocle3_ordering'])
    return dict(adata=b, graph_statistics=graph, modules=modules, aggregate=aggregate,
        models=full, coefficients=get_monocle3_coefficient_table(full), diagnostics=evaluate_monocle3_fits(full),
        comparison=compare_monocle3_models(full, reduced), predictions=predict_monocle3_models(full), plot=plot)


if __name__ == '__main__':
    results = run_example()
    print(results['graph_statistics'].status.value_counts())
    # Rendering is explicit and separate from computation; no save is performed.
    figure = results['plot'].draw()
