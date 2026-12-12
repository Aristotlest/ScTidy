"""Offline synthetic common-API walkthrough; no files or scientific data saved.

Run from the project root with the prescribed sctidy Python and thread limits.
Cell-level markers are exploratory, not independent biological-replicate inference.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy import sparse
from pandas.testing import assert_frame_equal

from sctidy.io.object_io import create_sc_object
from sctidy.clustering.graph_clusters import find_clusters

# Deliberately distinct synthetic populations; IDs are queried in bundled SQLite.
rng = np.random.default_rng(731)
feature_ids = ['CD3D', 'CD3E', 'TRAC', 'IL7R', 'LTB', 'CD8A',
               'MS4A1', 'CD79A', 'CD74', 'HLA-DRA', 'CD37', 'CD22',
               'LYZ', 'S100A8', 'S100A9', 'FCN1', 'CTSS', 'TYROBP',
               'ACTB', 'GAPDH', 'B2M', 'MALAT1', 'MT-CO1', 'RPL13A']
values = rng.poisson(0.4, size=(72, 24))
values[:24, :6] += rng.poisson(14, size=(24, 6))
values[24:48, 6:12] += rng.poisson(14, size=(24, 6))
values[48:, 12:18] += rng.poisson(14, size=(24, 6))
values[:, 18:] += rng.poisson(2, size=(72, 6))
counts = sparse.csr_matrix(values)
metadata = pd.DataFrame({'synthetic_population': pd.Categorical(['T'] * 24 + ['B'] * 24 + ['M'] * 24),
                         'synthetic_library': ['library_A', 'library_B'] * 36},
                        index=[f'cell_{i}' for i in range(72)])
created = create_sc_object(counts, obs=metadata, obs_ids=metadata.index, feature_ids=feature_ids)
annotated = created.annotate_sc_features(species='human', from_type='SYMBOL')
qc = annotated.calculate_qc(source='layer:counts')
filtered = qc.filter_qc(method='fixed', thresholds={'nCount_RNA': (1, None)})
normalized = filtered.normalize_log1p(source='layer:counts', set_x=False)
hvg = normalized.select_highly_variable(source='layer:lognorm', route='scanpy', n_top_genes=18)
pca = hvg.run_pca(source='layer:lognorm', mask_var='highly_variable', n_comps=5, random_seed=17)
neighbors = pca.build_neighbors(route='scanpy', reduction='pca', n_neighbors=8, random_seed=17)
umap = neighbors.run_scanpy_umap(neighbors_key='neighbors', random_seed=17)
# The module-level API accepts AnnData as well as sctidy_object.
clustered = find_clusters(umap.adata, route='scanpy', resolutions=0.5, random_seed=17)
from sctidy.annotation.markers import find_all_markers
markers = find_all_markers(clustered, source='layer:lognorm', groupby='scanpy_leiden_res_0_5', route='scanpy',
                           sample_column='synthetic_library', random_seed=17,
                           gene_symbol_column='gene_symbol')

# Verify preservation and default nonmutation at the actual call boundaries.
for result in (created, annotated, qc, filtered, normalized, hvg, pca, neighbors, umap):
    assert sparse.issparse(result.adata.layers['counts'])
    assert (result.adata.layers['counts'] != counts).nnz == 0
    assert (result.adata.X != counts).nnz == 0
    assert list(result.adata.var_names) == feature_ids
    assert_frame_equal(result.adata.obs[metadata.columns], metadata)
assert 'gene_symbol' not in created.adata.var
assert 'nCount_RNA' not in annotated.adata.obs
assert 'lognorm' not in filtered.adata.layers
assert 'highly_variable' not in normalized.adata.var
assert 'X_pca' not in hvg.adata.obsm
assert 'neighbors' not in pca.adata.uns
assert 'X_umap' not in neighbors.adata.obsm
assert 'scanpy_leiden_res_0_5' not in umap.adata.obs
assert (clustered.layers['counts'] != counts).nnz == 0
assert set(markers['gene_id']).issubset(feature_ids)
assert markers.attrs['source'] == 'layer:lognorm'
assert clustered.raw is None  # raw is not silently created or treated as counts.
print(f'PASS synthetic linear chain: {clustered.n_obs} cells, {clustered.n_vars} features, '
      f'{clustered.obs.scanpy_leiden_res_0_5.nunique()} clusters, {len(markers)} exploratory marker rows')
