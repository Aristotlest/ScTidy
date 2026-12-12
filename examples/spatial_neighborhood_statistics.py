"""Linear synthetic example; no research data, files, plots, or installation."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from sctidy.spatial.neighborhood_statistics import (
    spatial_neighborhood_enrichment,
    compare_spatial_neighborhoods,
)

# Twelve independent patients, two explicitly declared technical slices each.
obs_rows, meta_rows, graphs = [], [], []
patterns = ['00110011', '00011101', '00101101', '00001111', '01001101', '00110101',
            '01010101', '01010110', '01101010', '01011010', '01101001', '01010100']
for i, pattern in enumerate(patterns):
    for slice_id in range(2):
        library = f'library_{i:02}_{slice_id}'
        labels = np.array(list(pattern), dtype=int)
        n = len(labels)
        graph = sparse.diags([np.ones(n-1), np.ones(n-1)], [-1, 1], shape=(n, n), format='csr')
        graphs.append(graph)
        meta_rows.append({'library': library, 'patient_id': f'patient_{i:02}',
                          'sample_id': f'sample_{i:02}', 'condition': 'control' if i < 6 else 'treated'})
        for j, label in enumerate(labels):
            obs_rows.append({'obs_id': f'{library}_spot_{j}', 'slide': library, 'cell_type': int(label)})
obs = pd.DataFrame(obs_rows).set_index('obs_id')
a = ad.AnnData(sparse.csr_matrix((len(obs), 1)), obs=obs)
a.obsp['spatial'] = sparse.block_diag(graphs, format='csr')
libraries = pd.DataFrame(meta_rows)

# Conditional random labeling, NOT a null preserving tissue label autocorrelation.
edge_statistics = spatial_neighborhood_enrichment(
    a, graph_key='spatial', library_column='slide', annotation_column='cell_type',
    n_permutations=199, random_seed=2026, type_pairs=[(0, 0), (0, 1), (1, 1)],
)
result = compare_spatial_neighborhoods(
    edge_statistics, libraries=libraries, patient_column='patient_id',
    sample_column='sample_id', condition_column='condition', reference='control',
    contrast='treated', design='independent', library_replicates='equal',
)
assert result['inference'].n_patients.eq(12).all()
assert result['patient_effects'].n_libraries.eq(2).all()
assert len(result['library_effects']) == 72
print(result['inference'].to_string(index=False))
print('Synthetic example complete; 24 libraries -> 12 patients; no automatic saving.')
