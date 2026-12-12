"""Small synthetic linear example; values represent comparable log expression."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import anndata as ad
import numpy as np
import pandas as pd

from sctidy.annotation.label_prediction import fit_reference_mapping, map_query_labels

reference = ad.AnnData(
    np.array([[0., 1.], [1., 1.], [8., 1.], [9., 1.]]),
    obs=pd.DataFrame({'cell_type': pd.Categorical(['A', 'A', 'B', 'B'])},
                     index=['r0', 'r1', 'r2', 'r3']),
    var=pd.DataFrame(index=['gene1', 'gene2']))
query = ad.AnnData(np.array([[.5, 1.], [8.5, 1.], [30., 1.]]),
                   obs=pd.DataFrame(index=['q0', 'q1', 'q2']),
                   var=pd.DataFrame(index=['gene1', 'gene2']))
model = fit_reference_mapping(reference, label_column='cell_type', source='X',
                              genes=['gene1', 'gene2'], n_components=1, random_seed=0,
                              expression_scale='log_normalized')
result = map_query_labels(query, reference_model=model, source='X', k=2,
                          expression_scale='log_normalized', max_distance=3.)
assert result['predictions'].candidate_label.tolist() == ['A', 'B', 'B']
assert result['predictions'].accepted.tolist() == [True, True, False]
assert 'predicted_label' not in query.obs
print(result['predictions'].to_string())
