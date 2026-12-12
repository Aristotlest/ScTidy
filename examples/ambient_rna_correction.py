"""Offline synthetic example; importing this module performs no analysis."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import anndata as ad
from scipy import sparse
from sctidy.qc.ambient_rna import estimate_ambient_profile, correct_ambient_counts


def main():
    raw = ad.AnnData(sparse.csr_matrix([[8, 2, 0], [2, 8, 0],
                                      [1, 19, 0], [9, 11, 0]]),
        obs=pd.DataFrame({'capture': ['A']*4, 'cluster': ['k']*4},
                         index=['e1','e2','c1','c2']),
        var=pd.DataFrame(index=['g1','g2','zero']))
    cells = raw[['c1','c2']].copy()
    profile = estimate_ambient_profile(raw, source='X', capture_column='capture',
        counts_source=True, raw_unfiltered=True, called_cells=cells.obs_names,
        soup_range=(0,20))
    result = correct_ambient_counts(cells, profile=profile,
        contamination=pd.Series([.1,.4], index=cells.obs_names),
        source='X', counts_source=True, capture_column='capture', cluster_column='cluster')
    np.testing.assert_allclose(result['corrected_counts'].toarray(), [[0,18,0],[5,7,0]])
    # Only an explicit user assignment mutates the object.
    cells.layers['ambient_corrected'] = result['corrected_counts']
    print(result['capture_diagnostics'])
    return result


if __name__ == '__main__':
    main()
