"""Runnable synthetic donor shifts; no files, downloads or probability claims."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from sctidy.annotation.reference_mapping_validation import evaluate_reference_mapping


def main():
    rows, metadata = [], []
    for donor, shift in [('train0', 0.), ('train1', .02), ('cal0', .04),
                         ('cal1', .06), ('test0', .08), ('test1', .10)]:
        for label, center in [(0, 1.), (1, 10.), (2, 30.)]:
            for i in range(3):
                rows.append([center + shift + i*.1, 0.])
                metadata.append((f'{donor}_{label}_{i}', donor, label))
    obs = pd.DataFrame(metadata, columns=['cell_id', 'donor', 'type']).set_index('cell_id')
    obs['type'] = pd.Categorical(obs['type'], categories=[0, 1, 2, 7])
    data = ad.AnnData(sparse.csr_matrix(np.asarray(rows)), obs=obs,
                      var=pd.DataFrame(index=['g0', 'g1']))
    result = evaluate_reference_mapping(
        data, donor_column='donor', label_column='type', genes=['g0', 'g1'], source='X',
        expression_scale='log_normalized', n_components=1, k=1, random_seed=0,
        max_dense_bytes=16*1024**2, train_donors=['train0', 'train1'],
        calibration_donors=['cal0', 'cal1'], evaluation_donors=['test0', 'test1'],
        thresholds=[dict(min_support=None, max_distance=None),
                    dict(min_support=1., max_distance=1.)],
        max_empirical_error=0., withheld_label=2)
    assert result['rule']['status'] == 'ok'
    assert result['rule']['threshold_id'] == 1
    assert result['per_donor'].unknown_rejection_rate.eq(1.).all()
    assert result['per_donor'].selective_accuracy.eq(1.).all()
    assert result['predictions'].loc[result['predictions'].is_unknown, 'candidate_label'].notna().all()
    print('Synthetic example only; raw support is not calibrated probability.')
    print(result['rule'])
    print(result['per_donor'].to_string(index=False))
    print(result['shifts'].to_string(index=False))
    return result


if __name__ == '__main__':
    main()
