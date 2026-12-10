"""Synthetic regulon condition/enet example; no real data or automatic writes."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sctidy.sc_regulon_conditions import analyze_pyscenic_conditions
from sctidy.sc_regulon_elastic_net import select_pyscenic_elastic_net
from sctidy.sc_regulon_specificity import analyze_pyscenic_modules

# Replace these two barcode-indexed tables with existing raw continuous AUC
# and annotated metadata. The two tables must have exactly the same cell IDs.
rng = np.random.default_rng(123)
metadata = pd.DataFrame({
    'celltype': pd.Categorical(['A', 'B'] * 24),
    'sample_id': np.repeat(['reference_baseline', 'reference_target',
                             'comparison_baseline', 'comparison_target'], 12),
}, index=[f'cell_{i:03}' for i in range(48)])
is_a = metadata.celltype.eq('A').to_numpy()
condition_effect = np.repeat([.1, .3, .15, .65], 12)
auc = pd.DataFrame({
    'TF_A(+)': .1 + .4 * is_a + condition_effect + rng.uniform(0, .02, 48),
    'TF_B(-)': .1 + .4 * ~is_a + rng.uniform(0, .02, 48),
    'noise': rng.uniform(0, .1, 48),
    'zero': np.zeros(48),
}, index=metadata.index)

# Labels are explicit: IDs are never parsed and row order does not set direction.
sample_design = pd.DataFrame({
    'sample_id': ['comparison_target', 'reference_baseline',
                  'comparison_baseline', 'reference_target'],
    'genotype': ['comparison', 'reference', 'comparison', 'reference'],
    'treatment': ['target', 'baseline', 'baseline', 'target'],
})

# Existing HC analysis is optional; it annotates condition results but is not
# a filter on condition responses or the elastic-net predictor set. The whole
# result dict is accepted (its long ``df`` works too).
hc = analyze_pyscenic_modules(auc, metadata, row_cluster_k=2)
conditions = analyze_pyscenic_conditions(
    auc, metadata,
    sample_design=sample_design,
    genotype_levels=['reference', 'comparison'],
    treatment_levels=['baseline', 'target'],
    min_cells_per_sample_group=3,
    module_table=hc,
)
condition_response = conditions['response_df']
sample_auc = conditions['sample_df']
module_response = conditions['module_summary']

# Every sequencing sample remains wholly in one fold. Three folds are feasible
# with these four mixed-group samples; five folds would be unevaluable.
enet = select_pyscenic_elastic_net(
    auc, metadata,
    sample_column='sample_id',
    alpha=.5,
    n_folds=3,
    n_repeats=3,
    cs=(.05, .5, 5.),
    selection_rule='1se',
    min_selection_frequency=.5,
    random_seed=123,
)
enet_table = enet['df']
enet_candidates = enet['candidates']
fold_assignments = enet['fold_assignments']

# Do not reinterpret tuning CV as external prediction performance. These two
# analyses do not alter the existing HC+pseudotime evidence-tier definition.
if __name__ == '__main__':
    print('Synthetic raw-AUC response differences (no p values):')
    print(condition_response[['regulon', 'cell_group', 'cond_reference_treatment_delta',
                              'cond_comparison_treatment_delta', 'cond_response_difference']].to_string(index=False))
    print('\nSynthetic grouped elastic-net diagnostics:')
    print(enet['diagnostics'].to_string(index=False))
    print('\nSynthetic coefficient selection (not independent sample validation):')
    print(enet_table[['regulon', 'cell_group', 'enet_coef', 'enet_selection_frequency',
                      'enet_selected', 'enet_reason']].to_string(index=False))
