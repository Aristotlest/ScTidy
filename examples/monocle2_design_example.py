"""Deterministic synthetic bounded NB designs; no files or R runtime.

Source checkout: python -B /absolute/path/examples/monocle2_design_example.py
The explicit bootstrap below is for this source example only, not evidence of
an installed sctidy distribution. No package installation is performed.
"""
from pathlib import Path
import sys

# Support source execution from an external working directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy import sparse
from sctidy.trajectory.monocle2_smooth import run_monocle2_design_test


def main():
    rng = np.random.default_rng(404)
    n = 192
    pt = np.tile(np.linspace(0, 1, n//2), 2)
    condition = np.repeat(['control', 'treated'], n//2)
    batch = np.tile(['b1', 'b2', 'b3'], n//3)
    numeric = rng.normal(size=n)
    cells = pd.Index([f'cell_{i}' for i in range(n)])
    metadata = pd.DataFrame(dict(condition=condition, batch=batch,
        age=numeric, Pseudotime=pt, State=pd.Categorical(np.tile([0,1,2], n//3)),
        celltype='T', unused=np.nan), index=cells)
    sf = pd.Series(np.exp(.18*np.sin(np.arange(n))), index=cells)
    nuisance = .25*(batch=='b2')+.18*numeric
    mu = np.exp(np.array([1.7+nuisance+.7*(condition=='treated'),
                         1.6+nuisance+pt+3*(condition=='treated')*(pt-.5)]))
    counts = sparse.csr_matrix(rng.negative_binomial(5,5/(5+mu*sf.to_numpy())))
    originals = counts.copy(), metadata.copy(deep=True), sf.copy()
    common = dict(condition_column='condition', batch_column='batch',
        numeric_covariates=['age'], size_factors=sf, dispersion_function=lambda mean:.2,
        gene_ids=['condition_gene','interaction_gene'], cell_ids=cells)
    adjusted = run_monocle2_design_test(counts,metadata,test='condition',**common)
    interaction = run_monocle2_design_test(counts,metadata,test='interaction',df=3,**common)
    assert adjusted.p_value.notna().all() and interaction.p_value.notna().all()
    assert (counts!=originals[0]).nnz==0
    pd.testing.assert_frame_equal(metadata,originals[1]); pd.testing.assert_series_equal(sf,originals[2])
    print('Source-checkout bootstrap; not installed-package verification.')
    print('Adjusted condition: full 1+batch+age+condition; reduced 1+batch+age')
    print(adjusted[['LR','df','p_value','fdr','reason']].to_string())
    print('Interaction: full 1+batch+age+ns+condition+ns:condition; reduced additive')
    print(interaction[['LR','df','p_value','fdr','reason']].to_string())
    print('Inputs unchanged; cell-level model only, not biological-replicate inference.')
    return adjusted, interaction


if __name__=='__main__':
    main()
