"""Generate the synthetic NicheNet prior used by the NicheNet tests.

Entirely synthetic (seeded NumPy); no Zenodo data. Writes
ligand_target_matrix.csv (genes x ligands), lr_network.csv and lr_sig.csv.
make_fixture.R turns the same CSVs into the three synthetic .rds files that
mimic the layout of the published prior (double matrix with dimnames, tibble
lr_network, named list of lr_sig/gr tibbles). Run from this directory:

    python -B make_fixture.py && Rscript --vanilla make_fixture.R
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(20261125)
targets = [f'G{i:03d}' for i in range(1, 151)]
ligands = [f'L{i:02d}' for i in range(1, 11)] + ['HLA-Q', 'L99']
receptors = [f'R{i:02d}' for i in range(1, 9)] + ['R99']
extra = [f'X{i:03d}' for i in range(1, 31)]          # prior genes absent from the data
genes = targets + ligands[:-1] + receptors[:-1] + extra

values = rng.exponential(0.001, size=(len(genes), len(ligands)))
values[rng.random(values.shape) < 0.4] = 0.0
values = np.round(values, 5)                          # many tied scores
signal = {'L01': range(0, 30), 'L02': range(15, 45), 'L03': range(25, 60),
          'HLA-Q': range(0, 12), 'L05': range(60, 90)}
for ligand, rows in signal.items():
    col = ligands.index(ligand)
    for row in rows:
        values[row, col] = np.round(values[row, col] + rng.uniform(0.002, 0.01), 5)
pd.DataFrame(values, index=pd.Index(genes, name='gene'), columns=ligands).to_csv(
    'ligand_target_matrix.csv', float_format='%.5f')

pairs = [('L01', 'R01'), ('L01', 'R02'), ('L02', 'R02'), ('L03', 'R03'), ('L04', 'R04'),
         ('L05', 'R05'), ('L06', 'R06'), ('L07', 'R01'), ('L08', 'R07'), ('L09', 'R08'),
         ('L10', 'R03'), ('HLA-Q', 'R04'), ('L99', 'R01'), ('L05', 'R99'), ('L02', 'R02')]
lr = pd.DataFrame(pairs, columns=['from', 'to'])
lr['database'] = np.where(np.arange(len(lr)) % 2 == 0, 'synthetic_db1', 'synthetic_db2')
lr['source'] = 'synthetic'
lr.to_csv('lr_network.csv', index=False)

sig = [(a, b) for a, b in dict.fromkeys(pairs)] + [('L01', 'G005'), ('L03', 'R06'), ('G010', 'G011')]
lr_sig = pd.DataFrame(sig, columns=['from', 'to'])
lr_sig['weight'] = np.round(rng.uniform(0.05, 1.5, len(lr_sig)), 6)
lr_sig.loc[lr_sig.index[:2], 'weight'] = 0.5                      # tied weights
lr_sig.to_csv('lr_sig.csv', index=False, float_format='%.6f')
