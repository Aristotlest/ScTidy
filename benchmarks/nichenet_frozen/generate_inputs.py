#!/usr/bin/env python
"""Write the synthetic NicheNet inputs for exporter.R (no real data).

Same inputs as the live oracle tests/communication/test_sc_nichenet_r_oracle.py: the
synthetic expression of tests/_nichenet_data.py (data.mtx genes x cells,
log1p-normalized, 17 significant digits; genes.txt; obs.csv) and the bundled
synthetic prior CSVs of tests/fixtures/nichenet (ligand_target_matrix.csv,
lr_network.csv, lr_sig.csv), copied unchanged.

Usage: python -B generate_inputs.py <input_dir>
"""
import shutil
import sys
from pathlib import Path

from scipy import io, sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tests'))
from _nichenet_data import FIXTURE, synthetic_expression  # noqa: E402


def main(outdir):
    inp = Path(outdir)
    inp.mkdir(parents=True, exist_ok=True)
    a = synthetic_expression()
    io.mmwrite(str(inp / 'data.mtx'), sparse.csc_matrix(a.X.T), precision=17)
    (inp / 'genes.txt').write_text('\n'.join(a.var_names) + '\n')
    a.obs.to_csv(inp / 'obs.csv')
    for name in ('ligand_target_matrix.csv', 'lr_network.csv', 'lr_sig.csv'):
        shutil.copy(FIXTURE / name, inp / name)


if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
