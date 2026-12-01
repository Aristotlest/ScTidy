#!/usr/bin/env python
"""Fixed synthetic counts for the Seurat AddModuleScore / CellCycleScoring oracle.

Writes counts.mtx (genes x cells, R orientation), genes.txt, cells.tsv
(cell, sample) and modules.json under the fixture dir given as argv[1].
Gene names avoid '_' (Seurat rewrites it). Includes all-zero genes so the
rnorm/1e30 tie-breaking path of AddModuleScore is exercised.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import io, sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sc_cell_cycle import CC_GENES_2019  # noqa: E402


def main(outdir):
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261120)
    s_genes = list(CC_GENES_2019['s_genes'])[:-3]          # 3 S genes absent on purpose
    g2m = list(CC_GENES_2019['g2m_genes'])
    other = [f'SYN{i:04d}' for i in range(2000)]
    zeros = [f'ZERO{i:02d}' for i in range(40)]
    genes = s_genes + g2m + other + zeros
    n_a, n_b = 140, 100
    n_cells = n_a + n_b
    base = np.exp(rng.normal(-1.0, 1.3, size=len(genes)))
    base[-len(zeros):] = 0.0
    depth = np.exp(rng.normal(0.0, 0.35, size=n_cells))
    phase = rng.choice(['G1', 'S', 'G2M'], size=n_cells, p=[0.5, 0.25, 0.25])
    mu = np.outer(depth, base)
    s_idx = np.arange(len(s_genes))
    g_idx = np.arange(len(s_genes), len(s_genes) + len(g2m))
    mu[np.ix_(phase == 'S', s_idx)] *= 4.0
    mu[np.ix_(phase == 'G2M', g_idx)] *= 4.0
    counts = rng.poisson(mu).astype(np.float64)              # cells x genes
    cells = [f'A-c{i:03d}' for i in range(n_a)] + [f'B-c{i:03d}' for i in range(n_b)]
    samples = ['A'] * n_a + ['B'] * n_b
    io.mmwrite(str(out / 'counts.mtx'), sparse.csc_matrix(counts.T))
    (out / 'genes.txt').write_text('\n'.join(genes) + '\n')
    (out / 'cells.tsv').write_text('cell\tsample\n' + ''.join(
        f'{c}\t{s}\n' for c, s in zip(cells, samples)))
    modules = {
        'ModA': other[10:40] + ['NOT-A-GENE'],
        'ModB': other[500:520] + s_genes[:5],
    }
    (out / 'modules.json').write_text(json.dumps(modules, indent=1))
    print('wrote', out)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'fixture')
