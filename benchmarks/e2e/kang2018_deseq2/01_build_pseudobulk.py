# SPDX-License-Identifier: GPL-3.0-or-later
"""Step 0: one pseudobulk count table (genes x individual_stim per published cell type) from singlets.

Barcode -> mtx mapping is verified, not assumed: every metadata barcode must resolve to exactly one
column of exactly one of the two GEO mtx files (GSM2560248 = 2.1, GSM2560249 = 2.2).
Aggregation uses sctidy.stats.sample_analysis.aggregate_pseudobulk and is cross-checked with a plain scipy sum.
Usage: python -I -B 01_build_pseudobulk.py <ifnb_dir> <out_dir> [singlet|all]
'singlet' (default, pre-registered primary input): demuxlet singlets only.
'all' (forensic secondary input): every droplet with a published cell label (singlet+doublet+ambs).
"""
import gzip
import json
import sys
from pathlib import Path

if sys.argv[1:2] in (['-h'], ['--help']) or not 2 <= len(sys.argv) - 1 <= 3:  # usage guard (repository copy)
    print(__doc__)
    sys.exit(0 if sys.argv[1:2] in (['-h'], ['--help']) else 2)
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import anndata as ad
import numpy as np
import pandas as pd
from scipy import io, sparse

from sctidy.stats.sample_analysis import aggregate_pseudobulk

src, out = sys.argv[1], sys.argv[2]
droplets = sys.argv[3] if len(sys.argv) > 3 else 'singlet'
assert droplets in ('singlet', 'all')


def read_lines(path):
    with gzip.open(path, 'rt') as fh:
        return [line.rstrip('\n') for line in fh]


genes = pd.read_csv(f'{src}/GSE96583_batch2.genes.tsv.gz', sep='\t', header=None, names=['ensembl', 'symbol'])
assert genes.ensembl.is_unique
b1 = read_lines(f'{src}/GSM2560248_barcodes.tsv.gz')
b2 = read_lines(f'{src}/GSM2560249_barcodes.tsv.gz')
m1 = io.mmread(f'{src}/GSM2560248_2.1.mtx.gz').tocsc()
m2 = io.mmread(f'{src}/GSM2560249_2.2.mtx.gz').tocsc()
assert m1.shape == (len(genes), len(b1)) and m2.shape == (len(genes), len(b2))
for m in (m1, m2):
    assert np.all(m.data == np.round(m.data)) and m.data.min() > 0

md = pd.read_csv(f'{src}/GSE96583_batch2.total.tsne.df.tsv.gz', sep='\t', index_col=0)
md.index.name = 'barcode'
md['core'] = md.index.str.rsplit('-', n=1).str[0]
md['suffix'] = md.index.str.rsplit('-', n=1).str[1]

# ---- mapping evidence
c1, c2 = set(x.rsplit('-', 1)[0] for x in b1), set(x.rsplit('-', 1)[0] for x in b2)
assert len(c1) == len(b1) and len(c2) == len(b2)
tab = md.groupby(['suffix', 'stim']).size().to_dict()
ctrl, stim = md[md.stim == 'ctrl'], md[md.stim == 'stim']
mapping = {
    'metadata_rows_by_suffix_stim': {f'{k[0]}|{k[1]}': int(v) for k, v in tab.items()},
    'ctrl_cores_in_2.1': int(ctrl.core.isin(c1).sum()), 'ctrl_cores_in_2.2': int(ctrl.core.isin(c2).sum()),
    'stim_cores_in_2.1': int(stim.core.isin(c1).sum()), 'stim_cores_in_2.2': int(stim.core.isin(c2).sum()),
    'ctrl_core_set_equals_2.1': set(ctrl.core) == c1, 'stim_core_set_equals_2.2': set(stim.core) == c2,
    'suffix11_cores_also_in_ctrl': int(md[md.suffix == '11'].core.isin(set(ctrl.core)).sum()),
    'n_suffix11': int((md.suffix == '11').sum()),
}
assert mapping['ctrl_core_set_equals_2.1'] and mapping['stim_core_set_equals_2.2']
assert ctrl.core.is_unique and stim.core.is_unique
mapping['rule'] = ('ctrl rows (suffix -1) -> GSM2560248 (2.1); stim rows (suffix -1 or -11) -> GSM2560249 (2.2); '
                   '-11 marks stim barcodes whose core sequence collides with a ctrl barcode')

pos1 = pd.Series(np.arange(len(b1)), index=[x.rsplit('-', 1)[0] for x in b1])
pos2 = pd.Series(np.arange(len(b2)), index=[x.rsplit('-', 1)[0] for x in b2])

sing_all = md[md.multiplets == 'singlet'] if droplets == 'singlet' else md
na_label = sing_all[sing_all.cell.isna()]
mapping['singlets_without_cell_label_excluded'] = {f'{k[0]}|{k[1]}': int(v) for k, v in
                                                   na_label.groupby(['stim', 'ind']).size().to_dict().items()}
sing = sing_all[sing_all.cell.notna()].copy()
sing['ind'] = sing['ind'].astype(str)
parts = []
for cond, m, pos in [('ctrl', m1, pos1), ('stim', m2, pos2)]:
    sub = sing[sing.stim == cond]
    parts.append((sub, m[:, pos.loc[sub.core].to_numpy()]))
X = sparse.hstack([p[1] for p in parts]).T.tocsr().astype(np.int64)
obs = pd.concat([p[0] for p in parts])
obs['sample_id'] = obs['ind'] + '_' + obs['stim']
obs['cell_type'] = obs['cell'].astype(str)
cells = ad.AnnData(X=X, obs=obs[['ind', 'stim', 'sample_id', 'cell_type']].copy(),
                   var=pd.DataFrame(index=pd.Index(genes.ensembl.to_numpy(), name=None)))

pb = aggregate_pseudobulk(cells, sample_column='sample_id', groupby='cell_type', source='X', min_cells=1)
support = pb.uns['sctidy']['pseudobulk']['support']

# independent cross-check with plain scipy sums
for i, row in pb.obs.reset_index().iterrows():
    sel = ((obs.sample_id == row['sample_id']) & (obs.cell_type == row['group'])).to_numpy()
    ref = np.asarray(X[sel].sum(axis=0)).ravel()
    assert np.array_equal(ref, pb.X[i].toarray().ravel()), row

pb.obs['ind'] = pb.obs['sample_id'].str.split('_').str[0]
pb.obs['stim'] = pb.obs['sample_id'].str.split('_').str[1]
pb.obs['column'] = pb.obs['group'] + '|' + pb.obs['sample_id']
dense = pd.DataFrame(pb.X.T.toarray(), index=genes.ensembl.to_numpy(), columns=pb.obs['column'].to_numpy())
dense.index.name = 'ensembl'
dense.to_csv(f'{out}/pseudobulk_counts.tsv.gz', sep='\t', compression={'method': 'gzip', 'mtime': 0})
cols = pb.obs[['column', 'group', 'sample_id', 'ind', 'stim', 'n_cells']].rename(columns={'group': 'cell_type'})
cols.to_csv(f'{out}/pseudobulk_samples.tsv', sep='\t', index=False)
genes.to_csv(f'{out}/genes.tsv', sep='\t', index=False)

cnt = sing.groupby(['cell', 'stim', 'ind']).size().unstack('ind', fill_value=0)
cnt.to_csv(f'{out}/cells_per_type_stim_donor.tsv', sep='\t')
summary = {'droplets': droplets, 'mapping': mapping, 'n_metadata_rows': int(len(md)),
           'multiplets': md.multiplets.value_counts().to_dict(),
           'singlets_by_stim': sing.stim.value_counts().to_dict(),
           'paper_singlets': {'ctrl': 12138, 'stim': 12167},
           'n_pseudobulk_samples': int(pb.n_obs), 'n_support_rows': int(len(support)),
           'excluded_zero_cell_combos': int((~support.included).sum()) if 'included' in support else None,
           'cell_types': sorted(sing.cell.unique().tolist())}
with open(f'{out}/pseudobulk_summary.json', 'w') as fh:
    json.dump(summary, fh, indent=1, default=str)
print(json.dumps(summary, indent=1, default=str))
print(cnt)
import resource  # noqa: E402
print('PEAK_RSS_MB', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
