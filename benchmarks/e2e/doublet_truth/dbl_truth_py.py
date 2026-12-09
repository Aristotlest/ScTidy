# SPDX-License-Identifier: GPL-3.0-or-later
"""Doublet ground-truth benchmark, Python side (scTidy scDblFinder port), demuxlet doublets/ambiguous KEPT.
usage: python -I -B dbl_truth_py.py DATA_DIR OUT_DIR LIBRARY"""
import gzip, json, sys, time
from pathlib import Path
if sys.argv[1:2] in (['-h'], ['--help']) or len(sys.argv) - 1 != 3:  # usage guard (repository copy)
    print(__doc__)
    sys.exit(0 if sys.argv[1:2] in (['-h'], ['--help']) else 2)
import numpy as np, pandas as pd, scipy.io, scipy.sparse as sp, anndata as ad
sys.path.insert(0, str(Path(__file__).resolve().parents[3])); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'd2_ifnb'))  # r_make_unique source
from d2_full_py_v2 import r_make_unique
from sctidy.sc_doublets import run_scdblfinder
D, OUT, LIB = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]; OUT.mkdir(parents=True, exist_ok=True)
genes = np.array(r_make_unique(pd.read_csv(D / 'GSE96583_batch2.genes.tsv.gz', sep='\t', header=None, keep_default_na=False)[1].astype(str).tolist()))
mats, names = [], []
for s, mtx, bc in (('ctrl', 'GSM2560248_2.1.mtx.gz', 'GSM2560248_barcodes.tsv.gz'), ('stim', 'GSM2560249_2.2.mtx.gz', 'GSM2560249_barcodes.tsv.gz')):
    with gzip.open(D / mtx) as f: mats.append(sp.csr_matrix(scipy.io.mmread(f).T))
    names += [f'{s}_{l.strip()}' for l in gzip.open(D / bc, 'rt')]
x = sp.vstack(mats).tocsr()
ann = pd.read_csv(D / 'GSE96583_batch2.total.tsne.df.tsv.gz', sep='\t')
obs = pd.DataFrame({'stim': ann['stim'].to_numpy(), 'demuxlet': ann['multiplets'].to_numpy()}, index=names)
# CreateSeuratObject(min.features = 200, min.cells = 3) on all cells.
ok = np.diff(x.indptr) >= 200; x = x[ok]; obs = obs.iloc[ok]
g = np.bincount(x.indices, minlength=x.shape[1]) >= 3; x = x[:, g].tocsr()
a = ad.AnnData(x.astype(np.float32), obs=obs, var=pd.DataFrame(index=pd.Index(genes[g]).str.replace('_', '-')))
a.layers['counts'] = a.X.copy(); a.obs['sample'] = a.obs['stim'].astype(str)
a = a[a.obs['stim'] == LIB].copy()
res = pd.DataFrame({'demuxlet': a.obs['demuxlet'].to_numpy()}, index=a.obs_names); res.index.name = 'cell'; stats = {}
for s in range(1, 6):
    t = time.time()
    b = run_scdblfinder(a, source='layer:counts', library_column='sample', n_components=50, min_cells=100, random_seed=s)
    res[f'score_s{s}'] = b.obs['scDblFinder_score'].to_numpy(); res[f'class_s{s}'] = b.obs['scDblFinder_class'].astype(str).to_numpy()
    stats[f's{s}'] = dict(seconds=time.time() - t, n_doublet=int((res[f'class_s{s}'] == 'doublet').sum()))
    print(LIB, s, stats[f's{s}'], flush=True)
res.to_csv(OUT / f'py_{LIB}.csv')
json.dump(stats, open(OUT / f'py_{LIB}_stats.json', 'w'), indent=1)
