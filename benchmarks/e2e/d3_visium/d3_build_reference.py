# SPDX-License-Identifier: GPL-3.0-or-later
"""D3 RCTD reference build (one deterministic script; both routes read its output).

usage: python -I -B d3_build_reference.py OUT_DIR ALLEN_DIR VIS_DIR
  ALLEN_DIR = directory with the two GSE115746 files and their SHA256SUMS; VIS_DIR = directory with the Visium
  anterior filtered h5 (used for the gene-overlap report only).
Input: GEO GSE115746 (Tasic et al. 2018; Allen mouse VISp + ALM, SMART-Seq v4), local and sha256-verified:
  GSE115746_cells_exon_counts.csv.gz (genes x cells exon READ counts, not UMIs) and
  GSE115746_complete_metadata_28706-cells.csv.gz.
Rules (D3_CONTRACT_v2 item 2; fixed before any RCTD result was seen):
  1. cells = count-matrix columns joined to metadata by sample_name (unmatched counts reported);
  2. label = cell_subclass; drop cell_class in {Low Quality, No Class} (these carry the QC subclasses
     Batch Grouping, Doublet, High Intronic, Low Quality, No Class), drop empty cell_subclass, drop
     sequencing_qc_pass_fail == 'Fail'; controls (ERCC/NTC/MouseWholeRNA/ControlTotalRNA) have no
     count column and are reported as unmatched metadata rows;
  3. drop cells with total count < 100 (spacexr 2.2.1 Reference(min_UMI = 100)) -- reported (expected 0);
  4. drop subclasses with < 25 cells (spacexr 2.2.1 create.RCTD(CELL_MIN_INSTANCE = 25); listed);
  5. spacexr Reference(n_max_cells = 10000) downsamples at random when the largest type exceeds 10000;
     if so, keep the first 10000 cells per subclass in sorted sample-name order (reported; expected inactive);
  6. counts must be non-negative integers (asserted); all genes kept as given (mouse symbols); if any gene
     name contains '_' it is replaced by '-' here (Seurat CreateSeuratObject does the same) so that both
     routes see identical names (reported);
  7. spacexr 2.2.1 check_cell_types() rejects cell-type names containing '/' (prohibited_character), so '/' in
     cell_subclass is replaced by '-' (e.g. 'L2/3 IT' -> 'L2-3 IT'; renamed labels reported). Added after the
     first R run stopped in check_cell_types (attempt moved to d3_full/superseded/); no RCTD result existed then.
Output (OUT_DIR): reference.h5 (CSC genes x cells: data int32, indices int32, indptr int64, shape, genes,
cells), reference_labels.csv (sample_name, cell_subclass, cell_class, dissected_region), build.json
(counts per subclass, drops, gene overlap with the Visium slice, sha256 of inputs and outputs).
"""
import sys
import gzip, hashlib, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
import h5py

# Input locations are set from the command line in the __main__ block (SRC, VIS, COUNTS, META).
VIS_H5 = 'V1_Mouse_Brain_Sagittal_Anterior_filtered_feature_bc_matrix.h5'
COUNTS_NAME = 'GSE115746_cells_exon_counts.csv.gz'
META_NAME = 'GSE115746_complete_metadata_28706-cells.csv.gz'
DROP_CLASS = ['Low Quality', 'No Class']
CELL_MIN_INSTANCE = 25
MIN_UMI = 100
N_MAX_CELLS = 10000


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def r_make_unique(names, sep='.'):
    existing, seen, cnt, out = set(names), set(), {}, list(names)
    for i, n in enumerate(names):
        if n in seen:
            k = cnt.get(n, 1)
            while f'{n}{sep}{k}' in existing:
                k += 1
            out[i] = f'{n}{sep}{k}'; existing.add(out[i]); cnt[n] = k + 1
        else:
            seen.add(n)
    return out


def main(OUT):
    OUT.mkdir(parents=True, exist_ok=False)
    t0 = time.time()
    rep = {}
    expected = dict(l.split()[::-1] for l in (SRC / 'SHA256SUMS').read_text().splitlines() if l.strip())
    rep['input_sha256'] = {p.name: sha256(p) for p in (COUNTS, META)}
    assert all(rep['input_sha256'][k] == expected[k] for k in rep['input_sha256']), 'input sha256 mismatch'

    meta = pd.read_csv(META, dtype=str, keep_default_na=False)
    assert meta.sample_name.is_unique
    with gzip.open(COUNTS, 'rt') as f:
        header = f.readline().rstrip('\n').split(',')
    cells = [c.strip('"') for c in header[1:]]
    assert len(cells) == len(set(cells))
    # Exon counts: genes x cells, read in gene chunks into sparse (columns = cells).
    rows, genes = [], []
    for chunk in pd.read_csv(COUNTS, index_col=0, chunksize=2000, na_filter=False):
        v = chunk.to_numpy()
        assert np.issubdtype(v.dtype, np.integer), v.dtype
        assert (v >= 0).all()
        rows.append(sp.csr_matrix(v.astype(np.int32)))
        genes.extend(chunk.index.astype(str))
    X = sp.vstack(rows).tocsc()  # genes x cells
    assert list(chunk.columns) == cells
    rep['raw'] = dict(n_genes=len(genes), n_cells=len(cells), nnz=int(X.nnz), max_count=int(X.max()),
                      seconds_read=round(time.time() - t0, 1))
    assert len(set(genes)) == len(genes), 'duplicate gene names'
    n_us = sum('_' in g for g in genes)
    genes = [g.replace('_', '-') for g in genes]
    assert len(set(genes)) == len(genes)
    rep['genes_with_underscore_replaced'] = int(n_us)

    m = meta.set_index('sample_name')
    in_meta = pd.Index(cells).isin(m.index)
    rep['join'] = dict(count_columns=len(cells), matched=int(in_meta.sum()), count_columns_without_metadata=int((~in_meta).sum()),
                       metadata_rows_without_counts=int((~m.index.isin(cells)).sum()),
                       metadata_rows_without_counts_by_class=m.loc[~m.index.isin(cells), 'cell_class'].value_counts().to_dict())
    assert in_meta.all()
    md = m.loc[cells, ['cell_class', 'cell_subclass', 'cell_cluster', 'dissected_region', 'sequencing_qc_pass_fail']].copy()
    md['total_counts'] = np.asarray(X.sum(axis=0)).ravel()

    drops = []
    def drop(mask, why):
        d = md.loc[mask & keep]
        drops.append(dict(rule=why, n=int(len(d)),
                          by_class_subclass={f'{a} | {b}': int(n) for (a, b), n in
                                             d.groupby(['cell_class', 'cell_subclass']).size().items()}))
        return keep & ~mask
    keep = pd.Series(True, index=md.index)
    keep = drop(md.cell_class.isin(DROP_CLASS), f'cell_class in {DROP_CLASS}')
    keep = drop(md.cell_subclass.str.strip().eq(''), 'empty cell_subclass')
    keep = drop(md.sequencing_qc_pass_fail.eq('Fail'), "sequencing_qc_pass_fail == 'Fail'")
    keep = drop(md.total_counts < MIN_UMI, f'total counts < {MIN_UMI} (spacexr Reference min_UMI)')
    vc = md.loc[keep, 'cell_subclass'].value_counts()
    small = sorted(vc[vc < CELL_MIN_INSTANCE].index)
    keep = drop(md.cell_subclass.isin(small), f'subclass with < {CELL_MIN_INSTANCE} cells (CELL_MIN_INSTANCE): {small}')
    vc = md.loc[keep, 'cell_subclass'].value_counts()
    rep['n_max_cells_downsampling_needed'] = bool(vc.max() > N_MAX_CELLS)
    if vc.max() > N_MAX_CELLS:
        first = md.loc[keep].sort_index().groupby('cell_subclass', sort=False).head(N_MAX_CELLS).index
        keep = drop(~md.index.isin(first), f'deterministic downsampling to first {N_MAX_CELLS} per subclass')
    rep['drops'] = drops
    sel = np.flatnonzero(keep.to_numpy())
    Xk = X[:, sel].tocsc(); Xk.sort_indices()
    lab = md.iloc[sel].reset_index().rename(columns={'index': 'sample_name'})
    lab = lab[['sample_name', 'cell_subclass', 'cell_class', 'dissected_region', 'total_counts']]
    ren = {c: c.replace('/', '-') for c in sorted(lab.cell_subclass.unique()) if '/' in c}
    rep['renamed_subclasses_slash_to_dash'] = ren
    lab['cell_subclass'] = lab.cell_subclass.replace(ren)
    assert (np.asarray(Xk.sum(axis=0)).ravel() == lab.total_counts.to_numpy()).all()
    rep['final'] = dict(n_cells=int(Xk.shape[1]), n_genes=int(Xk.shape[0]), nnz=int(Xk.nnz),
                        n_subclasses=int(lab.cell_subclass.nunique()),
                        cells_per_subclass=lab.cell_subclass.value_counts().sort_index().to_dict(),
                        cells_per_region=lab.dissected_region.value_counts().to_dict(),
                        total_counts_min=int(lab.total_counts.min()), total_counts_median=float(lab.total_counts.median()))

    with h5py.File(VIS, 'r') as f:
        vg = [v.decode() for v in f['matrix/features/name'][()]]
    vg = set(g.replace('_', '-') for g in r_make_unique(vg))
    expressed = np.asarray((Xk > 0).sum(axis=1)).ravel() > 0
    rep['gene_overlap_with_visium'] = dict(visium_features=len(vg), reference_genes=len(genes),
                                           common=int(sum(g in vg for g in genes)),
                                           common_expressed_in_reference=int(sum(g in vg for g, e in zip(genes, expressed) if e)))

    with h5py.File(OUT / 'reference.h5', 'w') as f:
        f.create_dataset('data', data=Xk.data.astype(np.int32))
        f.create_dataset('indices', data=Xk.indices.astype(np.int32))
        f.create_dataset('indptr', data=Xk.indptr.astype(np.int64))
        f.create_dataset('shape', data=np.array(Xk.shape, dtype=np.int64))
        f.create_dataset('genes', data=np.array(genes, dtype='S'))
        f.create_dataset('cells', data=np.array(lab.sample_name, dtype='S'))
        f.attrs['orientation'] = 'CSC genes x cells; counts = SMART-Seq v4 exon read counts (GSE115746)'
    lab.to_csv(OUT / 'reference_labels.csv', index=False)
    rep['output_sha256'] = {p: sha256(OUT / p) for p in ('reference.h5', 'reference_labels.csv')}
    rep['seconds_total'] = round(time.time() - t0, 1)
    json.dump(rep, open(OUT / 'build.json', 'x'), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    if sys.argv[1:2] in (['-h'], ['--help']) or len(sys.argv) - 1 != 3:  # usage guard (repository copy)
        print(__doc__)
        sys.exit(0 if sys.argv[1:2] in (['-h'], ['--help']) else 2)
    SRC = Path(sys.argv[2]); VIS = Path(sys.argv[3]) / VIS_H5
    COUNTS = SRC / COUNTS_NAME
    META = SRC / META_NAME
    main(Path(sys.argv[1]))
