# SPDX-License-Identifier: GPL-3.0-or-later
"""Growth item 3b: build nested random cell subsets of the 10x 1.3M E18 mouse brain matrix as 10x MTX directories.

usage: python -I -B build_subsets.py H5 OUT_DIR
Permutation: numpy default_rng(20261129).permutation(n_barcodes); subset n = first n barcodes of that order
(so smaller subsets are prefixes of larger ones). Columns are written in that permutation order.
Each subsets/n<size>/ holds matrix.mtx.gz (genes x cells, coordinate integer general), genes.tsv.gz
(Ensembl id <TAB> symbol, no header), barcodes.tsv.gz. Barcode lists: barcode_lists/n<size>.txt.
The HDF5 is read with h5py only (column blocks streamed; whole arrays are never loaded).
"""
import sys
import gzip, hashlib, json, time
from pathlib import Path
import h5py
import numpy as np
import scipy.io
import scipy.io._fast_matrix_market as fmm
import scipy.sparse as sp

fmm.PARALLELISM = 1  # single-threaded Matrix Market writer
SEED = 20261129
SIZES = [200_000, 100_000, 50_000, 25_000, 10_000]
EXPECTED_SHA = '255a36ee92de25cb3568faa2c27d31fe6d0db30f285c5c977be8d6245de14044'
EXPECTED_SIZE = 4_216_018_749


def sha256(p, buf=1 << 24):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        while True:
            b = f.read(buf)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main(h5, out):
    t0 = time.time()
    assert h5.stat().st_size == EXPECTED_SIZE, h5.stat().st_size
    assert sha256(h5) == EXPECTED_SHA
    out.mkdir(parents=True, exist_ok=False)
    with h5py.File(h5, 'r') as f:
        g = f['mm10']
        n_genes, n_cells = (int(x) for x in g['shape'][:])
        barcodes = g['barcodes'][:].astype(str)
        genes = g['genes'][:].astype(str)
        symbols = g['gene_names'][:].astype(str)
        indptr = g['indptr'][:]
        assert len(barcodes) == n_cells and len(set(barcodes)) == n_cells and len(genes) == n_genes
        assert indptr.shape == (n_cells + 1,) and indptr[0] == 0
        perm = np.random.default_rng(SEED).permutation(n_cells)
        sel = perm[:max(SIZES)]
        sel_sorted = np.sort(sel)
        keep = np.zeros(n_cells, bool); keep[sel_sorted] = True
        # Stream original column blocks; collect selected columns in ascending original order.
        nnz_sel = np.diff(indptr)[sel_sorted]
        out_indptr = np.concatenate([[0], np.cumsum(nnz_sel)]).astype(np.int64)
        out_ind = np.empty(out_indptr[-1], dtype=np.int32); out_dat = np.empty(out_indptr[-1], dtype=np.int32)
        pos = 0; block = 20_000
        for c0 in range(0, n_cells, block):
            c1 = min(c0 + block, n_cells)
            cols = np.nonzero(keep[c0:c1])[0] + c0
            if cols.size == 0:
                continue
            lo, hi = int(indptr[c0]), int(indptr[c1])
            ind = g['indices'][lo:hi]; dat = g['data'][lo:hi]
            for c in cols:
                a, b = int(indptr[c]) - lo, int(indptr[c + 1]) - lo
                out_ind[pos:pos + b - a] = ind[a:b]; out_dat[pos:pos + b - a] = dat[a:b]; pos += b - a
            print(f'block {c0}-{c1} done, {time.time() - t0:.0f}s', flush=True)
        assert pos == out_indptr[-1]
    assert out_ind.max() < n_genes and out_dat.min() > 0
    m_sorted = sp.csc_matrix((out_dat, out_ind, out_indptr), shape=(n_genes, sel_sorted.size))
    m_sorted.has_sorted_indices = False; m_sorted.sort_indices()
    # Reorder columns to permutation order.
    where = np.searchsorted(sel_sorted, sel)
    m = m_sorted[:, where].tocsc()
    del m_sorted, out_ind, out_dat
    manifest = dict(source=str(h5), source_sha256=EXPECTED_SHA, genome_group='mm10', n_genes=n_genes,
                    n_cells_total=n_cells, seed=SEED, rng='numpy.random.default_rng(seed).permutation(n_cells)',
                    numpy=np.__version__, scipy=scipy.__version__, h5py=h5py.__version__, subsets={})
    bl = out / 'barcode_lists'; bl.mkdir()
    sums = []
    for n in sorted(SIZES):
        d = out / f'n{n}'; d.mkdir()
        bc = barcodes[sel[:n]]
        (bl / f'n{n}.txt').write_text('\n'.join(bc) + '\n')
        with gzip.open(d / 'barcodes.tsv.gz', 'wt', compresslevel=6) as f:
            f.write('\n'.join(bc) + '\n')
        with gzip.open(d / 'genes.tsv.gz', 'wt', compresslevel=6) as f:
            f.write(''.join(f'{e}\t{s}\n' for e, s in zip(genes, symbols)))
        sub = m[:, :n]
        with gzip.open(d / 'matrix.mtx.gz', 'wb', compresslevel=6) as f:
            scipy.io.mmwrite(f, sub, field='integer', symmetry='general')
        info = dict(n_cells=n, nnz=int(sub.nnz))
        for p in [d / 'matrix.mtx.gz', d / 'genes.tsv.gz', d / 'barcodes.tsv.gz', bl / f'n{n}.txt']:
            s = sha256(p); info[p.name] = s; sums.append(f'{s}  {p.relative_to(out)}')
        manifest['subsets'][f'n{n}'] = info
        print(f'n{n} written nnz={sub.nnz}, {time.time() - t0:.0f}s', flush=True)
    # Nesting check on barcode lists.
    for a, b in zip(sorted(SIZES)[:-1], sorted(SIZES)[1:]):
        assert (bl / f'n{b}.txt').read_text().startswith((bl / f'n{a}.txt').read_text())
    manifest['seconds'] = round(time.time() - t0, 1)
    (out / 'SHA256SUMS').write_text('\n'.join(sums) + '\n')
    json.dump(manifest, open(out / 'manifest.json', 'x'), indent=1)
    print('done', manifest['seconds'])


if __name__ == '__main__':
    if sys.argv[1:2] in (['-h'], ['--help']) or len(sys.argv) - 1 != 2:  # usage guard (repository copy)
        print(__doc__)
        sys.exit(0 if sys.argv[1:2] in (['-h'], ['--help']) else 2)
    main(Path(sys.argv[1]), Path(sys.argv[2]))
