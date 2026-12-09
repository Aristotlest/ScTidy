"""One scTidy run_scdblfinder() run, package defaults, random mode. Args: data_dir seed out_csv."""
import json, sys, time, warnings
from pathlib import Path
import anndata as ad
import numpy as np
import pandas as pd
from scipy import io
from sctidy.sc_doublets import run_scdblfinder


def main(data_dir, seed, out):
    d = Path(data_dir)
    x = io.mmread(d / 'counts.genes_by_cells.mtx').T.tocsr().astype(np.float64)
    genes = (d / 'gene_ids.tsv').read_text().splitlines(); cells = (d / 'cell_ids.tsv').read_text().splitlines()
    a = ad.AnnData(x, obs=pd.DataFrame({'library': 'L1'}, index=cells), var=pd.DataFrame(index=genes))
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        res = run_scdblfinder(a, source='X', library_column='library', random_seed=int(seed))
    elapsed = time.perf_counter() - start
    o = res.obs
    pd.DataFrame({'cell': o.index, 'score': o['scDblFinder_score'].map(lambda v: f'{v:.17g}'),
                  'class': o['scDblFinder_class'].astype(str)}).to_csv(out, index=False)
    record = res.uns['sctidy']['scdblfinder']; lib = record['libraries']['0']
    meta = dict(algorithm_version=record['algorithm_version'], dependencies=record['dependencies'], seed=int(seed),
                elapsed_s=elapsed, threshold=lib['threshold'], reason=lib['reason'],
                training_mode=lib['audit']['training_mode'], warnings=sorted({str(w.message) for w in caught}),
                assessed=bool(o['scDblFinder_score'].notna().all()))
    Path(out).with_suffix('.json').write_text(json.dumps(meta, indent=1, default=str))


if __name__ == '__main__':
    main(*sys.argv[1:4])
