"""Run from the project root with the ScTidy environment: python -B examples/spatial_platforms.py

Only tiny synthetic inputs are created; all files are automatically cleaned up.
"""
from pathlib import Path
import sys
import tempfile

import matplotlib
matplotlib.use('Agg')
import pandas as pd
from scipy import io, sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sctidy.spatial_io import read_visium, read_visium_hd, read_stereoseq
from sctidy.sc_tidy_object import ScTidyObject
from sctidy.sc_spatial_plotting import prepare_seurat_spatial, plot_seurat_spatial

with tempfile.TemporaryDirectory(prefix='sctidy-spatial-') as temporary:
    root = Path(temporary)
    visium = root / 'visium_outs'
    hd = root / 'hd_outs' / 'binned_outputs' / 'square_008um'
    # Write explicit 10x MTX fixtures at two independent platform locations.
    for folder in (visium, hd):
        matrix_dir = folder / 'filtered_feature_bc_matrix'
        matrix_dir.mkdir(parents=True)
        io.mmwrite(matrix_dir / 'matrix.mtx', sparse.coo_matrix([[1, 3], [2, 0]]))
        (matrix_dir / 'features.tsv').write_text('toy1\tToyA\tGene Expression\ntoy2\tToyB\tGene Expression\n')
        (matrix_dir / 'barcodes.tsv').write_text('AA\nBB\n')
        (folder / 'spatial').mkdir()
        # Deliberately shuffle the coordinate rows to demonstrate barcode joins.
        (folder / 'spatial' / 'tissue_positions.csv').write_text(
            'barcode,in_tissue,array_row,array_col,pxl_row_in_fullres,pxl_col_in_fullres\n'
            'BB,0,1,1,50,100\nAA,1,0,0,0,0\n')
    molecule_file = root / 'synthetic.gem'
    molecule_file.write_text('#FileFormat=GEMv0.2\ngeneID\tgeneName\tx\ty\tMIDCount\n'
                             'toy1\tToyA\t0\t0\t1\ntoy1\tToyA\t1\t1\t2\n'
                             'toy2\tToyB\t2\t0\t3\n')
    v = read_visium(visium, sample_id='visium_demo', tissue_only=False)
    h = read_visium_hd(root / 'hd_outs', sample_id='hd_demo', bin_size=8,
                       positions_file='spatial/tissue_positions.csv')
    s = read_stereoseq(molecule_file, sample_id='stereo_demo', bin_size=2,
                       origin='synthetic lattice origin', y_direction='down')
    print('Independent readers:', [(a.obs.platform.iloc[0], a.shape, int(a.X.sum())) for a in (v, h, s)])
    for a in (v, h, s):
        # No real biological feature flags can be inferred for toy genes.
        # Real data should first use AnnotateScFeatures with an explicit species.
        for flag in ('mt', 'ribo', 'hb'):
            a.var['qc_' + flag] = pd.array([pd.NA] * a.n_vars, dtype='boolean')
        obj = ScTidyObject(a).CalculateQC(source='layer:counts')
        obj = obj.NormalizeData(source='layer:counts')
        prepared = prepare_seurat_spatial(obj, coordinate_key='spatial',
                                          features=['toy1'], source='layer:lognorm')
        plot = plot_seurat_spatial(prepared, y_direction='down')
        figure = plot.draw()
        destination = root / f'{a.obs.platform.iloc[0]}.png'
        plot.save(destination, verbose=False)
        assert destination.stat().st_size > 0 and figure.axes
        assert obj.adata.layers['counts'].sum() == a.X.sum()
        print(a.obs.platform.iloc[0], 'QC + lognorm + spatial draw/save OK;',
              'PNG bytes:', destination.stat().st_size,
              '; observation unit:', a.obs.observation_unit.iloc[0])
    print('No persistent output: temporary fixtures and plots are removed on exit.')
