"""Synthetic linear spatial workflow; no output unless explicitly requested."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from anndata import AnnData
from sctidy.sc_spatial_plotting import prepare_seurat_spatial, plot_spatial


def main():
    data = AnnData(np.array([[0., 3.], [1., 2.], [2., 1.], [3., 0.]]),
                   obs=pd.DataFrame({'region': ['A', 'A', 'B', 'B'],
                                     'sample': ['one', 'two', 'one', 'two']},
                                    index=['spot1', 'spot2', 'spot3', 'spot4']),
                   var=pd.DataFrame(index=['GeneA', 'GeneB']))
    data.obsm['spatial'] = np.array([[.5, .5], [1.5, .5], [.5, 1.5], [1.5, 1.5]])
    image = np.array([[[.9, .8, .8], [.8, .9, .8]], [[.8, .8, .9], [.9, .9, .9]]])
    prepared = prepare_seurat_spatial(data, coordinate_key='spatial',
                                     features=['GeneA', 'GeneB'], source='X',
                                     split_by='sample', random_seed=42, order=True)
    figure = plot_spatial(prepared, y_direction='down', plot_n_columns=2,
                                image=image, image_extent=(0, 2, 0, 2),
                                point_size=3, expression_range=(0, 3))
    return data, prepared, figure


def multi_image_example():
    """Return one named result; draw/save remain caller actions."""
    data, _, _ = main()
    data.obs['library'] = ['A', 'A', 'B', 'B']
    data.obsm['spatial'][2:] += 100
    image = np.array([[[1., 0, 0], [0, 1, 0]], [[0, 0, 1], [1, 1, 1]]])
    registrations = {
        'A-hires': dict(library='A', coordinate_unit='pixel', y_direction='down',
                        image=image, image_extent=(0, 2, 0, 2)),
        'B-hires': dict(library='B', coordinate_unit='micrometer', y_direction='up',
                        image=1-image, image_extent=(100, 102, 100, 102)),
        'A-alternative': dict(library='A', coordinate_unit='pixel', y_direction='up',
                              image=1-image, image_extent=(0, 2, 0, 2))}
    prepared = prepare_seurat_spatial(
        data, coordinate_key='spatial', library_column='library',
        image_mapping=registrations, features=['GeneA', 'GeneB'], source='X',
        split_by='sample', random_seed=42, order=True)
    figure = plot_spatial(prepared, plot_n_columns=3, expression_range=(0, 3))
    categorical = prepare_seurat_spatial(
        data, coordinate_key='spatial', library_column='library',
        image_mapping=registrations, cell_type_column='region')
    category_figure = plot_spatial(categorical, color_values={'B': 'orange'})
    return dict(data=data, prepared=prepared, figure=figure, category_figure=category_figure)


if __name__ == '__main__':
    import tempfile
    from pathlib import Path
    import matplotlib.pyplot as plt
    _, _, plot = main()
    multi = multi_image_example()
    try:
        with tempfile.TemporaryDirectory() as folder:
            for name, figure in [('single', plot), ('multi', multi['figure']),
                                 ('categories', multi['category_figure'])]:
                figure.draw()
                figure.save(Path(folder) / f'{name}.png', verbose=False)
    finally:
        plt.close('all')
