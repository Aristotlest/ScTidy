"""Display labels stay separate from exact expression and marker identities."""
import runpy
from pathlib import Path

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
import warnings

from sctidy.sc_dotplot import plot_seurat_dotplot, prepare_seurat_dotplot
from sctidy.visualization import plot_feature, _feature_display_labels


def dotplot(data, *, source, features, groupby, feature_label=None):
    """The kept R-parity dotplot on linear values, features in request order."""
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Scaling data with a low number of groups')
        table = prepare_seurat_dotplot(data, source=source, cell_type_column=groupby,
                                       features=features, input_scale='linear',
                                       sort_by_percent=False, feature_label=feature_label)
    return plot_seurat_dotplot(table)


@pytest.fixture
def data():
    a = ad.AnnData(sparse.csr_matrix([[1., 2., 3., 4.], [4., 3., 2., 1.]]),
        obs=pd.DataFrame({'group': ['A', 'B']}, index=['c1', 'c2']),
        var=pd.DataFrame({'gene_label': ['重复', '重复', None, '  ']},
                         index=['id1', 'id2', 'id3', 'id4']))
    a.obsm['X_umap'] = np.array([[0., 1.], [1., 0.]])
    # Local test-only font choice; production plotting never changes global rcParams.
    from matplotlib import font_manager
    font = Path('/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf')
    if font.exists():
        font_manager.fontManager.addfont(str(font))
    with plt.rc_context({'font.family': 'Droid Sans Fallback' if font.exists() else 'DejaVu Sans'}):
        yield a
    plt.close('all')


def test_actual_plotnine_labels_no_merging_or_mutation(data):
    before = data.copy()
    p = dotplot(data, source='X', features=list(data.var_names),
                           groupby='group', feature_label='gene_label')
    assert p.data.feature.cat.categories.tolist() == list(data.var_names)
    assert len(p.data) == 8
    fig = p.draw(); fig.canvas.draw()
    assert [t.get_text() for t in fig.axes[0].get_xticklabels()] == ['重复 [id1]', '重复 [id2]', 'id3', 'id4']
    assert p.data.loc[p.data.feature == 'id1', 'avg_exp'].tolist() == [1., 4.]
    pd.testing.assert_frame_equal(data.var, before.var)
    assert (data.X != before.X).nnz == 0
    default = dotplot(data, source='X', features=['id1'], groupby='group')
    assert default.draw().axes[0].get_xticklabels()[0].get_text() == 'id1'


def test_raw_axis_and_layer_source(data):
    raw = ad.AnnData(sparse.csr_matrix([[9., 8.], [7., 6.]]), obs=data.obs.copy(),
        var=pd.DataFrame({'gene_label': ['原始标签', 'raw-only']}, index=['id2', 'rawID']))
    data.raw = raw
    data.layers['reversed'] = data.X[:, ::-1].copy()
    p = dotplot(data, source='raw', features=['rawID', 'id2'],
                           groupby='group', feature_label='gene_label')
    fig = p.draw(); fig.canvas.draw()
    assert [t.get_text() for t in fig.axes[0].get_xticklabels()] == ['raw-only', '原始标签']
    assert p.data.loc[p.data.feature == 'id2', 'avg_exp'].tolist() == [9., 7.]
    ax = plot_feature(data, reduction='umap', source='raw', feature='id2', feature_label='gene_label')
    assert ax.get_title() == '原始标签'
    assert ax.collections[0].get_array().tolist() == [9., 7.]
    p = dotplot(data, source='layer:reversed', features=['id1'], groupby='group', feature_label='gene_label')
    assert p.data['avg_exp'].tolist() == [4., 1.]


def test_explicit_column_validation_no_auto_annotation(data):
    del data.var['gene_label']
    assert _feature_display_labels(data, 'X', ['id1'], None) == {'id1': 'id1'}
    with pytest.raises(ValueError, match='selected source feature axis'):
        dotplot(data, source='X', features=['id1'], groupby='group', feature_label='gene_label')
    data.var['gene_label'] = [1, 2, 3, 4]
    with pytest.raises(ValueError, match='strings or missing'):
        dotplot(data, source='X', features=['id1'], groupby='group', feature_label='gene_label')


def test_real_sqlite_duplicate_and_ambiguous_symbols(tmp_path, monkeypatch):
    import sqlite3
    from sctidy import gene_annotation_db as db
    from sctidy.sc_features import annotate_sc_features
    source, target = tmp_path / 'source.sqlite', tmp_path / 'annotation.sqlite'
    with sqlite3.connect(source) as con:
        con.executescript('CREATE TABLE metadata(name TEXT,value TEXT); '
            'CREATE TABLE genes(_id INTEGER,gene_id TEXT); '
            'CREATE TABLE gene_info(_id INTEGER,gene_name TEXT,symbol TEXT); '
            'CREATE TABLE ensembl(_id INTEGER,ensembl_id TEXT);')
        con.executemany('INSERT INTO metadata VALUES (?,?)', [('TAXID', '9606'), ('DBSCHEMA', 'HUMAN_DB')])
        con.executemany('INSERT INTO genes VALUES (?,?)', [(1, '1'), (2, '2'), (3, '3')])
        con.executemany('INSERT INTO gene_info VALUES (?,?,?)', [(1, 'a', 'DUP'), (2, 'b', 'DUP'), (3, 'c', 'OTHER')])
        con.executemany('INSERT INTO ensembl VALUES (?,?)', [(1, 'ENSG1'), (2, 'ENSG2'), (1, 'ENSG3'), (3, 'ENSG3')])
    db.build_gene_annotation_db(source, target, species='human', source_version='synthetic-label-test')
    monkeypatch.setattr(db, '_internal_db_path', lambda species: target)
    a = ad.AnnData(sparse.csr_matrix([[1., 2., 3., 4.], [4., 3., 2., 1.]]),
        obs=pd.DataFrame({'group': ['A', 'B']}, index=['c1', 'c2']),
        var=pd.DataFrame(index=['ENSG1', 'ENSG2', 'ENSG3', 'UNKNOWN']))
    out = annotate_sc_features(a, species='human', from_type='ENSEMBL')
    assert out.var.gene_label.tolist() == ['ENSG1_DUP', 'ENSG2_DUP', 'ENSG3_DUP;ENSG3_OTHER', 'UNKNOWN']
    assert pd.isna(out.var.gene_symbol.iloc[2])
    p = dotplot(out, source='X', features=list(a.var_names), groupby='group', feature_label='gene_label')
    assert p.data.feature.cat.categories.tolist() == list(a.var_names)
    fig = p.draw(); fig.canvas.draw()
    assert [t.get_text() for t in fig.axes[0].get_xticklabels()] == out.var.gene_label.tolist()
    assert (out.X != a.X).nnz == 0
    out.var['gene_label'] = 'user label'
    before = out.var.copy(deep=True)
    with pytest.raises(ValueError, match='output exists'):
        annotate_sc_features(out, species='human', inplace=True)
    pd.testing.assert_frame_equal(out.var, before)
    plt.close('all')


def test_real_offline_linear_tutorial():
    runpy.run_path(str(Path(__file__).resolve().parents[1] / 'examples/feature_labels_linear.py'))
