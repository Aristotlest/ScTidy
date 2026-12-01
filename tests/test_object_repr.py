"""ScTidyObject text and HTML representations."""
import anndata as ad
import numpy as np
import pandas as pd
import pytest

from sctidy.history import clear_session_history, set_history_recording
from sctidy.sc_tidy_object import ScTidyObject


@pytest.fixture(autouse=True)
def recording():
    previous = set_history_recording(True)
    yield
    set_history_recording(previous)
    clear_session_history()


def _object():
    a = ad.AnnData(np.ones((5, 3)), obs=pd.DataFrame({'group': list('aabbb')}, index=list('vwxyz')),
                   var=pd.DataFrame(index=['G1', 'G2', 'G3']))
    a.layers['counts'] = a.X.copy()
    a.obsm['X_pca'] = np.zeros((5, 2))
    a.uns['sctidy'] = {
        'schema_version': '1.0', 'sources': {'X': {'kind': 'counts'}}, 'reductions': {},
        'defaults': {'source': 'X'},
        'cluster_columns': {'leiden_res_0_5': {'algorithm': 'leiden'}},
        'history': {f'{i:04d}': {'step': i, 'function': f'step_{i}'} for i in range(1, 6)},
    }
    return ScTidyObject(a)


def test_repr_first_line_and_compact_rows():
    text = repr(_object())
    lines = text.splitlines()
    assert lines[0] == 'ScTidyObject(cells=5, features=3)'
    assert 'layers: counts' in lines
    assert 'reductions: X_pca (2)' in lines
    assert 'clusters: leiden_res_0_5' in lines
    assert 'sources: X' in lines and "defaults: source='X'" in lines
    assert 'history (5 steps): 0003 step_3; 0004 step_4; 0005 step_5' in lines


def test_repr_plain_object_and_malformed_metadata():
    obj = ScTidyObject(ad.AnnData(np.ones((2, 2))))
    assert repr(obj).splitlines()[0] == 'ScTidyObject(cells=2, features=2)'
    obj.adata.uns['sctidy'] = {'history': {'0001': 'not a mapping', 'x': 1}, 'defaults': []}
    assert 'history (1 steps): 0001 ?' in repr(obj)
    long = ScTidyObject(ad.AnnData(np.ones((2, 30)), obs=pd.DataFrame(
        {f'col{i}': 0 for i in range(20)}, index=['a', 'b'])))
    assert 'metadata: col0, col1, col2, col3, col4, col5, col6, col7, ... (+12)' in repr(long)


def test_repr_html_escapes_untrusted_names():
    obj = _object()
    obj.adata.obs['<script>alert("x")</script>'] = 1
    obj.adata.layers['<b>bold</b>'] = obj.adata.X.copy()
    html = obj._repr_html_()
    assert '<script>' not in html and '<b>bold' not in html
    assert '&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt;' in html
    assert html.startswith('<div') and html.endswith('</div>')
    assert 'ScTidyObject 5 cells &times; 3 features' in html
    assert 'href' not in html and '<link' not in html and '<style' not in html


def test_repr_history_row_keeps_called_facade_name():
    obj = _object().NormalizeData(source='layer:counts')
    assert repr(obj).splitlines()[-1].endswith('0006 ScTidyObject.NormalizeData')
