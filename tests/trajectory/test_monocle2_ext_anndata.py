"""scTidy extension (not Monocle 2): explicit AnnData write-back. Synthetic data, no R oracle."""
import anndata as ad
import numpy as np
import pandas as pd
import pytest

from sctidy.trajectory._monocle2_ext_common import EXTENSION_NOTE
from sctidy.trajectory.monocle2_ext_anndata import add_monocle2_trajectory_to_anndata
from sctidy.core.tidy_object import sctidy_object

from tests._monocle2_ext_synthetic import clean_trajectory, stability

EXTRA = ['outside_1', 'outside_2']


def _adata():
    counts, _, _ = clean_trajectory()
    names = list(counts.columns) + EXTRA
    return ad.AnnData(X=np.zeros((len(names), 2), dtype=np.float32), obs=pd.DataFrame(index=names),
                      var=pd.DataFrame(index=['v1', 'v2']))


def test_default_returns_copy_with_trajectory_values():
    _, _, ref = clean_trajectory()
    adata = _adata()
    out = add_monocle2_trajectory_to_anndata(adata, ref)
    assert out is not adata and list(adata.obs.columns) == [] and 'monocle2' not in adata.uns
    cells = ref['cells']
    obs = out.obs.loc[cells.index]
    np.testing.assert_array_equal(obs.monocle2_pseudotime.to_numpy(), cells.Pseudotime.to_numpy(float))
    assert (obs.monocle2_State.astype(str) == cells.State.astype(str)).all()
    assert isinstance(out.obs.monocle2_State.dtype, pd.CategoricalDtype)
    assert out.obs.loc[EXTRA, 'monocle2_pseudotime'].isna().all()
    assert out.obs.loc[EXTRA, 'monocle2_State'].isna().all()
    axes = out.uns['monocle2']['coordinate_axes']
    assert out.obsm['X_monocle2'].shape == (adata.n_obs, len(axes))
    np.testing.assert_array_equal(out.obsm['X_monocle2'][:len(cells)], cells[axes].to_numpy(float))
    native = out.uns['monocle2']
    graph = ref['trajectory_graph']
    assert native['principal_root'] == str(graph['principal_root'])
    assert native['principal_branch_nodes'] == [str(v) for v in graph['principal_branch_nodes']]
    assert native['extension'] == EXTENSION_NOTE and native['sctidy_kind'] == 'monocle2_trajectory'
    assert 'add_monocle2_trajectory_to_anndata:monocle2' in out.uns['sctidy']['trajectory']


def test_stability_columns_and_h5ad_roundtrip(tmp_path):
    _, _, ref = clean_trajectory()
    out = add_monocle2_trajectory_to_anndata(_adata(), ref, key_added='m2', stability=stability('clean'))
    assert str(out.obs.m2_stability_flagged.dtype) == 'boolean'
    assert out.obs.loc[EXTRA, 'm2_stability_flagged'].isna().all()
    path = tmp_path / 'traj.h5ad'
    out.write_h5ad(path)
    back = ad.read_h5ad(path)
    pd.testing.assert_frame_equal(back.obs, out.obs)
    np.testing.assert_array_equal(back.obsm['X_m2'], out.obsm['X_m2'])
    pd.testing.assert_frame_equal(back.uns['m2']['nodes'], out.uns['m2']['nodes'], check_dtype=False)
    assert list(back.uns['m2']['principal_branch_nodes']) == out.uns['m2']['principal_branch_nodes']


def test_inplace_and_wrapper():
    _, _, ref = clean_trajectory()
    adata = _adata()
    same = add_monocle2_trajectory_to_anndata(adata, ref, inplace=True)
    assert same is adata and 'monocle2_pseudotime' in adata.obs
    wrapped = sctidy_object(_adata())
    result = add_monocle2_trajectory_to_anndata(wrapped, ref)
    assert isinstance(result, sctidy_object) and result is not wrapped
    assert 'monocle2_pseudotime' not in wrapped.adata.obs


def test_occupied_keys_are_never_overwritten():
    _, _, ref = clean_trajectory()
    out = add_monocle2_trajectory_to_anndata(_adata(), ref)
    with pytest.raises(ValueError, match='occupied'):
        add_monocle2_trajectory_to_anndata(out, ref)
    adata = _adata()
    adata.obs['monocle2_State'] = 'x'
    with pytest.raises(ValueError, match='occupied'):
        add_monocle2_trajectory_to_anndata(adata, ref)
    assert (adata.obs.monocle2_State == 'x').all()


def test_input_validation():
    _, _, ref = clean_trajectory()
    adata = _adata()
    with pytest.raises(ValueError, match='key_added'):
        add_monocle2_trajectory_to_anndata(adata, ref, key_added='bad key')
    with pytest.raises(ValueError, match='inplace'):
        add_monocle2_trajectory_to_anndata(adata, ref, inplace='yes')
    with pytest.raises(ValueError, match='obs_names'):
        add_monocle2_trajectory_to_anndata(adata[:10].copy(), ref)
    with pytest.raises(ValueError, match='stability must be'):
        add_monocle2_trajectory_to_anndata(adata, ref, stability={'summary': {}})
    with pytest.raises(TypeError, match='AnnData'):
        add_monocle2_trajectory_to_anndata(pd.DataFrame(), ref)
