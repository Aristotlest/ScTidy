"""Synthetic unified reader: dispatch plus actual existing readers, no study data."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pytest
from sctidy.io.object_io import read_sc_object
from sctidy.core.tidy_object import sctidy_object
from tests.io.test_spatial_io import fixture_10x, gem, gef, snapshot


def test_auto_visium_and_single_cell_explicit(tmp_path):
    root = fixture_10x(tmp_path / 'outs')
    before = snapshot(root)
    obj = read_sc_object(root, platform='auto', sample_id='s')
    assert isinstance(obj, sctidy_object)
    assert obj.adata.obs['platform'].eq('visium').all()
    np.testing.assert_array_equal(obj.adata.obsm['spatial'], [[0, 0], [200, 20], [300, 30]])
    bare = root / 'filtered_feature_bc_matrix'
    # A 10x matrix directory without a spatial signature is read as single-cell by default.
    single = read_sc_object(bare)
    assert isinstance(single, sctidy_object)
    assert single.adata.layers['counts'].sum() == 6
    explicit = read_sc_object(bare, platform='10x_chromium')
    assert (single.adata.X != explicit.adata.X).nnz == 0
    assert snapshot(root) == before


def test_auto_hd_and_resolution_selection(tmp_path):
    root = tmp_path / 'outs'
    square = fixture_10x(root / 'binned_outputs' / 'square_008um')
    # HD CSV remains explicit, matching the underlying platform reader contract.
    obj = read_sc_object(root, platform='auto', sample_id='hd', bin_size=8,
                            positions_file='spatial/tissue_positions.csv')
    assert obj.adata.obs['platform'].eq('visium_hd').all()
    assert obj.adata.obs['observation_unit'].eq('square_bin').all()
    selected = read_sc_object(square, platform='auto', sample_id='hd',
                                 positions_file='spatial/tissue_positions.csv')
    np.testing.assert_array_equal(obj.adata.X.toarray(), selected.adata.X.toarray())
    with pytest.raises(ValueError, match='explicit square'):
        read_sc_object(root, platform='auto', sample_id='hd')
    with pytest.raises(ValueError, match='conflicts'):
        read_sc_object(square, platform='auto', sample_id='hd', bin_size=16)


@pytest.mark.parametrize('suffix', ['.gem', '.gem.gz', '.gef'])
def test_auto_stereo_and_explicit_equivalence(tmp_path, suffix):
    p = (gef if suffix == '.gef' else gem)(tmp_path / ('sample' + suffix))
    before = p.read_bytes()
    obj = read_sc_object(p, platform='auto', sample_id='stereo', bin_size=2)
    explicit = read_sc_object(p, platform='stereoseq', sample_id='stereo', bin_size=2)
    assert isinstance(obj, sctidy_object)
    assert obj.adata.obs['platform'].eq('stereoseq').all()
    assert obj.adata.layers['counts'].sum() == (18 if suffix == '.gef' else 6)
    np.testing.assert_array_equal(obj.adata.X.toarray(), explicit.adata.X.toarray())
    assert p.read_bytes() == before
    with pytest.raises(TypeError, match='bin_size'):
        read_sc_object(p, platform='auto', sample_id='stereo')


def test_ambiguous_platform_and_format_rejected(tmp_path):
    root = fixture_10x(tmp_path / 'outs')
    (root / 'binned_outputs').mkdir()
    with pytest.raises(ValueError, match='ambiguous'):
        read_sc_object(root, platform='auto', sample_id='s')
    assert read_sc_object(root, platform='visium', sample_id='s').adata.n_obs == 3
    p = tmp_path / 'matrix.h5'
    p.write_bytes(b'not-a-real-H5')
    with pytest.raises(ValueError, match='platform must be one of'):
        read_sc_object(p, platform='other')
    with pytest.raises(FileNotFoundError):
        read_sc_object(tmp_path / 'missing', platform='auto')


def test_h5ad_preserves_spatial_without_reclassification(tmp_path):
    p = gem(tmp_path / 'sample.gem')
    obj = read_sc_object(p, platform='auto', sample_id='s', bin_size=1)
    saved = tmp_path / 'saved.h5ad'
    obj.adata.write_h5ad(saved)
    restored = read_sc_object(saved, platform='auto')
    assert isinstance(restored, sctidy_object)
    assert restored.adata.uns['spatial']['s']['metadata']['platform'] == 'stereoseq'
    np.testing.assert_array_equal(restored.adata.obsm['spatial'], obj.adata.obsm['spatial'])


def test_data_type_and_single_cell_are_renamed(tmp_path):
    bare = fixture_10x(tmp_path / 'outs') / 'filtered_feature_bc_matrix'
    with pytest.raises(TypeError, match='data_type was renamed to platform'):
        read_sc_object(bare, data_type='single_cell')
    with pytest.raises(ValueError, match="use platform='10x_chromium'"):
        read_sc_object(bare, platform='single_cell')
