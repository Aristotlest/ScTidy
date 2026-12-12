"""find_10x_sample_paths: synthetic 10x directory layouts, reader hand-off and an R cross-check
against the unchanged r_scripts/find_10x_sample_paths.R (sample IDs and resolved paths)."""
import gzip
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
from scipy import io, sparse

from tests import _paths
from sctidy.io.object_io import find_sample_paths, read_sc_object


def _write_matrix(directory, prefix='', gz=True, features='features'):
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(len(str(directory)))
    counts = sparse.random(30, 12, density=.3, random_state=rng, format='coo')
    counts.data = np.ceil(counts.data * 5)
    ext = '.gz' if gz else ''

    def opened(name):
        path = directory / f'{prefix}{name}{ext}'
        return gzip.open(path, 'wb') if gz else open(path, 'wb')
    with opened('matrix.mtx') as handle:
        io.mmwrite(handle, counts)
    with opened('barcodes.tsv') as handle:
        handle.write(''.join(f'CELL{j}-1\n' for j in range(12)).encode())
    with opened(f'{features}.tsv') as handle:
        handle.write(''.join(f'ENSG{i:05d}\tGene{i}\tGene Expression\n' for i in range(30)).encode())


@pytest.fixture
def subdirectory_root(tmp_path):
    root = tmp_path / 'A'
    _write_matrix(root / 'S1')
    _write_matrix(root / 'S2')
    _write_matrix(root / 'S3' / 'outs' / 'filtered_feature_bc_matrix')
    _write_matrix(root / 'S3' / 'outs' / 'raw_feature_bc_matrix')
    (root / 'notes').mkdir()
    (root / 'notes' / 'readme.txt').write_text('not a sample')
    return root


def test_subdirectories_sorted_and_cellranger_prefers_filtered(subdirectory_root):
    paths = find_sample_paths(subdirectory_root, platform='10x_chromium')
    assert list(paths) == ['S1', 'S2', 'S3']
    assert paths['S3'].endswith(os.path.join('outs', 'filtered_feature_bc_matrix'))
    assert all(Path(p).is_absolute() for p in paths.values())
    assert list(find_sample_paths(subdirectory_root, platform='10x_chromium', pattern='^S[12]$')) == ['S1', 'S2']


def test_ambiguous_matrix_directories_raise(subdirectory_root):
    _write_matrix(subdirectory_root / 'S3' / 'rerun' / 'filtered_feature_bc_matrix')
    with pytest.raises(ValueError, match='several filtered matrix directories'):
        find_sample_paths(subdirectory_root, platform='10x_chromium')
    with pytest.raises(ValueError, match='several filtered matrix directories'):
        find_sample_paths(subdirectory_root, platform='10x_chromium', matrix_subdirectory='other')
    assert list(find_sample_paths(subdirectory_root, platform='10x_chromium', matrix='raw', pattern='S3')) == ['S3']


def test_paths_feed_read_sc_object(subdirectory_root):
    paths = find_sample_paths(subdirectory_root, platform='10x_chromium')
    obj = read_sc_object(paths['S3'])
    assert obj.adata.shape == (12, 30)
    # X and counts are independent: in-place work on X never changes the counts.
    a = obj.adata
    assert a.layers['counts'] is not a.X and not np.shares_memory(a.layers['counts'].data, a.X.data)


def test_paths_chain_into_load_samples(subdirectory_root):
    import warnings
    from sctidy.io.object_io import load_samples
    from sctidy.core.tidy_dict import sctidy_dict
    paths = find_sample_paths(subdirectory_root, platform='10x_chromium', pattern='^S[12]$')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        chained = paths.load_samples(platform='10x_chromium', min_cells=0, min_features=0)
        nested = load_samples(paths, platform='10x_chromium', min_cells=0, min_features=0)
        raw = find_sample_paths(subdirectory_root, platform='10x_chromium', matrix='raw',
                                pattern='S3').load_samples(platform='10x_chromium', matrix='raw',
                                                           return_type='anndata')
    assert type(chained) is sctidy_dict and list(chained) == ['S1', 'S2']
    for name in chained:
        assert chained[name].adata.shape == nested[name].adata.shape
        assert (chained[name].adata.X != nested[name].adata.X).nnz == 0
    assert raw['S3'].uns['sctidy']['import']['matrix'] == 'raw'
    with pytest.raises(TypeError):
        paths.load_samples()                                       # platform is required


def test_prefixed_layout_links_without_touching_originals(tmp_path):
    root = tmp_path / 'geo'
    _write_matrix(root, prefix='GSM1_S1_')
    _write_matrix(root, prefix='GSM2_S10_', features='genes')
    before = {p.name: p.read_bytes() for p in root.iterdir()}
    links = tmp_path / 'links'
    paths = find_sample_paths(root, platform='10x_chromium', link_directory=links)
    assert list(paths) == ['GSM1_S1', 'GSM2_S10']
    assert {p.name: p.read_bytes() for p in root.iterdir()} == before
    assert sorted(os.listdir(paths['GSM2_S10'])) == ['barcodes.tsv.gz', 'features.tsv.gz', 'matrix.mtx.gz']
    assert all((Path(paths['GSM1_S1']) / n).is_symlink() for n in os.listdir(paths['GSM1_S1']))
    assert read_sc_object(paths['GSM2_S10']).adata.shape == (12, 30)
    with pytest.raises(ValueError, match='empty or absent'):
        find_sample_paths(root, platform='10x_chromium', link_directory=links)


def test_prefixed_uncompressed_and_mixed(tmp_path):
    plain = tmp_path / 'plain'
    _write_matrix(plain, prefix='P1_', gz=False, features='genes')
    paths = find_sample_paths(plain, platform='10x_chromium', link_directory=tmp_path / 'l1')
    assert sorted(os.listdir(paths['P1'])) == ['barcodes.tsv', 'genes.tsv', 'matrix.mtx']
    mixed = tmp_path / 'mixed'
    _write_matrix(mixed, prefix='M1_')
    (mixed / 'M1_barcodes.tsv.gz').rename(mixed / 'M1_barcodes.tsv')
    with pytest.raises(ValueError, match='all gzipped or all uncompressed'):
        find_sample_paths(mixed, platform='10x_chromium', link_directory=tmp_path / 'l2')


def test_invalid_inputs(tmp_path):
    with pytest.raises(ValueError, match='no 10x samples'):
        find_sample_paths(tmp_path, platform='10x_chromium', link_directory=tmp_path / 'links')
    with pytest.raises(ValueError, match='existing directory'):
        find_sample_paths(tmp_path / 'missing', platform='10x_chromium')
    with pytest.raises(ValueError, match='layout'):
        find_sample_paths(tmp_path, platform='10x_chromium', layout='flat')


R_SCRIPT = Path(_paths.R_SCRIPTS_DIR) / 'find_10x_sample_paths.R'


@pytest.mark.skipif(not (os.path.exists(_paths.RSCRIPT) and R_SCRIPT.is_file()),
                    reason='R reference Rscript or r_scripts/find_10x_sample_paths.R missing')
def test_matches_r_script(subdirectory_root, tmp_path):
    code = ('a <- commandArgs(TRUE); e <- new.env(); sys.source(a[1], envir = e)\n'
            'p <- suppressMessages(e$find_10x_sample_paths(a[2]))\n'
            'writeLines(paste(names(p), unname(p), sep = "\\t"), a[3])\n')
    (tmp_path / 'oracle.R').write_text(code)
    out = tmp_path / 'r.tsv'
    proc = subprocess.run([_paths.RSCRIPT, '--vanilla', str(tmp_path / 'oracle.R'), str(R_SCRIPT),
                           str(subdirectory_root), str(out)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-2000:]
    want = dict(line.split('\t') for line in out.read_text().splitlines())
    assert find_sample_paths(subdirectory_root, platform='10x_chromium') == want, json.dumps(want)


def test_returns_sc_tidy_dict(subdirectory_root):
    from sctidy.core.tidy_dict import sctidy_dict
    paths = find_sample_paths(subdirectory_root, platform='10x_chromium')
    assert type(paths) is sctidy_dict
    first = next(iter(paths))
    assert paths.pick_sub_dict(first) == {first: paths[first]}


def test_matrix_selects_raw_or_filtered_with_the_same_sample_ids(tmp_path):
    root = tmp_path / 'runs'
    for s in ('S1', 'S2'):
        _write_matrix(root / s / 'outs' / 'filtered_feature_bc_matrix')
        _write_matrix(root / s / 'outs' / 'raw_feature_bc_matrix')
    _write_matrix(root / 'S3' / 'filtered_gene_bc_matrices' / 'GRCh38')      # Cell Ranger v2
    _write_matrix(root / 'S3' / 'raw_gene_bc_matrices' / 'GRCh38')
    filtered = find_sample_paths(root, platform='10x_chromium')
    raw = find_sample_paths(root, platform='10x_chromium', matrix='raw')
    assert list(filtered) == list(raw) == ['S1', 'S2', 'S3']
    assert all(Path(p).name == 'filtered_feature_bc_matrix' for k, p in filtered.items() if k != 'S3')
    assert all(Path(p).name == 'raw_feature_bc_matrix' for k, p in raw.items() if k != 'S3')
    assert Path(filtered['S3']).parent.name == 'filtered_gene_bc_matrices'
    assert Path(raw['S3']).parent.name == 'raw_gene_bc_matrices'
    assert find_sample_paths(root, platform='10x_chromium', matrix='filtered') == filtered
    assert list(find_sample_paths(root, platform='10x_chromium', matrix='raw', pattern='S1')) == ['S1']


def test_matrix_kind_from_a_data_directory_named_raw(tmp_path):
    for kind in ('raw', 'filtered'):
        _write_matrix(tmp_path / kind / 'S1')
        _write_matrix(tmp_path / kind / 'S2')
    assert find_sample_paths(tmp_path / 'raw', platform='10x_chromium', matrix='raw') == {
        s: str((tmp_path / 'raw' / s).resolve()) for s in ('S1', 'S2')}
    with pytest.raises(ValueError, match=r"no filtered matrix for samples \['S1', 'S2'\]"):
        find_sample_paths(tmp_path / 'raw', platform='10x_chromium')
    plain = tmp_path / 'raw_data'                          # only an exact 'raw' name labels
    _write_matrix(plain / 'S1')
    assert list(find_sample_paths(plain, platform='10x_chromium')) == ['S1']


def test_a_sample_without_the_requested_kind_raises(tmp_path, subdirectory_root):
    # S1 and S2 are unlabelled (count as filtered); only S3 has a raw matrix.
    with pytest.raises(ValueError, match=r"no raw matrix for samples \['S1', 'S2'\]"):
        find_sample_paths(subdirectory_root, platform='10x_chromium', matrix='raw')
    assert list(find_sample_paths(subdirectory_root, platform='10x_chromium', matrix='raw', pattern='S3')) == ['S3']
    only_raw = tmp_path / 'only_raw'
    _write_matrix(only_raw / 'S1' / 'outs' / 'raw_feature_bc_matrix')
    with pytest.raises(ValueError, match=r"no filtered matrix for samples \['S1'\]"):
        find_sample_paths(only_raw, platform='10x_chromium')
    with pytest.raises(ValueError, match='matrix must be'):
        find_sample_paths(subdirectory_root, platform='10x_chromium', matrix='unfiltered')


def test_prefixed_layout_splits_raw_and_filtered(tmp_path):
    root = tmp_path / 'geo'
    for sample in ('GSM1_S1', 'GSM2_S2'):
        _write_matrix(root, prefix=f'{sample}_raw_')
        _write_matrix(root, prefix=f'{sample}_filtered_')
    before = {p.name: p.read_bytes() for p in root.iterdir()}
    filtered = find_sample_paths(root, platform='10x_chromium', link_directory=tmp_path / 'lf')
    raw = find_sample_paths(root, platform='10x_chromium', matrix='raw', link_directory=tmp_path / 'lr')
    assert list(filtered) == list(raw) == ['GSM1_S1', 'GSM2_S2']
    assert os.readlink(Path(raw['GSM1_S1']) / 'matrix.mtx.gz') == str(root / 'GSM1_S1_raw_matrix.mtx.gz')
    assert os.readlink(Path(filtered['GSM1_S1']) / 'matrix.mtx.gz') == str(
        root / 'GSM1_S1_filtered_matrix.mtx.gz')
    assert {p.name: p.read_bytes() for p in root.iterdir()} == before
    lonely = tmp_path / 'lonely'
    _write_matrix(lonely, prefix='S9_raw_')
    with pytest.raises(ValueError, match=r"no filtered matrix for samples \['S9'\]"):
        find_sample_paths(lonely, platform='10x_chromium', link_directory=tmp_path / 'l9')
    assert not (tmp_path / 'l9').exists()                  # nothing created on failure


def test_starsolo_gene_is_chosen_over_genefull(tmp_path):
    root = tmp_path / 'solo_runs'
    for feature in ('Gene', 'GeneFull'):
        for kind in ('filtered', 'raw'):
            _write_matrix(root / 'S1' / 'Solo.out' / feature / kind)
    for kind in ('filtered', 'raw'):
        paths = find_sample_paths(root, platform='10x_chromium', matrix=kind)
        assert {k: Path(v) for k, v in paths.items()} == {'S1': root / 'S1' / 'Solo.out' / 'Gene' / kind}


def test_sample_folder_named_like_a_kind_loads_as_found(tmp_path):
    # Files directly in 'Tumor_raw': the folder name is the sample ID, not a raw/filtered label,
    # for find_sample_paths and load_samples alike.
    from sctidy.io.object_io import load_samples
    _write_matrix(tmp_path / 'data' / 'Tumor_raw')
    paths = find_sample_paths(tmp_path / 'data', platform='10x_chromium')
    assert list(paths) == ['Tumor_raw']
    loaded = load_samples(paths, platform='10x_chromium', min_cells=0, min_features=1,
                          add_qc_metrics=False, return_type='anndata')
    assert loaded['Tumor_raw'].n_obs > 0
    # The same folder under another sample ID; a vendor-named folder passed directly keeps its label.
    loaded = load_samples({'T1': tmp_path / 'data' / 'Tumor_raw'}, platform='10x_chromium',
                          min_cells=0, min_features=1, add_qc_metrics=False, return_type='anndata')
    assert loaded['T1'].n_obs > 0
    _write_matrix(tmp_path / 'outs' / 'raw_feature_bc_matrix')
    with pytest.raises(ValueError, match='holds raw'):
        load_samples({'T1': tmp_path / 'outs' / 'raw_feature_bc_matrix'}, platform='10x_chromium',
                     min_cells=0, min_features=1, add_qc_metrics=False, return_type='anndata')
    _write_matrix(tmp_path / 'multi' / 'sample_raw_feature_bc_matrix')   # Cell Ranger multi name
    with pytest.raises(ValueError, match='holds raw'):
        load_samples({'T1': tmp_path / 'multi' / 'sample_raw_feature_bc_matrix'},
                     platform='10x_chromium', min_cells=0, min_features=1, add_qc_metrics=False,
                     return_type='anndata')
