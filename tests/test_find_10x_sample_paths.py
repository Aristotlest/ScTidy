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

import _paths
from sctidy.object_io import find_10x_sample_paths, read_sc_object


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
    paths = find_10x_sample_paths(subdirectory_root)
    assert list(paths) == ['S1', 'S2', 'S3']
    assert paths['S3'].endswith(os.path.join('outs', 'filtered_feature_bc_matrix'))
    assert all(Path(p).is_absolute() for p in paths.values())
    assert list(find_10x_sample_paths(subdirectory_root, pattern='^S[12]$')) == ['S1', 'S2']


def test_ambiguous_matrix_directories_raise(subdirectory_root):
    with pytest.raises(ValueError, match='several matrix directories'):
        find_10x_sample_paths(subdirectory_root, matrix_subdirectory='other')


def test_paths_feed_read_sc_object(subdirectory_root):
    paths = find_10x_sample_paths(subdirectory_root)
    obj = read_sc_object(paths['S3'])
    assert obj.adata.shape == (12, 30)


def test_prefixed_layout_links_without_touching_originals(tmp_path):
    root = tmp_path / 'geo'
    _write_matrix(root, prefix='GSM1_S1_')
    _write_matrix(root, prefix='GSM2_S10_', features='genes')
    before = {p.name: p.read_bytes() for p in root.iterdir()}
    links = tmp_path / 'links'
    paths = find_10x_sample_paths(root, link_directory=links)
    assert list(paths) == ['GSM1_S1', 'GSM2_S10']
    assert {p.name: p.read_bytes() for p in root.iterdir()} == before
    assert sorted(os.listdir(paths['GSM2_S10'])) == ['barcodes.tsv.gz', 'features.tsv.gz', 'matrix.mtx.gz']
    assert all((Path(paths['GSM1_S1']) / n).is_symlink() for n in os.listdir(paths['GSM1_S1']))
    assert read_sc_object(paths['GSM2_S10']).adata.shape == (12, 30)
    with pytest.raises(ValueError, match='empty or absent'):
        find_10x_sample_paths(root, link_directory=links)


def test_prefixed_uncompressed_and_mixed(tmp_path):
    plain = tmp_path / 'plain'
    _write_matrix(plain, prefix='P1_', gz=False, features='genes')
    paths = find_10x_sample_paths(plain, link_directory=tmp_path / 'l1')
    assert sorted(os.listdir(paths['P1'])) == ['barcodes.tsv', 'genes.tsv', 'matrix.mtx']
    mixed = tmp_path / 'mixed'
    _write_matrix(mixed, prefix='M1_')
    (mixed / 'M1_barcodes.tsv.gz').rename(mixed / 'M1_barcodes.tsv')
    with pytest.raises(ValueError, match='all gzipped or all uncompressed'):
        find_10x_sample_paths(mixed, link_directory=tmp_path / 'l2')


def test_invalid_inputs(tmp_path):
    with pytest.raises(ValueError, match='no 10x samples'):
        find_10x_sample_paths(tmp_path, link_directory=tmp_path / 'links')
    with pytest.raises(ValueError, match='existing directory'):
        find_10x_sample_paths(tmp_path / 'missing')
    with pytest.raises(ValueError, match='layout'):
        find_10x_sample_paths(tmp_path, layout='flat')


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
    assert find_10x_sample_paths(subdirectory_root) == want, json.dumps(want)


def test_returns_sc_tidy_dict(subdirectory_root):
    from sctidy.sc_tidy_dict import ScTidyDict
    paths = find_10x_sample_paths(subdirectory_root)
    assert type(paths) is ScTidyDict
    first = next(iter(paths))
    assert paths.pick_sub_dict(first) == {first: paths[first]}
