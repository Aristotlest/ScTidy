"""AnnData handoff contracts with synthetic matrices and mocked vendor execution."""
from pathlib import Path
import gzip
import shutil
import sys
from types import SimpleNamespace

import anndata as ad
import pandas as pd
import nbformat
import pytest
from scipy import sparse

from sctidy.fastq import omics_workflow as fw
from sctidy.fastq import starsolo_workflow as sw
from sctidy.core.tidy_object import sctidy_object
from sctidy.pp.scanpy_workflow import normalize_log1p
from tests.fastq.test_fastq_workflow import synthetic_cellranger
from tests.io.test_starsolo_workflow import inputs, solo


def assert_matrices_equal(left, right):
    assert left.obs_names.equals(right.obs_names)
    assert left.var_names.equals(right.var_names)
    assert set(left.layers) == set(right.layers)
    # AnnData H5AD writing may encode repeated strings as categoricals.
    pd.testing.assert_frame_equal(left.obs, right.obs, check_dtype=False, check_categorical=False)
    pd.testing.assert_frame_equal(left.var, right.var, check_dtype=False, check_categorical=False)
    for a, b in [(left.X, right.X)] + [(left.layers[k], right.layers[k]) for k in left.layers]:
        assert sparse.issparse(a) and sparse.issparse(b)
        assert (a != b).nnz == 0


@pytest.mark.parametrize('backend', ['starsolo', 'cellranger', 'both'])
@pytest.mark.parametrize('save', [False, True])
def test_auto_read_handoff_native_retention_and_explicit_save(tmp_path, monkeypatch, backend, save):
    fq, ref, genome, whitelist = inputs(tmp_path)
    fixtures = tmp_path / 'fixtures'
    fixtures.mkdir()
    original = synthetic_cellranger(fixtures)
    # Synthetic nonempty BAM sentinel: retention only, not BAM validity validation.
    (original / 'outs/possorted_genome_bam.bam').write_bytes(b'synthetic-bam')
    output = tmp_path / 'out'
    calls = []

    def execute(argv, **kwargs):
        calls.append(argv)
        assert kwargs['shell'] is False
        assert kwargs['env']['OMP_NUM_THREADS'] == '1'
        cr = output / ('cellranger/S1' if backend == 'both' else 'S1')
        if argv[1] == 'count':
            shutil.copytree(original, cr)
            barcodes = cr / 'outs/filtered_feature_bc_matrix/barcodes.tsv'
            with gzip.open(str(barcodes) + '.gz', 'wb') as stream:
                stream.write(barcodes.read_bytes())
            barcodes.unlink()  # Replace only our synthetic plain barcode fixture.
        elif argv[1] == 'index':
            Path(argv[-1]).write_bytes(b'synthetic-bai')
        elif argv[1] not in ('quickcheck', 'idxstats'):
            run = Path(argv[argv.index('--outFileNamePrefix') + 1])
            solo(run)
            (run / 'Aligned.sortedByCoord.out.bam').write_bytes(b'synthetic-bam')
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(fw.shutil, 'which', lambda tool: sys.executable)
    monkeypatch.setattr(fw.subprocess, 'run', execute)
    names = ('cellranger', 'starsolo') if backend == 'both' else (backend,)
    saves = {name: tmp_path / f'{name}.h5ad' for name in names}
    options = dict(backend=backend, starsolo_genome_dir=genome,
                   starsolo_whitelist=whitelist, starsolo_chemistry='10x_3prime_v3',
                   memory_gb=20, n_jobs=1, run=True)
    if save:
        options['output_h5ad'] = saves if backend == 'both' else saves[backend]
    result = fw.fastq_to_object('S1', fq, ref, output, **options)
    if backend == 'both':
        assert isinstance(result, dict) and set(result) == set(names)
        objects = result
    else:
        assert isinstance(result, sctidy_object)
        objects = {backend: result}
    if not save:
        assert not list(tmp_path.rglob('*.h5ad'))
    for name, obj in objects.items():
        a = obj.adata
        record = a.uns['sctidy']['fastq_workflow']
        bam = Path(record['bam'])
        assert bam.read_bytes() == b'synthetic-bam'
        root = bam.parent if name == 'starsolo' else bam.parent.parent
        native_before = {p: p.read_bytes() for p in root.rglob('*') if p.is_file()}
        if name == 'starsolo':
            assert Path(record['bai']).read_bytes() == b'synthetic-bai'
            expected = sw.read_starsolo_velocity(root, sample_id='S1').adata
            assert record['protocol'] == '10x_3prime_v3'
            assert set(a.layers) == {'counts', 'spliced', 'unspliced', 'ambiguous'}
        else:
            expected = fw._read_cellranger_counts(root, sample_id='S1')
            assert set(a.layers) == {'counts'}  # Cell Ranger backend: gene counts only.
            assert record['backend'] == 'cellranger' and record['velocity_layers'] is False
        assert_matrices_equal(a, expected)
        assert (a.X != a.layers['counts']).nnz == 0
        assert a.uns['sctidy']['defaults']['source'] == 'layer:counts'
        assert 'species' not in a.uns['sctidy'] and 'species' not in a.var
        before = a.copy()
        normalized = normalize_log1p(a, source='layer:counts', layer='lognorm', set_x=False)
        assert normalized is not a and 'lognorm' in normalized.layers
        assert 'lognorm' not in a.layers
        assert_matrices_equal(a, before)
        assert (normalized.layers['counts'] != a.layers['counts']).nnz == 0
        assert (normalized.X != a.X).nnz == 0
        if save:
            assert_matrices_equal(a, ad.read_h5ad(saves[name]))
        else:
            # Explicit native save of the loaded object: no second matrix reader.
            destination = tmp_path / f'{name}-manual.h5ad'
            assert not destination.exists()
            a.write_h5ad(destination)
            assert_matrices_equal(a, ad.read_h5ad(destination))
        assert all(p.read_bytes() == content for p, content in native_before.items())
    if save:
        previous_calls = len(calls)
        with pytest.raises(FileExistsError):
            fw.fastq_to_object('S1', fq, ref, output, **options)
        assert len(calls) == previous_calls


def test_tiny_notebook_uses_single_auto_read_and_explicit_native_saves():
    path = Path(__file__).resolve().parents[2] / 'notebooks/fastq_tiny_validation.ipynb'
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    cells = [cell for cell in notebook.cells if cell.cell_type == 'code']
    # Saved from one local run (bundled tiny FASTQ + STAR 2.7.11b); no error outputs.
    assert [cell.execution_count for cell in cells] == list(range(1, len(cells) + 1))
    assert all(output.output_type != 'error' for cell in cells for output in cell.outputs)
    code = '\n'.join(cell.source for cell in cells)
    # One call to the one-shot entry, written one argument per line.
    assert code.count('fastq_to_object(\n') == 1
    assert '    **workflow_args,\n' in code and '    run=True,\n' in code
    assert "backend='starsolo'" in code and 'adata = result.adata' in code
    assert 'read_starsolo_velocity' not in code and 'run_starsolo(' not in code
    assert 'output_h5ad=' not in code
    assert 'adata.write_h5ad(output_h5ad)' in code
    assert 'analysis.write_h5ad(final_h5ad)' in code
    assert "measure_stage('fastq_to_object_with_children_and_read')" in code
    assert "measure_stage('read_starsolo')" not in code
    assert "assert 'lognorm' not in adata.layers" in code
