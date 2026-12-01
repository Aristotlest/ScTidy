"""Unified upstream contracts; synthetic subprocesses, never vendor alignment."""
import copy
from pathlib import Path
import sys

import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sctidy.fastq_workflow import run_omics_workflow
from sctidy.sc_tidy_object import ScTidyObject
from test_spatial_fastq import inputs, executable, saw_inputs, synthetic_saw, PYTHON
from test_spatial_io import fixture_10x, snapshot


KEYS = {'platform', 'status', 'workflow', 'outputs', 'logs', 'validation',
        'reader_options', 'result'}


def prepare(root, platform):
    if platform == 'stereoseq':
        return saw_inputs(root)
    kw = inputs(root)
    if platform == 'single_cell':
        for name in ('slide', 'area', 'image'):
            kw.pop(name)
    elif platform == 'visium_hd':
        probe = root / 'probe.csv'
        probe.touch()
        kw.update(probe_set=probe, cytaimage=kw['image'], bin_size=8)
    return kw


@pytest.mark.parametrize('platform', ['single_cell', 'visium', 'visium_hd', 'stereoseq'])
def test_dry_run_real_planners_no_writes(tmp_path, platform):
    kw = prepare(tmp_path, platform)
    before = snapshot(tmp_path)
    original = copy.deepcopy(kw)
    output = run_omics_workflow(platform=platform, return_result=True, **kw)
    assert set(output) == KEYS
    assert output['platform'] == platform
    assert output['status'] == 'planned'
    assert output['result'] is None and output['logs'] == [] and output['validation'] == {}
    assert len(output['workflow']['steps']) == 1
    stage = output['workflow']['steps'][0]['stage']
    assert stage == ('cellranger_count' if platform == 'single_cell' else
                     'spaceranger_count' if platform.startswith('visium') else 'saw_count')
    assert not kw['output_dir'].exists()
    assert snapshot(tmp_path) == before and kw == original


def synthetic_cellranger(root, source, mode='success'):
    tool = root / 'synthetic-cellranger'
    tool.write_text(f'''#!{PYTHON} -B
# SYNTHETIC COUNT EXECUTABLE, NOT ALIGNMENT OR CELL RANGER.
import pathlib, shutil, sys
print('SYNTHETIC CELLRANGER')
if {mode!r} == 'fail': sys.exit(7)
args=sys.argv[1:]
assert args[0] == 'count'
sample=args[args.index('--id')+1]
out=pathlib.Path(sample)/'outs'
shutil.copytree({str(source)!r},out)
(out/'possorted_genome_bam.bam').write_bytes(b'SYNTHETIC BAM')
''')
    tool.chmod(0o755)
    return tool


@pytest.mark.parametrize('platform', ['single_cell', 'visium', 'visium_hd', 'stereoseq'])
@pytest.mark.parametrize('return_result', [False, True])
def test_synthetic_subprocess_and_real_import(tmp_path, monkeypatch, platform, return_result):
    total = 6
    if platform == 'stereoseq':
        # Synthetic `saw` stand-in writing SAW 8.3-shaped GEF outputs.
        kw = synthetic_saw(tmp_path)
        kw['bin_size'] = 2
        opts = None
        total = 11
    else:
        kw = prepare(tmp_path, platform)
        source = tmp_path / 'native-fixture'
        matrix = source / 'binned_outputs' / 'square_008um' if platform == 'visium_hd' else source
        fixture_10x(matrix)
        if platform == 'single_cell':
            kw['cellranger'] = str(synthetic_cellranger(tmp_path, source))
            opts = None
        else:
            kw['spaceranger'] = str(executable(tmp_path, source))
            opts = {'positions_file': 'spatial/tissue_positions.csv', 'load_images': False}
    before_options = copy.deepcopy(opts)
    output = run_omics_workflow(platform=platform, run=True, return_result=return_result,
                                reader_options=opts, **kw)
    assert set(output) == KEYS and output['status'] == 'validated'
    assert output['validation']['n_obs'] > 0 and output['validation']['n_vars'] > 0
    assert output['logs'] and all(Path(p).is_file() for p in output['logs'])
    assert all('SYNTHETIC' in Path(p).read_text() for p in output['logs'])
    assert output['outputs']['output_dir'] == str(kw['output_dir'].resolve())
    assert 'result' not in output['workflow'] and opts == before_options
    if return_result:
        obj = output['result']
        assert isinstance(obj, ScTidyObject)
        assert obj.adata.layers['counts'].sum() == total
        observed = obj.adata.X.data if hasattr(obj.adata.X, 'data') else obj.adata.X
        if len(observed):
            observed[0] = 100
        else:
            obj.adata.X[0, 0] = 100
        assert obj.adata.layers['counts'].sum() == total
        if platform != 'single_cell':
            assert obj.adata.obs['platform'].eq(platform).all()
            assert 'spatial' in obj.adata.obsm
    else:
        assert output['result'] is None
    assert not list(tmp_path.rglob('*.h5ad'))


@pytest.mark.parametrize('platform', ['auto', 'spatial', 'unknown', ''])
def test_no_fastq_platform_guess(tmp_path, platform):
    with pytest.raises(ValueError, match='explicitly'):
        run_omics_workflow(platform=platform, sample_id='s', output_dir=tmp_path / 'out', run=True)
    assert not (tmp_path / 'out').exists()


@pytest.mark.parametrize('option', [{'run': 1}, {'return_result': 'yes'},
                                  {'reader_options': []}, {'reader_options': {'bad': 1}},
                                  {'reader_options': {'load_images': 1}}])
def test_invalid_controls_no_writes(tmp_path, option):
    before = snapshot(tmp_path)
    with pytest.raises((ValueError, TypeError)):
        run_omics_workflow(platform='visium', sample_id='s', output_dir=tmp_path / 'out', **option)
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize('platform', ['single_cell', 'visium', 'visium_hd', 'stereoseq'])
def test_unknown_platform_parameters_fail_before_execution(tmp_path, platform):
    kw = prepare(tmp_path, platform)
    before = snapshot(tmp_path)
    with pytest.raises(TypeError):
        run_omics_workflow(platform=platform, run=True, imaginary_parameter='bad', **kw)
    assert snapshot(tmp_path) == before


def test_stereo_outputs_are_validated_gef_and_gem(tmp_path):
    kw = synthetic_saw(tmp_path)
    output = run_omics_workflow(platform='stereoseq', run=True, return_result=True, create_gem=True, **kw)
    assert output['status'] == 'validated' and output['validation']['total_counts'] == 11
    outs = output['outputs']
    assert outs['native_gef'].endswith('SYNTH_A1.tissue.gef') and outs['gem_path'].endswith('SYNTH_A1.tissue.gem.gz')
    assert outs['bam_dir'].endswith('annotated_bam') and Path(outs['run_dir']).is_dir()
    assert output['logs'] == [str(kw['output_dir'].resolve() / 'logs' / 's_saw_count.log')]
    assert output['result'].adata.n_obs == output['validation']['n_obs']


@pytest.mark.parametrize('platform', ['single_cell', 'visium', 'visium_hd', 'stereoseq'])
def test_missing_tools_never_report_success(tmp_path, platform):
    kw = prepare(tmp_path, platform)
    if platform == 'single_cell':
        kw['cellranger'] = str(tmp_path / 'missing')
    elif platform.startswith('visium'):
        kw['spaceranger'] = str(tmp_path / 'missing')
    # Stereo: saw_inputs names an executable that is not on PATH.
    with pytest.raises((FileNotFoundError, ValueError)):
        run_omics_workflow(platform=platform, run=True, **kw)
    assert not kw['output_dir'].exists()


@pytest.mark.parametrize('platform', ['single_cell', 'visium', 'stereoseq'])
def test_failed_subprocess_retains_logs(tmp_path, monkeypatch, platform):
    if platform == 'stereoseq':
        kw = synthetic_saw(tmp_path, mode='fail')
    else:
        kw = prepare(tmp_path, platform)
        source = fixture_10x(tmp_path / 'source')
        if platform == 'single_cell':
            kw['cellranger'] = str(synthetic_cellranger(tmp_path, source, mode='fail'))
        else:
            kw['spaceranger'] = str(executable(tmp_path, source, mode='fail'))
    with pytest.raises(RuntimeError):
        run_omics_workflow(platform=platform, run=True, **kw)
    logs = list(kw['output_dir'].rglob('*.log'))
    assert logs and any('SYNTHETIC' in p.read_text() for p in logs)


def test_zero_exit_invalid_counts_not_success(tmp_path):
    kw = prepare(tmp_path, 'single_cell')
    source = fixture_10x(tmp_path / 'source')
    matrix = source / 'filtered_feature_bc_matrix' / 'matrix.mtx'
    matrix.write_text(matrix.read_text().replace('1 1 1', '1 1 -1'))
    # Corruption must actually change a fixture value.
    assert '-1' in matrix.read_text()
    kw['cellranger'] = str(synthetic_cellranger(tmp_path, source))
    with pytest.raises(RuntimeError, match='output validation failed'):
        run_omics_workflow(platform='single_cell', run=True, **kw)
    assert (kw['output_dir'] / 'logs' / 's_cellranger_count.log').is_file()
