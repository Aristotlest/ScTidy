"""Synthetic executable tests only: these tools do not perform alignment."""
import copy
import json
from pathlib import Path
import sys
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sctidy.fastq import spatial_fastq as sf
from sctidy.io.spatial_io import read_stereoseq
from tests.io.test_spatial_io import fixture_10x, gef, gem_from_rows, STEREO_ROWS, assert_same_stereo

PYTHON = sys.executable
# Synthetic stand-in for a credential value; never a real secret.
FAKE_SECRET = 'sctidy-fake-secret-value-0451'


def inputs(root):
    fq=root/'fastqs with spaces'; fq.mkdir()
    for lane in (1,2):
        for r in (1,2): (fq/f's_S1_L{lane:03d}_R{r}_001.fastq.gz').touch()
    ref=root/'reference'; ref.mkdir()
    image=root/'image.tif'; image.write_bytes(b'synthetic input placeholder')
    return dict(sample_id='s', fastq_dir=fq, output_dir=root/'output with spaces', transcriptome=ref,
                slide='V10J25-015', area='A1', image=image)


def executable(root, source, mode='success', version='spaceranger-3.1.0'):
    tool=root/'synthetic tool'; tool.write_text(f'''#!{PYTHON} -B
# SYNTHETIC TEST EXECUTABLE, NOT ALIGNMENT.
import sys, pathlib, shutil, json
args=sys.argv[1:]
if args==['--version']:
 print({version!r}); sys.exit(0)
if args==['count','--help']:
 print('--id --fastqs --sample --transcriptome --slide --area --image --localcores --localmem --create-bam --probe-set --cytaimage --slidefile'); sys.exit(0)
pathlib.Path('argv.json').write_text(json.dumps(args))
print('SYNTHETIC TEST TOOL ONLY')
if {mode!r}=='fail': sys.exit(7)
if {mode!r}=='missing': sys.exit(0)
sample=args[args.index('--id')+1]
shutil.copytree({str(source)!r},pathlib.Path(sample)/'outs')
if {mode!r} != 'nobam':
 (pathlib.Path(sample)/'outs/possorted_genome_bam.bam').write_bytes(b'SYNTHETIC BAM, NOT ALIGNMENT')
'''); tool.chmod(0o755)
    return tool


def test_dryrun_pairing_collision(tmp_path):
    kw=inputs(tmp_path); before=sorted(str(x) for x in tmp_path.rglob('*'))
    p=sf.run_visium_workflow(**kw,run=False)
    assert sorted(str(x) for x in tmp_path.rglob('*'))==before
    assert len(sf._fastq(kw['fastq_dir'],'s')[1])==2
    assert sf.execute_visium_workflow(p,platform='visium',run=False)==p
    with pytest.raises(ValueError,match="platform must be 'visium' or 'visium_hd'"): sf.execute_visium_workflow(p,platform='hd',run=False)
    with pytest.raises(ValueError,match="platform='visium_hd' does not match plan assay"): sf.execute_visium_workflow(p,platform='visium_hd',run=True)
    with pytest.raises(ValueError,match="platform='visium_hd' does not match plan assay"): sf.execute_visium_workflow(p,platform='visium_hd',run=False)
    with pytest.raises(ValueError): sf.run_visium_workflow(**kw,run=1)
    with pytest.raises(ValueError): sf.plan_visium_workflow(**kw,n_jobs=True)
    with pytest.raises(TypeError): sf.plan_visium_workflow(**kw,create_bam='true')
    (kw['fastq_dir']/'s_S1_L002_R2_001.fastq.gz').unlink()
    with pytest.raises(ValueError,match='paired'): sf.plan_visium_workflow(**kw)
    (kw['fastq_dir']/'s_S1_L002_R2_001.fastq.gz').touch()
    kw['output_dir'].mkdir()
    with pytest.raises(FileExistsError): sf.plan_visium_workflow(**kw)


@pytest.mark.parametrize('hd',[False,True])
def test_synthetic_success_real_import(tmp_path,hd):
    kw=inputs(tmp_path); source=tmp_path/'source'
    matrix=source/'binned_outputs/square_008um' if hd else source
    fixture_10x(matrix,h5=True); (matrix/'filtered_feature_bc_matrix').mkdir()
    import numpy as np
    from matplotlib.image import imsave
    imsave(matrix/'spatial/tissue_hires_image.png',np.ones((3,4,3)))
    (matrix/'spatial/scalefactors_json.json').write_text('{"tissue_hires_scalef": 0.5}')
    if hd:
        probe=tmp_path/'probe.csv'; probe.touch()
        kw.update(probe_set=probe,cytaimage=kw['image'],bin_size=8)
    tool=executable(tmp_path,source); kw['spaceranger']=str(tool)
    fn=sf.run_visium_hd_workflow if hd else sf.run_visium_workflow
    done=fn(**kw,run=True,matrix_file='filtered_feature_bc_matrix.h5',
            positions_file='spatial/tissue_positions.csv',load_images=True)
    assert done['status']=='validated' and 'result' not in done
    reader=sf.import_visium_hd_result if hd else sf.import_visium_result
    extra={'bin_size':8} if hd else {}
    a=reader(done['outs_dir'],sample_id='s',matrix_file='filtered_feature_bc_matrix.h5',
             positions_file='spatial/tissue_positions.csv',**extra)
    assert a.X.sum()==6 and a.layers['counts'].sum()==6
    argv=json.loads((kw['output_dir']/'argv.json').read_text())
    assert argv[argv.index('--fastqs')+1]==str(kw['fastq_dir'])
    assert argv[argv.index('--create-bam')+1]=='true'
    assert done['create_bam'] is True and Path(done['bam']).is_file()
    assert ('--probe-set' in argv)==hd
    with pytest.raises(FileExistsError): fn(**kw,run=True)


@pytest.mark.parametrize('mode',['fail','missing','invalid'])
def test_failure_retains_log(tmp_path,mode):
    kw=inputs(tmp_path); source=tmp_path/'source'; source.mkdir()
    kw['spaceranger']=str(executable(tmp_path,source,mode))
    with pytest.raises(RuntimeError): sf.run_visium_workflow(**kw,run=True,load_images=False)
    log=kw['output_dir']/'logs/s_spaceranger.log'
    assert log.is_file() and 'SYNTHETIC' in log.read_text()


def test_tamper_version_and_missing_tool(tmp_path):
    kw=inputs(tmp_path); p=sf.plan_visium_workflow(**kw)
    bad=copy.deepcopy(p); bad['steps'][0]['argv']+=['--invented']
    with pytest.raises(ValueError,match='canonical'): sf.execute_visium_workflow(bad,platform='visium',run=True)
    with pytest.raises(FileNotFoundError): sf.execute_visium_workflow(p,platform='visium',run=True)
    assert not kw['output_dir'].exists()
    kw['spaceranger']=str(executable(tmp_path,tmp_path,version='spaceranger-8.0.0'))
    with pytest.raises(RuntimeError,match='3.1'): sf.run_visium_workflow(**kw,run=True)
    assert not kw['output_dir'].exists()


SAW_HELP = '\n'.join(['usage: SAW count', '--id ID', '--sn SN', '--omics OMICS', '--kit-version KIT_VERSION',
    '--sequencing-type SEQUENCING_TYPE', '--chip-mask CHIP_MASK', '--organism ORGANISM', '--tissue TISSUE',
    '--reference REFERENCE', '--fastqs FASTQS', '--uniquely-mapped-only', '--rRNA-remove', '--no-bam',
    '--create-gem', '--skip-cellbin', '--image IMAGE', '--output OUTPUT', '--threads-num THREADS_NUM',
    '--memory MEMORY'])
TISSUE_ROWS = STEREO_ROWS[:-2]


def saw_inputs(root, names=('E1_L01_read_1.fq.gz', 'E1_L01_read_2.fq.gz')):
    data = root / 'data'; data.mkdir(exist_ok=True)
    paths = []
    for name in names:
        p = data / name; p.write_bytes(b'SYNTHETIC FASTQ PLACEHOLDER'); paths.append(p)
    ref = root / 'ref'; (ref / 'STAR').mkdir(parents=True, exist_ok=True); (ref / 'STAR' / 'Genome').write_bytes(b'x')
    mask = root / 'SYNTH_A1.barcodeToPos.h5'; mask.write_bytes(b'SYNTHETIC MASK')
    return dict(sample_id='s', output_dir=root / 'out', saw='sctidy-no-such-saw', chip_sn='SYNTH_A1', chip_mask=mask,
                fastq_r1=paths[::2], fastq_r2=paths[1::2], kit_version='Stereo-seq T FF V1.2',
                sequencing_type='PE100_50+100', organism='mouse', tissue='brain', reference=ref,
                n_jobs=2, memory_gb=70)


def synthetic_saw(root, mode='success', version='SAW 8.3.0', help_text=SAW_HELP):
    """Synthetic `saw` stand-in: writes SAW 8.3-shaped outputs; performs no alignment."""
    src = root / 'src'; src.mkdir()
    gef(src / 'tissue.gef', TISSUE_ROWS); gef(src / 'raw.gef')
    gem_from_rows(src / 'tissue.gem.gz', TISSUE_ROWS); gem_from_rows(src / 'raw.gem.gz')
    gem_from_rows(src / 'bad.gem.gz', TISSUE_ROWS[:-1])
    tool = root / 'bin' / 'saw'; tool.parent.mkdir()
    tool.write_text(f'''#!{PYTHON} -B
# SYNTHETIC SAW 8.3 STAND-IN FOR TESTS. NOT ALIGNMENT.
import json, os, pathlib, shutil, sys
args = sys.argv[1:]
if args == ['--version']:
    print({version!r}); sys.exit(0)
if args == ['count', '-h']:
    print({help_text!r}); sys.exit(0)
assert args[0] == 'count'
opts = dict(a[2:].split('=', 1) if '=' in a else (a[2:], True) for a in args[1:])
print('SYNTHETIC SAW', args)
mode, src = {mode!r}, pathlib.Path({str(src)!r})
run = pathlib.Path(opts['output']) / opts['id']
logs = run / 'pipeline-logs'; logs.mkdir(parents=True)
# SAW 8.3 writes its whole environment as '<timestamp> [environ] NAME=value' lines;
# this stand-in also echoes a fake credential value it obtained elsewhere.
stamp = '2026-11-29 10:00:00 '
lines = [stamp + '[build  ] Version=SAW-8.3.0']
lines += [stamp + '[environ] ' + k + '=' + v for k, v in os.environ.items()]
lines += [stamp + '[options] --job-mode=local', stamp + '[cmdline] synthetic --token=' + {FAKE_SECRET!r},
          'Outputs:', '  stereo_log: synthetic']
(logs / 'stereo_log').write_text('\\n'.join(lines) + '\\n'); (logs / 'stereo_log').chmod(0o640)
(run / 'child_env_names.json').write_text(json.dumps(sorted(os.environ)))
fq = sorted(str(p) for p in pathlib.Path(opts['fastqs']).iterdir())
fq1 = [p for p in fq if p.endswith(('_1.fq.gz', '_R1.fq.gz'))]
fq2 = [p for p in fq if p.endswith(('_2.fq.gz', '_R2.fq.gz'))]
if mode == 'wrongfq': fq2 = fq2[:-1]
lines = ['inputs:', '  SAW_VERSION: ' + ('8.2.0' if mode == 'wrongconfig' else {version.split()[-1]!r}), '  fq1:']
lines += ['  - ' + p for p in fq1] + ['  fq2:'] + ['  - ' + p for p in fq2] + ['  gpu_id: -1', 'outputs:', '  path: x']
(logs / 'config.yaml').write_text('\\n'.join(lines) + '\\n')
if mode == 'fail': sys.exit(7)
feature = run / 'outs' / 'feature_expression'; feature.mkdir(parents=True)
sn = opts['sn']
if mode != 'nogef':
    for kind in ('tissue', 'raw'): shutil.copyfile(src / (kind + '.gef'), feature / f'{{sn}}.{{kind}}.gef')
if 'create-gem' in opts:
    for kind in ('tissue', 'raw'):
        shutil.copyfile(src / ('bad.gem.gz' if mode == 'badgem' and kind == 'tissue' else kind + '.gem.gz'),
                        feature / f'{{sn}}.{{kind}}.gem.gz')
if 'no-bam' not in opts and mode != 'nobam':
    bam = run / 'outs' / 'bam' / 'annotated_bam'; bam.mkdir(parents=True)
    (bam / f'{{sn}}.Aligned.sortedByCoord.out.merge.q10.dedup.target.bam').write_bytes(b'SYNTHETIC')
''')
    tool.chmod(0o755)
    kw = saw_inputs(root); kw['saw'] = str(tool)
    return kw


def test_saw8_plan_contract(tmp_path):
    kw = saw_inputs(tmp_path); p = sf.plan_stereoseq_workflow(**kw)
    out = tmp_path / 'out'; ref = tmp_path / 'ref'
    assert p['steps'][0]['argv'] == [
        'sctidy-no-such-saw', 'count', '--id=s', '--sn=SYNTH_A1', '--omics=transcriptomics',
        '--kit-version=Stereo-seq T FF V1.2', '--sequencing-type=PE100_50+100',
        f"--chip-mask={tmp_path / 'SYNTH_A1.barcodeToPos.h5'}", '--organism=mouse', '--tissue=brain',
        f'--reference={ref}', f"--fastqs={out / 'fastqs'}", f'--output={out}', '--threads-num=2',
        '--memory=70', '--skip-cellbin']
    assert p['steps'][0]['cwd'] == str(out) and p['backend'] == 'saw_8.3_count'
    assert p['staged_fastq_r1'] == [str(out / 'fastqs' / 'E1_L01_read_1.fq.gz')]
    assert p['native_gef'] == str(out / 's' / 'outs' / 'feature_expression' / 'SYNTH_A1.tissue.gef')
    assert p['gem_path'] is None and p['bam_dir'].endswith('outs/bam/annotated_bam')
    assert p['create_bam'] is True and p['resources']['create_bam'] is True and p['resources']['mode'] == 'manual'
    assert not out.exists()
    q = sf.plan_stereoseq_workflow(**kw, no_bam=True, create_gem=True, rrna_remove=True, uniquely_mapped_only=True,
                                   read_matrix='raw', bin_size=50)
    assert q['steps'][0]['argv'][-5:] == ['--rRNA-remove', '--uniquely-mapped-only', '--no-bam', '--create-gem', '--skip-cellbin']
    assert q['gem_path'].endswith('SYNTH_A1.raw.gem.gz') and q['bam_dir'] is None
    assert q['resources']['create_bam'] is False and q['create_bam'] is False
    image = tmp_path / 'img.tif'; image.write_bytes(b'x')
    r = sf.plan_stereoseq_workflow(**kw, image=image, skip_cellbin=False)
    assert r['steps'][0]['argv'][-1] == f'--image={image}' and '--skip-cellbin' not in r['steps'][0]['argv']
    assert sf.run_stereoseq_workflow(**kw, run=False) == p


@pytest.mark.parametrize('change,error,match', [
    (dict(skip_cellbin=False), ValueError, 'image'),
    (dict(chip_sn='OTHER_A1'), ValueError, 'chip mask'),
    (dict(memory_gb=69), ValueError, '70'),
    (dict(memory_gb=None, total_memory_gb=512), ValueError, '70'),
    (dict(read_matrix='cellbin'), ValueError, 'read_matrix'),
    (dict(bin_size=0), ValueError, 'bin_size'),
    (dict(no_bam=1), ValueError, 'no_bam'),
    (dict(sample_id='fastqs'), ValueError, 'reserved'),
    (dict(sample_id='a.b'), ValueError, 'sample_id'),
    (dict(kit_version=None), ValueError, 'kit_version'),
    (dict(sequencing_type='PE100 50'), ValueError, 'sequencing_type'),
    (dict(organism='Mus musculus'), ValueError, 'organism'),
    (dict(n_jobs=0), ValueError, 'n_jobs'),
])
def test_saw8_plan_rejections(tmp_path, change, error, match):
    with pytest.raises(error, match=match): sf.plan_stereoseq_workflow(**{**saw_inputs(tmp_path), **change})


def test_saw8_plan_requires_explicit_inputs_and_safe_paths(tmp_path):
    kw = saw_inputs(tmp_path)
    for key in ('kit_version', 'sequencing_type', 'chip_sn', 'reference', 'saw'):
        with pytest.raises(TypeError): sf.plan_stereoseq_workflow(**{k: v for k, v in kw.items() if k != key})
    with pytest.raises(ValueError, match='shell'): sf.plan_stereoseq_workflow(**{**kw, 'output_dir': tmp_path / 'space path'})
    with pytest.raises(FileNotFoundError): sf.plan_stereoseq_workflow(**{**kw, 'reference': tmp_path / 'data'})
    with pytest.raises(ValueError): sf.plan_stereoseq_workflow(**{**kw, 'chip_mask': tmp_path / 'data' / 'E1_L01_read_1.fq.gz'})
    (tmp_path / 'out').mkdir()
    with pytest.raises(FileExistsError): sf.plan_stereoseq_workflow(**kw)


@pytest.mark.parametrize('names,ok', [
    (('E1_L01_read_1.fq.gz', 'E1_L01_read_2.fq.gz', 'E1_L02_read_1.fq.gz', 'E1_L02_read_2.fq.gz'), True),
    (('V35_L01_R1.fq.gz', 'V35_L01_R2.fq.gz'), True),
    (('E1_L01_read_1.fq.gz', 'E1_L02_read_2.fq.gz'), False),        # stems differ
    (('E1_L01_R1.fq.gz', 'E1_L01_2.fq.gz'), False),                  # _R1 paired with _2
    (('E1_L01_read_2.fq.gz', 'E1_L01_read_1.fq.gz'), False),        # swapped
    (('s_S1_L001_R1_001.fastq.gz', 's_S1_L001_R2_001.fastq.gz'), False),
    (('E1.L01_read_1.fq.gz', 'E1.L01_read_2.fq.gz'), False),        # '.' breaks SAW's split('.')
    (('E1_L01_read_1.fq', 'E1_L01_read_2.fq'), False),
    (('L01_read_1.fq.gz', 'L01_read_2.fq.gz', 'xL01_read_1.fq.gz', 'xL01_read_2.fq.gz'), False),  # substring collision
])
def test_saw8_fastq_naming_and_pairing(tmp_path, names, ok):
    kw = saw_inputs(tmp_path, names)
    if ok:
        p = sf.plan_stereoseq_workflow(**kw)
        assert [Path(x).name for x in p['staged_fastq_r1']] == list(names[::2])
    else:
        with pytest.raises(ValueError): sf.plan_stereoseq_workflow(**kw)


def test_saw8_fastq_lists_explicit(tmp_path):
    kw = saw_inputs(tmp_path)
    with pytest.raises(ValueError): sf.plan_stereoseq_workflow(**{**kw, 'fastq_r2': []})
    with pytest.raises(ValueError): sf.plan_stereoseq_workflow(**{**kw, 'fastq_r1': kw['fastq_r1'] * 2, 'fastq_r2': kw['fastq_r2'] * 2})
    with pytest.raises(ValueError): sf.plan_stereoseq_workflow(**{**kw, 'fastq_r1': str(kw['fastq_r1'][0])})
    with pytest.raises(FileNotFoundError):
        sf.plan_stereoseq_workflow(**{**kw, 'fastq_r1': [tmp_path / 'missing_1.fq.gz']})


@pytest.mark.parametrize('bin_size,read_matrix', [(1, 'tissue'), (2, 'raw')])
def test_saw8_synthetic_execute_validates(tmp_path, monkeypatch, bin_size, read_matrix):
    kw = synthetic_saw(tmp_path)
    monkeypatch.setenv('SCTIDY_TEST_API_KEY', 'synthetic-placeholder')
    plan = sf.plan_stereoseq_workflow(**kw, create_gem=True, bin_size=bin_size, read_matrix=read_matrix)
    done = sf.execute_stereoseq_workflow(plan, run=True, return_result=True)
    a = done['result']
    expected = read_stereoseq(tmp_path / 'src' / f'{read_matrix}.gef', sample_id='s', bin_size=bin_size)
    assert_same_stereo(a, expected)
    assert done['status'] == 'validated' and done['saw_version'] == '8.3.0' and done['steps'][0]['returncode'] == 0
    assert done['verified_output'] == {'n_obs': a.n_obs, 'n_vars': a.n_vars, 'total_counts': int(a.X.sum())}
    out = tmp_path / 'out'
    staged = out / 'fastqs' / 'E1_L01_read_1.fq.gz'
    assert staged.is_symlink() and staged.resolve() == (tmp_path / 'data' / 'E1_L01_read_1.fq.gz').resolve()
    assert sorted(x.name for x in (out / 'fastqs').iterdir()) == ['E1_L01_read_1.fq.gz', 'E1_L01_read_2.fq.gz']
    log = (out / 'logs' / 's_saw_count.log').read_text()
    assert 'SYNTHETIC SAW' in log and '--fastqs=' + str(out / 'fastqs') in log
    env_names = json.loads((out / 's' / 'child_env_names.json').read_text())
    assert 'PATH' in env_names and 'SCTIDY_TEST_API_KEY' not in env_names
    assert 'result' not in plan and not list(tmp_path.rglob('*.h5ad'))
    same = sf.execute_stereoseq_workflow(plan, run=False)
    assert same == plan and type(same).__name__ == 'sctidy_dict'


def test_saw8_no_bam_and_import(tmp_path):
    kw = synthetic_saw(tmp_path)
    done = sf.run_stereoseq_workflow(**kw, no_bam=True, run=True)
    assert done['status'] == 'validated' and 'result' not in done and done['gem_path'] is None
    assert not (tmp_path / 'out' / 's' / 'outs' / 'bam').exists()
    a = sf.import_stereoseq_result(done['native_gef'], sample_id='s', bin_size=2)
    b = sf.import_stereoseq_result(tmp_path / 'src' / 'tissue.gem.gz', sample_id='s', bin_size=2)
    assert_same_stereo(a, b)


@pytest.mark.parametrize('mode,match', [('fail', 'SAW count failed'), ('nogef', 'GEF missing'),
                                        ('badgem', 'GEM and GEF'), ('nobam', 'BAM missing'),
                                        ('wrongfq', 'FASTQ lists'), ('wrongconfig', 'records version')])
def test_saw8_synthetic_failures_keep_outputs(tmp_path, mode, match):
    kw = synthetic_saw(tmp_path, mode)
    with pytest.raises(RuntimeError, match=match): sf.run_stereoseq_workflow(**kw, create_gem=True, run=True)
    assert 'SYNTHETIC SAW' in (tmp_path / 'out' / 'logs' / 's_saw_count.log').read_text()


def _assert_saw_log_redacted(out, record):
    """stereo_log keeps every line; [environ] values and the echoed fake secret are redacted."""
    from sctidy._utils import vendor_env as _vendor_env
    log = out / 's' / 'pipeline-logs' / 'stereo_log'
    names = json.loads((out / 's' / 'child_env_names.json').read_text())
    lines = log.read_text().splitlines()
    environ = [x for x in lines if ' [environ] ' in x]
    assert sorted(x.split(' [environ] ', 1)[1].split('=', 1)[0] for x in environ) == names
    assert all(x.endswith('=' + _vendor_env.REDACTED) for x in environ)
    assert len(lines) == len(names) + 5 and lines[-2:] == ['Outputs:', '  stereo_log: synthetic']
    assert lines[-3].endswith('--token=' + _vendor_env.REDACTED) and lines[-4].endswith('--job-mode=local')
    assert (log.stat().st_mode & 0o777) == 0o640
    assert not [p for p in log.parent.iterdir() if p.name.startswith('.stereo_log.')]
    if record is not None:
        assert record == [{'path': str(log), 'exists': True, 'environ_lines': len(names),
                           'secret_value_lines': 1, 'redacted_lines': len(names) + 1}]
    for path in out.rglob('*'):
        if path.is_file(): assert FAKE_SECRET.encode() not in path.read_bytes(), path


def test_saw8_minimal_env_and_stereo_log_redaction(tmp_path, monkeypatch):
    from sctidy._utils import vendor_env as _vendor_env
    kw = synthetic_saw(tmp_path)
    monkeypatch.setenv('SCTIDY_TEST_API_KEY', FAKE_SECRET)
    monkeypatch.setenv('SCTIDY_TEST_UNLISTED', 'synthetic-unlisted')
    monkeypatch.setenv('LC_SCTIDY_TOKEN', 'synthetic-allowlisted-prefix-but-credential')
    monkeypatch.setenv('MRO_SCTIDY_TEST', 'martian-only')
    monkeypatch.setenv('TMPDIR', str(tmp_path))
    done = sf.run_stereoseq_workflow(**kw, run=True)
    out = tmp_path / 'out'
    names = json.loads((out / 's' / 'child_env_names.json').read_text())
    allowed = set(_vendor_env.BASE_NAMES) | set(_vendor_env.THREAD_NAMES)
    assert names and all(n in allowed or n.startswith('LC_') for n in names)
    assert 'PATH' in names and 'TMPDIR' in names
    assert not {'SCTIDY_TEST_API_KEY', 'SCTIDY_TEST_UNLISTED', 'LC_SCTIDY_TOKEN', 'MRO_SCTIDY_TEST'} & set(names)
    assert not any(_vendor_env.CREDENTIAL_NAME.search(n) for n in names)
    assert done['status'] == 'validated'
    _assert_saw_log_redacted(out, done['log_redaction'])
    # Idempotent: a second pass changes nothing.
    again = _vendor_env.redact_environ_log(out / 's' / 'pipeline-logs' / 'stereo_log')
    assert again['redacted_lines'] == 0 and again['environ_lines'] == len(names)


@pytest.mark.parametrize('mode', ['fail', 'nogef'])
def test_saw8_redaction_also_on_failure(tmp_path, monkeypatch, mode):
    kw = synthetic_saw(tmp_path, mode)
    monkeypatch.setenv('SCTIDY_TEST_API_KEY', FAKE_SECRET)
    with pytest.raises(RuntimeError, match='SAW count failed.*redacted in' if mode == 'fail' else 'GEF missing') as err:
        sf.run_stereoseq_workflow(**kw, run=True)
    assert FAKE_SECRET not in str(err.value)
    out = tmp_path / 'out'
    names = json.loads((out / 's' / 'child_env_names.json').read_text())
    if mode == 'fail': assert f'redacted in {len(names) + 1} stereo_log lines' in str(err.value)
    _assert_saw_log_redacted(out, None)


@pytest.mark.parametrize('version,ok', [('SAW 8.3.0', True), ('SAW 8.3.2', True), ('SAW 8.2.1', False),
                                        ('SAW 8.4.0', False), ('SAW 7.1', False), ('unknown', False)])
def test_saw8_version_gate(tmp_path, version, ok):
    kw = synthetic_saw(tmp_path, version=version)
    if ok:
        assert sf.run_stereoseq_workflow(**kw, run=True)['saw_version'] == version.split()[-1]
    else:
        with pytest.raises(RuntimeError, match='8.3'): sf.run_stereoseq_workflow(**kw, run=True)
        assert not (tmp_path / 'out').exists()


def test_saw8_help_flags_and_tampering(tmp_path, monkeypatch):
    kw = synthetic_saw(tmp_path, help_text=SAW_HELP.replace('--create-gem', ''))
    with pytest.raises(RuntimeError, match='--create-gem'): sf.run_stereoseq_workflow(**kw, create_gem=True, run=True)
    assert not (tmp_path / 'out').exists()
    p = sf.plan_stereoseq_workflow(**kw)
    for edit in (lambda q: q['steps'][0]['argv'].append('--invented'),
                 lambda q: q['resources'].update(memory_gb=500),
                 lambda q: q.update(native_gef='/tmp/other.gef'),
                 lambda q: q.update(staged_fastq_r1=['/tmp/x_1.fq.gz']),
                 lambda q: q.pop('reference')):
        bad = copy.deepcopy(p); edit(bad)
        monkeypatch.setattr(sf.subprocess, 'run', lambda *a, **k: pytest.fail('forged plan executed'))
        with pytest.raises(ValueError, match='canonical'): sf.execute_stereoseq_workflow(bad, run=True)
        monkeypatch.undo()
    with pytest.raises(ValueError, match='SAW 8.3 plan'): sf.execute_stereoseq_workflow({**p, 'backend': 'saw_7.1_q40'}, run=True)
    with pytest.raises(FileNotFoundError):
        sf.execute_stereoseq_workflow(sf.plan_stereoseq_workflow(**{**kw, 'saw': 'sctidy-no-such-saw'}), run=True)
    assert not (tmp_path / 'out').exists()
    with pytest.raises(ValueError, match='return_result'): sf.execute_stereoseq_workflow(p, return_result=1)


@pytest.mark.parametrize('hd',[False,True])
def test_forged_bam_false_rejected(tmp_path,monkeypatch,hd):
    kw=inputs(tmp_path)
    if hd: kw.update(probe_set=kw['image'],cytaimage=kw['image'],bin_size=8)
    planner=sf.plan_visium_hd_workflow if hd else sf.plan_visium_workflow
    p=planner(**kw)
    p['create_bam']=False
    p['steps'][0]['argv'][-1]='false'
    monkeypatch.setattr(sf.subprocess,'run',lambda *a,**k:pytest.fail('forged plan executed'))
    with pytest.raises(ValueError,match='canonical'): sf.execute_visium_workflow(p,platform='visium_hd' if hd else 'visium',run=True)
    assert not kw['output_dir'].exists()


def test_missing_mandatory_space_bam(tmp_path):
    kw=inputs(tmp_path); source=tmp_path/'source'; fixture_10x(source)
    kw['spaceranger']=str(executable(tmp_path,source,mode='nobam'))
    with pytest.raises(RuntimeError,match='BAM output missing'):
        sf.run_visium_workflow(**kw,run=True,load_images=False)
    assert (kw['output_dir']/'logs/s_spaceranger.log').is_file()


def test_spaceranger_refuses_fq(tmp_path):
    kw=inputs(tmp_path)
    (kw['fastq_dir']/'native_read_1.fq.gz').touch()
    with pytest.raises(ValueError,match='unsupported FASTQ'): sf.plan_visium_workflow(**kw)


def test_spaceranger_tolerates_index_reads(tmp_path):
    kw=inputs(tmp_path)
    for lane in (1,2): (kw['fastq_dir']/f's_S1_L{lane:03d}_I1_001.fastq.gz').touch()
    pairs=sf._fastq(kw['fastq_dir'],'s')[1]
    assert len(pairs)==2 and all('_I1_' not in str(p) for pair in pairs for p in pair.values())
    sf.plan_visium_workflow(**kw)


@pytest.mark.parametrize('version,message',[('spaceranger 4.0.0','4.1'),('spaceranger 4.1.0','Space Ranger failed'),('spaceranger-3.1.0','Space Ranger failed')])
def test_spaceranger_version_gate_accepts_41(tmp_path,version,message):
    # Real 4.1.0 prints "spaceranger 4.1.0"; 4.0 stays unvalidated.
    kw=inputs(tmp_path)
    kw['spaceranger']=str(executable(tmp_path,tmp_path,mode='fail',version=version))
    with pytest.raises(RuntimeError,match=message): sf.run_visium_workflow(**kw,run=True,load_images=False)


def test_visium_batch_gives_each_sample_its_own_output_root(tmp_path):
    # Space Ranger refuses an existing output root, so batch samples cannot share output_dir.
    from sctidy.fastq.omics_workflow import run_omics_workflow_batch
    kw=inputs(tmp_path); fq=kw.pop('fastq_dir'); kw.pop('sample_id')
    for sid in ('A','B'):
        for r in (1,2): (fq/f'{sid}_S1_L001_R{r}_001.fastq.gz').touch()
    source=tmp_path/'source'; fixture_10x(source,h5=True); (source/'filtered_feature_bc_matrix').mkdir()
    kw['spaceranger']=str(executable(tmp_path,source))
    out=run_omics_workflow_batch({'A':fq,'B':fq},platform='visium',run=True,**kw,
                                 matrix_file='filtered_feature_bc_matrix.h5',
                                 positions_file='spatial/tissue_positions.csv')
    assert out['status']=='completed' and out['failed']=={}
    paths={sid:Path(p) for sid,p in out['sample_paths'].items()}
    assert paths=={sid:kw['output_dir']/sid/sid/'outs' for sid in ('A','B')}
    assert all(p.is_dir() for p in paths.values())
