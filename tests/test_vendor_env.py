"""Minimal vendor child environment and post-run log redaction (synthetic tools; read-only real-binary probes)."""
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sctidy._utils import vendor_env as ve
from sctidy.fastq import spatial_fastq as sf
from tests.fastq.test_spatial_fastq import inputs, FAKE_SECRET, PYTHON
from tests.io.test_spatial_io import fixture_10x

STAMP = '2026-11-29 10:00:00 '
SPACE_HELP = ('--id --fastqs --sample --transcriptome --slide --area --image --localcores --localmem '
              '--create-bam --probe-set --cytaimage --slidefile')


def _secret_env(monkeypatch, tmp_path):
    monkeypatch.setenv('SCTIDY_TEST_API_KEY', FAKE_SECRET)
    monkeypatch.setenv('SCTIDY_TEST_UNLISTED', 'synthetic-unlisted')
    monkeypatch.setenv('LC_SCTIDY_TOKEN', 'synthetic-allowlisted-prefix-but-credential')
    monkeypatch.setenv('MRO_SCTIDY_TEST', 'martian-setting')
    monkeypatch.setenv('MRO_SCTIDY_SECRET', 'synthetic-martian-credential')
    monkeypatch.setenv('TMPDIR', str(tmp_path))


def _no_secret_under(root):
    for path in Path(root).rglob('*'):
        if path.is_symlink() or not path.is_file(): continue
        data = path.read_bytes()
        assert FAKE_SECRET.encode() not in data, path
        if path.name.endswith('.tgz'):
            with tarfile.open(path, 'r:gz') as t:
                for m in t:
                    if m.isfile(): assert FAKE_SECRET.encode() not in t.extractfile(m).read(), (path, m.name)


# ---------------------------------------------------------------- helper unit tests

def test_vendor_env_allowlist(monkeypatch, tmp_path):
    _secret_env(monkeypatch, tmp_path)
    monkeypatch.setenv('OMP_NUM_THREADS', '3')
    plain = ve.vendor_env()
    assert set(plain) <= set(ve.BASE_NAMES) | set(ve.THREAD_NAMES) | {k for k in plain if k.startswith('LC_')}
    assert plain['TMPDIR'] == str(tmp_path) and plain['OMP_NUM_THREADS'] == '3'
    assert plain['PATH'] == os.environ['PATH']
    assert not {'SCTIDY_TEST_API_KEY', 'SCTIDY_TEST_UNLISTED', 'LC_SCTIDY_TOKEN', 'MRO_SCTIDY_TEST'} & set(plain)
    martian = ve.vendor_env(martian=True, threads=ve.pinned_threads('1'))
    assert martian['MRO_SCTIDY_TEST'] == 'martian-setting' and 'MRO_SCTIDY_SECRET' not in martian
    assert all(martian[k] == '1' for k in ve.THREAD_NAMES)
    assert not any(ve.CREDENTIAL_NAME.search(k) for k in martian)
    with pytest.raises(ValueError): ve.vendor_env(threads={'PATH': '/x'})


def test_redaction_keeps_lines_mode_and_handles_continuations(tmp_path, monkeypatch):
    monkeypatch.setenv('SCTIDY_TEST_API_KEY', FAKE_SECRET)
    monkeypatch.setenv('SCTIDY_SHORT_TOKEN', 'x1')   # below MIN_SECRET_LENGTH: never matched
    log = tmp_path / 'stereo_log'
    text = (STAMP + '[build  ] Version=SAW-8.3.0\n'
            + STAMP + '[environ] PATH=/opt/bin\n'
            + STAMP + '[environ] BASH_FUNC_m%%=() { first\n second line\n}\n'
            + STAMP + '[environ] EMPTY=\n'
            + STAMP + '[options] --flag=x1 token=' + FAKE_SECRET + ' again ' + FAKE_SECRET + '\n'
            + 'Outputs: x1\n')
    log.write_text(text); log.chmod(0o604)
    rec = ve.redact_environ_log(log)
    lines = log.read_text().split('\n')
    R = ve.REDACTED
    assert lines == [STAMP + '[build  ] Version=SAW-8.3.0', STAMP + '[environ] PATH=' + R,
                     STAMP + '[environ] BASH_FUNC_m%%=' + R, R, R, STAMP + '[environ] EMPTY=' + R,
                     STAMP + '[options] --flag=x1 token=' + R + ' again ' + R, 'Outputs: x1', '']
    assert rec == {'path': str(log), 'exists': True, 'environ_lines': 5, 'secret_value_lines': 1, 'redacted_lines': 6}
    assert (log.stat().st_mode & 0o777) == 0o604 and sorted(p.name for p in tmp_path.iterdir()) == ['stereo_log']
    assert ve.redact_environ_log(log)['redacted_lines'] == 0
    missing = ve.redact_environ_log(tmp_path / 'absent')
    assert missing['exists'] is False and missing['redacted_lines'] == 0 and not (tmp_path / 'absent').exists()
    link = tmp_path / 'link'; link.symlink_to(log)
    with pytest.raises(RuntimeError, match='symlink'): ve.redact_environ_log(link)


def _martian_log(sample):
    lines = ['Martian Runtime - v4.0.14', STAMP + '[cmdline] mrp __' + sample + '.mro ' + sample]
    lines += [STAMP + '[environ] ' + k + '=' + v for k, v in os.environ.items()]
    lines += [STAMP + '[options] --jobmode=local', STAMP + '[runtime] synthetic token ' + FAKE_SECRET]
    return '\n'.join(lines) + '\n'


def _write_mri(run, sample, log_text):
    members = [(sample + '/_log', log_text.encode()), (sample + '/_versions', b'{"martian":"v4.0.14"}'),
               (sample + '/STAGE/fork0/chnk0/_log', (STAMP + '[runtime] stage ok\n').encode())]
    with tarfile.open(run / (sample + '.mri.tgz'), 'w:gz') as t:
        d = tarfile.TarInfo(sample); d.type = tarfile.DIRTYPE; d.mode = 0o755; t.addfile(d)
        for name, data in members:
            info = tarfile.TarInfo(name); info.size = len(data); info.mode = 0o644; info.mtime = 1764400000
            t.addfile(info, io.BytesIO(data))


def test_martian_log_and_archive_redaction(tmp_path, monkeypatch):
    monkeypatch.setenv('SCTIDY_TEST_API_KEY', FAKE_SECRET)
    run = tmp_path / 'S1'; run.mkdir()
    text = _martian_log('S1'); (run / '_log').write_text(text); _write_mri(run, 'S1', text)
    # Multi-line values (e.g. exported bash functions) add continuation lines, which are redacted too.
    n_env = sum(len(v.split('\n')) for v in os.environ.values())
    recs = ve.redact_martian_logs(run, 'S1')
    expected = {'exists': True, 'environ_lines': n_env, 'secret_value_lines': 1, 'redacted_lines': n_env + 1}
    assert recs[0] == {'path': str(run / '_log'), **expected}
    assert recs[1] == {'path': str(run / 'S1.mri.tgz'), **expected, 'members': ['S1/_log']}
    with tarfile.open(run / 'S1.mri.tgz', 'r:gz') as t:
        names = t.getnames(); inner = t.extractfile('S1/_log').read().decode()
        assert t.extractfile('S1/_versions').read() == b'{"martian":"v4.0.14"}'
        assert t.getmember('S1/_log').mode == 0o644 and t.getmember('S1').isdir()
    assert names == ['S1', 'S1/_log', 'S1/_versions', 'S1/STAGE/fork0/chnk0/_log']
    assert inner == (run / '_log').read_text() and len(inner.splitlines()) == len(text.splitlines())
    assert all(x.endswith('=' + ve.REDACTED) for x in inner.splitlines() if ' [environ] ' in x)
    _no_secret_under(tmp_path)
    assert sorted(p.name for p in run.iterdir()) == ['S1.mri.tgz', '_log']
    assert ve.total_redacted(ve.redact_martian_logs(run, 'S1')) == 0
    empty = ve.redact_martian_logs(tmp_path / 'none', 'S1')
    assert [r['exists'] for r in empty] == [False, False] and ve.total_redacted(empty) == 0


# ---------------------------------------------------------------- Space Ranger (synthetic executable)

def martian_spaceranger(root, source, mode='success'):
    tool = root / 'synthetic martian spaceranger'
    tool.write_text(f'''#!{PYTHON} -B
# SYNTHETIC SPACE RANGER STAND-IN WITH MARTIAN-SHAPED LOGS. NOT ALIGNMENT.
import io, json, os, pathlib, shutil, sys, tarfile
args = sys.argv[1:]
if args == ['--version']:
    print('spaceranger 4.1.0'); sys.exit(0)
if args == ['count', '--help']:
    print({SPACE_HELP!r}); sys.exit(0)
print('SYNTHETIC MARTIAN TOOL ONLY')
sample = args[args.index('--id') + 1]
run = pathlib.Path(sample); run.mkdir()
(run / 'child_env_names.json').write_text(json.dumps(sorted(os.environ)))
stamp = {STAMP!r}
lines = ['Martian Runtime - v4.0.14', stamp + '[cmdline] mrp __' + sample + '.mro ' + sample]
lines += [stamp + '[environ] ' + k + '=' + v for k, v in os.environ.items()]
lines += [stamp + '[options] --jobmode=local', stamp + '[runtime] synthetic token ' + {FAKE_SECRET!r}]
text = ('\\n'.join(lines) + '\\n').encode()
(run / '_log').write_bytes(text)
with tarfile.open(run / (sample + '.mri.tgz'), 'w:gz') as t:
    for name, data in ((sample + '/_log', text), (sample + '/_versions', b'{{}}')):
        info = tarfile.TarInfo(name); info.size = len(data); info.mode = 0o644
        t.addfile(info, io.BytesIO(data))
if {mode!r} == 'fail': sys.exit(7)
shutil.copytree({str(source)!r}, run / 'outs')
(run / 'outs' / 'possorted_genome_bam.bam').write_bytes(b'SYNTHETIC BAM, NOT ALIGNMENT')
''')
    tool.chmod(0o755)
    return tool


def _check_martian_run(run, recs=None):
    names = json.loads((run / 'child_env_names.json').read_text())
    allowed = set(ve.BASE_NAMES) | set(ve.THREAD_NAMES)
    assert names and all(n in allowed or n.startswith(('LC_', 'MRO_')) for n in names)
    assert 'MRO_SCTIDY_TEST' in names and 'TMPDIR' in names
    assert not {'SCTIDY_TEST_API_KEY', 'SCTIDY_TEST_UNLISTED', 'LC_SCTIDY_TOKEN', 'MRO_SCTIDY_SECRET'} & set(names)
    lines = (run / '_log').read_text().splitlines()
    env_lines = [x for x in lines if ' [environ] ' in x]
    assert sorted(x.split(' [environ] ', 1)[1].split('=', 1)[0] for x in env_lines) == names
    assert all(x.endswith('=' + ve.REDACTED) for x in env_lines) and len(lines) == len(names) + 4
    if recs is not None:
        expected = {'exists': True, 'environ_lines': len(names), 'secret_value_lines': 1, 'redacted_lines': len(names) + 1}
        assert recs == [{'path': str(run / '_log'), **expected},
                        {'path': str(run / (run.name + '.mri.tgz')), **expected, 'members': [run.name + '/_log']}]
    return names


def test_spaceranger_minimal_env_and_martian_redaction(tmp_path, monkeypatch):
    _secret_env(monkeypatch, tmp_path)
    kw = inputs(tmp_path); source = tmp_path / 'source'; fixture_10x(source)
    kw['spaceranger'] = str(martian_spaceranger(tmp_path, source))
    done = sf.run_visium_workflow(**kw, run=True, positions_file='spatial/tissue_positions.csv', load_images=False)
    assert done['status'] == 'validated'
    _check_martian_run(kw['output_dir'] / 's', done['log_redaction'])
    _no_secret_under(kw['output_dir'])


def test_spaceranger_failure_still_redacts(tmp_path, monkeypatch):
    _secret_env(monkeypatch, tmp_path)
    kw = inputs(tmp_path); source = tmp_path / 'source'; source.mkdir()
    kw['spaceranger'] = str(martian_spaceranger(tmp_path, source, mode='fail'))
    with pytest.raises(RuntimeError, match=r'Space Ranger failed.*redacted in \d+ Martian log lines') as err:
        sf.run_visium_workflow(**kw, run=True, load_images=False)
    names = _check_martian_run(kw['output_dir'] / 's')
    assert f'redacted in {2 * (len(names) + 1)} Martian' in str(err.value) and FAKE_SECRET not in str(err.value)
    _no_secret_under(kw['output_dir'])


# ---------------------------------------------------------------- real-binary smoke (read-only probes)

# Executable lookup: SCTIDY_<NAME>_EXE, then key <name>_exe in tests/local_paths.toml, then PATH.
REAL_PROBES = {
    'saw': ([['--version'], ['count', '-h']], r'SAW\s+v?8\.3'),
    'spaceranger': ([['--version'], ['count', '--help']], r'spaceranger[- ]+\d+\.\d+'),
    'cellranger': ([['--version'], ['count', '--help']], r'cellranger[- ]+\d+\.\d+'),
    'star': ([['--version']], r'\d+\.\d+\.\d+'),
    'samtools': ([['--version']], r'samtools \d+\.\d+'),
}


@pytest.mark.parametrize('name', sorted(REAL_PROBES))
def test_real_binary_probes_with_minimal_env(name):
    """Read-only --version / count --help probes of installed vendor tools under the minimal environment."""
    import re
    from tests import _paths
    exe = _paths.setting(f'SCTIDY_{name.upper()}_EXE', f'{name}_exe') or shutil.which('STAR' if name == 'star' else name)
    if not exe or not (os.path.isfile(exe) and os.access(exe, os.X_OK)): pytest.skip(f'{name} executable not configured')
    probes, pattern = REAL_PROBES[name]
    env = ve.vendor_env(martian=name in ('spaceranger', 'cellranger'),
                        threads=None if name in ('saw', 'spaceranger') else ve.pinned_threads('1'))
    for i, args in enumerate(probes):
        r = subprocess.run([exe, *args], capture_output=True, text=True, shell=False, timeout=180, env=env)
        assert r.returncode == 0, (name, args, r.returncode)
        if i == 0: assert re.search(pattern, r.stdout + r.stderr), name
