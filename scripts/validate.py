#!/usr/bin/env python3
"""Repository validation evidence runner; standard-library entry point."""
import argparse
import contextlib
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import traceback
import unittest

ROOT = Path(__file__).resolve().parents[1]
# Minimal .pyp pipeline script used by the CLI check.
BASIC_EXAMPLE = '''\
# Plain functions need no decorator; the initial value is evaluated once.
def add(value, amount):
    return value + amount


def multiply(value, factor):
    return value * factor


def pair(prefix, value):
    return prefix, value


result = (
    3
    >>> add(7)
    >>> multiply(3)
)
keyword = 7 >>> pair("prefix", value=_)
print(f"result: {result}")
print(f'keyword: ("{keyword[0]}", {keyword[1]})')
'''
PACKAGES = ['numpy', 'pandas', 'scipy', 'anndata',
            'IPython', 'scanpy', 'scikit-misc', 'umap-learn', 'igraph', 'pydeseq2',
            'matplotlib', 'nbformat', 'nbclient', 'ipykernel', 'jupyter-client']


def environment():
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    check = subprocess.run([sys.executable, '-m', 'pip', 'check'], capture_output=True,
                           text=True, timeout=120, cwd=ROOT)
    return dict(executable=sys.executable, python=platform.python_version(),
                prefix=sys.prefix, base_prefix=sys.base_prefix, packages=versions,
                pip_check=dict(returncode=check.returncode, stdout=check.stdout, stderr=check.stderr))


class EvidenceResult(unittest.TextTestResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.successes = 0
        self.skip_events = []

    def addSuccess(self, test):
        self.successes += 1
        super().addSuccess(test)

    def addSkip(self, test, reason):
        identifier = test.id()
        level = 'class' if identifier.startswith('setUpClass (') else (
            'module' if identifier.startswith('setUpModule (') else 'method')
        self.skip_events.append(dict(test=identifier, reason=reason, level=level))
        super().addSkip(test, reason)


def project_suite_selected(command, pattern, test_dir):
    return pattern == 'test*.py' and test_dir == (ROOT / 'tests').resolve()


def full_run(command, pattern, test_dir, stages_ok, suite_full):
    return (command == 'all' and project_suite_selected(command, pattern, test_dir)
            and stages_ok and suite_full)


def tests(output, pattern, test_dir, require_no_skips):
    test_dir = test_dir.resolve()
    sys.path.insert(0, str(ROOT))
    # tests/ is a package: discover from the repository root so modules import as tests.<pkg>.test_x.
    top = ROOT if (test_dir / '__init__.py').is_file() and test_dir.is_relative_to(ROOT) else None
    suite = unittest.defaultTestLoader.discover(str(test_dir), pattern=pattern,
                                                top_level_dir=None if top is None else str(top))
    with (output / 'suite.log').open('w') as stream:
        result = unittest.TextTestRunner(stream=stream, verbosity=2,
                                        resultclass=EvidenceResult).run(suite)
    empty_suite = result.testsRun == 0 and not result.skipped
    project_suite = project_suite_selected('tests', pattern, test_dir)
    return dict(ok=result.wasSuccessful() and not empty_suite
                and not (require_no_skips and result.skipped),
                empty_suite=empty_suite, project_suite=project_suite,
                testsRun=result.testsRun, successes=result.successes,
                errors=len(result.errors), fails=len(result.failures),
                expected_failures=len(result.expectedFailures),
                unexpected_successes=len(result.unexpectedSuccesses),
                skips=result.skip_events,
                method_skips=sum(x['level'] == 'method' for x in result.skip_events),
                class_skips=sum(x['level'] == 'class' for x in result.skip_events),
                module_skips=sum(x['level'] == 'module' for x in result.skip_events),
                full=not empty_suite and not result.skipped and result.wasSuccessful())


def cli():
    with tempfile.TemporaryDirectory() as directory:
        script = Path(directory) / 'basic.pyp'
        script.write_text(BASIC_EXAMPLE, encoding='utf-8')
        run = subprocess.run([sys.executable, str(ROOT / 'sctidy' / 'core' / 'pipeline.py'), str(script)],
                             cwd=ROOT, capture_output=True, text=True, timeout=60)
    expected = 'result: 30\nkeyword: ("prefix", 7)\n'
    return dict(ok=run.returncode == 0 and run.stdout == expected,
                returncode=run.returncode, stdout=run.stdout, stderr=run.stderr,
                expected=expected)


def notebooks(output, paths=None):
    import nbformat
    from nbclient import NotebookClient
    from jupyter_client import KernelManager
    from jupyter_client.kernelspec import KernelSpecManager
    records = []
    for path in paths if paths is not None else sorted((ROOT / 'examples').glob('*.ipynb')):
        before = path.read_bytes()
        nb = nbformat.reads(before.decode(), as_version=4)
        if nb.nbformat != 4:
            raise ValueError('Notebook must be nbformat4')
        ids = [cell.get('id') for cell in nb.cells]
        if any(not x for x in ids) or len(ids) != len(set(ids)):
            raise ValueError(f'{path.name}: missing or duplicate cell IDs')
        if any(c.get('outputs') or c.get('execution_count') is not None
               for c in nb.cells if c.cell_type == 'code'):
            raise ValueError(f'{path.name}: source contains execution outputs')
        nbformat.validate(nb)
        with tempfile.TemporaryDirectory(prefix='sctidy-kernel-') as temporary:
            kernel_root = Path(temporary)
            spec = kernel_root / 'sctidy-validation'
            spec.mkdir()
            (spec / 'kernel.json').write_text(json.dumps(dict(
                argv=[sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}'],
                display_name='scTidy validation', language='python')))
            manager = KernelManager(kernel_name='sctidy-validation',
                                    kernel_spec_manager=KernelSpecManager(kernel_dirs=[str(kernel_root)]))
            client = NotebookClient(nb, km=manager, timeout=300, startup_timeout=90,
                                    allow_errors=False, resources={'metadata': {'path': str(ROOT)}})
            try:
                client.execute(cwd=str(ROOT))
            finally:
                try:
                    if manager.has_kernel:
                        manager.shutdown_kernel(now=True)
                finally:
                    manager.cleanup_resources()
            code = [c for c in nb.cells if c.cell_type == 'code']
            if any(c.execution_count is None or any(o.output_type == 'error' for o in c.outputs) for c in code):
                raise RuntimeError(f'{path.name}: not all code cells succeeded')
            nbformat.write(nb, output / (path.stem + '_executed.ipynb'))
        if path.read_bytes() != before:
            raise RuntimeError('source notebook changed')
        records.append(dict(notebook=path.name, code_cells=len(code), ok=True,
                            source_sha256=hashlib.sha256(before).hexdigest()))
    return dict(ok=True, notebooks=records)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['tests', 'notebooks', 'all', 'environment'], default='tests', nargs='?',
                        help='default tests; all executes CLI, suites, all notebooks and environment')
    parser.add_argument('--output-dir', type=Path, help='external evidence directory (otherwise temporary)')
    parser.add_argument('--pattern', default='test*.py', help='unittest filename glob; exact filename selects one suite')
    parser.add_argument('--require-no-skips', action='store_true', help='fail tests on any method/class/module skip')
    parser.add_argument('--test-dir', type=Path, default=ROOT / 'tests',
                        help='external fixture directory for validation-tool testing only')
    args = parser.parse_args(argv)
    temporary = None
    output = args.output_dir
    if output is None:
        temporary = tempfile.TemporaryDirectory(prefix='sctidy-evidence-')
        output = Path(temporary.name)
    output = output.resolve()
    if output == ROOT or ROOT in output.parents:
        parser.error('--output-dir must be outside repository')
    output.mkdir(parents=True, exist_ok=True)
    summary = dict(executable=sys.executable, python=platform.python_version(), stages={})
    stages = ['cli', 'tests', 'notebooks', 'environment'] if args.command == 'all' else [args.command]
    selected_test_dir = args.test_dir.resolve()
    summary['selection'] = dict(pattern=args.pattern, test_dir=str(selected_test_dir),
                                project_suite=project_suite_selected(
                                    args.command, args.pattern, selected_test_dir))
    try:
        os.chdir(ROOT)
        for stage in stages:
            try:
                with (output / (stage + '.log')).open('w') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                    if stage == 'tests':
                        record = tests(output, args.pattern, selected_test_dir, args.require_no_skips)
                    elif stage == 'notebooks':
                        record = notebooks(output)
                    elif stage == 'cli':
                        record = cli()
                    else:
                        record = dict(ok=True, **environment())
                summary['stages'][stage] = record
            except Exception as exc:
                summary['stages'][stage] = dict(ok=False, error=str(exc), traceback=traceback.format_exc())
        summary['ok'] = all(s['ok'] for s in summary['stages'].values())
        summary['full'] = full_run(args.command, args.pattern, selected_test_dir,
                                   summary['ok'], summary['stages'].get('tests', {}).get('full', False))
        text = json.dumps(summary, indent=2)
        (output / 'summary.json').write_text(text + '\n')
        print(text)
        return 0 if summary['ok'] else 1
    finally:
        if temporary is not None:
            temporary.cleanup()


if __name__ == '__main__':
    sys.exit(main())
