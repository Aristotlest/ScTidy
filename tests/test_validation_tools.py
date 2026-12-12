"""Fast external fixtures exercise runner behavior without recursive discovery."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tests import _package

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / 'scripts/validate.py'


class ValidationToolsTests(unittest.TestCase):
    def invoke(self, source, *flags):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            suite = root / 'fixtures'
            suite.mkdir()
            (suite / 'test_fixture.py').write_text(source)
            output = root / 'evidence'
            run = subprocess.run([sys.executable, str(RUNNER), 'tests', '--test-dir', str(suite),
                                  '--output-dir', str(output), *flags], cwd=root,
                                 capture_output=True, text=True, timeout=45)
            report = json.loads((output / 'summary.json').read_text())
            return run, report

    def test_help_from_arbitrary_cwd(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = subprocess.run([sys.executable, str(RUNNER), '--help'], cwd=tmp,
                                 capture_output=True, text=True, timeout=30)
        self.assertEqual(run.returncode, 0)
        self.assertIn('--require-no-skips', run.stdout)
        self.assertIn('notebooks', run.stdout)

    def test_real_failure_returns_nonzero(self):
        run, report = self.invoke('import unittest\nclass Broken(unittest.TestCase):\n def test_failure(self): self.fail("actual failure")\n')
        self.assertEqual(run.returncode, 1)
        stage = report['stages']['tests']
        self.assertEqual((stage['testsRun'], stage['fails'], stage['successes']), (1, 1, 0))
        self.assertFalse(report['ok'])

    def test_success_from_external_cwd_and_pattern(self):
        run, report = self.invoke('import unittest\nclass Good(unittest.TestCase):\n def test_ok(self): self.assertTrue(True)\n', '--pattern', 'test_fixture.py')
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(report['stages']['tests']['successes'], 1)
        self.assertEqual(report['executable'], sys.executable)
        self.assertFalse(report['full'])

    def test_empty_suite_fails_and_relative_test_dir_resolves_before_chdir(self):
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            empty = cwd / 'empty'
            empty.mkdir()
            output = cwd / 'empty-evidence'
            run = subprocess.run([sys.executable, str(RUNNER), 'tests', '--test-dir', 'empty',
                                  '--output-dir', str(output)], cwd=cwd,
                                 capture_output=True, text=True, timeout=45)
            report = json.loads((output / 'summary.json').read_text())
            self.assertEqual(run.returncode, 1)
            self.assertEqual(report['stages']['tests']['testsRun'], 0)
            self.assertTrue(report['stages']['tests']['empty_suite'])
            self.assertFalse(report['stages']['tests']['full'])

            skipped = cwd / 'class-skip'
            skipped.mkdir()
            (skipped / 'test_skip.py').write_text(
                'import unittest\nclass Missing(unittest.TestCase):\n'
                ' @classmethod\n def setUpClass(cls): raise unittest.SkipTest("no capability")\n'
                ' def test_unrun(self): pass\n')
            skip_output = cwd / 'skip-evidence'
            run = subprocess.run([sys.executable, str(RUNNER), 'tests', '--test-dir', str(skipped),
                                  '--output-dir', str(skip_output)], cwd=cwd,
                                 capture_output=True, text=True, timeout=45)
            skip_report = json.loads((skip_output / 'summary.json').read_text())
            stage = skip_report['stages']['tests']
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(stage['testsRun'], 0)
            self.assertEqual(stage['class_skips'], 1)
            self.assertFalse(stage['empty_suite'])
            self.assertFalse(stage['full'])

            suite = cwd / 'relative-suite'
            suite.mkdir()
            (suite / 'test_relative.py').write_text(
                'import unittest\nclass Relative(unittest.TestCase):\n def test_ok(self): pass\n')
            output = cwd / 'relative-evidence'
            run = subprocess.run([sys.executable, str(RUNNER), 'tests', '--test-dir', 'relative-suite',
                                  '--output-dir', str(output)], cwd=cwd,
                                 capture_output=True, text=True, timeout=45)
            report = json.loads((output / 'summary.json').read_text())
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(report['stages']['tests']['successes'], 1)
            self.assertEqual(report['selection']['test_dir'], str(suite.resolve()))

    def test_partial_selection_never_claims_full_project_suite(self):
        spec = importlib.util.spec_from_file_location('validation_runner', RUNNER)
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        self.assertFalse(runner.project_suite_selected(
            'all', 'test_end_to_end.py', (ROOT / 'tests').resolve()))
        with tempfile.TemporaryDirectory() as tmp:
            self.assertFalse(runner.project_suite_selected('all', 'test*.py', Path(tmp).resolve()))
        project = (ROOT / 'tests').resolve()
        self.assertTrue(runner.project_suite_selected('all', 'test*.py', project))
        self.assertFalse(runner.full_run('all', 'test_end_to_end.py', project, True, True))
        self.assertFalse(runner.full_run('all', 'test*.py', Path('/fixture'), True, True))
        self.assertTrue(runner.full_run('all', 'test*.py', project, True, True))

    def test_method_and_setupclass_skip_accounting(self):
        source = '''import unittest
class Good(unittest.TestCase):
 def test_ok(self): pass
 @unittest.skip('missing method capability')
 def test_skip(self): pass
class Missing(unittest.TestCase):
 @classmethod
 def setUpClass(cls): raise unittest.SkipTest('missing class capability')
 def test_unenumerated(self): pass
'''
        run, report = self.invoke(source)
        stage = report['stages']['tests']
        self.assertEqual(run.returncode, 0)
        self.assertEqual((stage['testsRun'], stage['successes'], stage['method_skips'], stage['class_skips']), (2, 1, 1, 1))
        self.assertFalse(stage['full'])
        run, _ = self.invoke(source, '--require-no-skips')
        self.assertEqual(run.returncode, 1)

    def test_notebook_fixture_execution_no_source_write(self):
        try:
            import nbformat
            import nbclient
            import ipykernel
        except ImportError as exc:
            self.skipTest(str(exc))
        spec = importlib.util.spec_from_file_location('validation_fixture_runner', RUNNER)
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'fixture.ipynb'
            output = root / 'output'
            output.mkdir()
            notebook = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(
                "import sys\nfrom pathlib import Path\nassert sys.executable == " + repr(sys.executable) +
                "\nassert Path.cwd() == Path(" + repr(str(ROOT)) + ")\nprint('executed')")])
            nbformat.write(notebook, source)
            before = source.read_bytes()
            report = runner.notebooks(output, [source])
            self.assertTrue(report['ok'])
            self.assertEqual(source.read_bytes(), before)
            executed = nbformat.read(output / 'fixture_executed.ipynb', as_version=4)
            self.assertEqual(executed.cells[0].execution_count, 1)
            self.assertIn('executed', executed.cells[0].outputs[0].text)
            notebook.cells[0].source = "raise RuntimeError('real notebook failure')"
            nbformat.write(notebook, source)
            before = source.read_bytes()
            with self.assertRaises(Exception):
                runner.notebooks(output, [source])
            self.assertEqual(source.read_bytes(), before)

    def test_inventory_lists_real_source_modules_only(self):
        spec = importlib.util.spec_from_file_location('inventory', ROOT / 'scripts/source_inventory.py')
        inventory = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(inventory)
        discovered = inventory.inventory()
        source_modules = {_package.module_name(p) for p in _package.source_files() if p.name != '__init__.py'}
        self.assertEqual(set(discovered), source_modules)
        self.assertNotIn('public_api', discovered)
        manifest = json.loads((ROOT / 'docs/api_manifest.json').read_text())
        self.assertEqual(manifest, discovered)

    def test_manifest_matches_ast_and_inspected_signatures(self):
        spec = importlib.util.spec_from_file_location('inventory', ROOT / 'scripts/source_inventory.py')
        inventory = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(inventory)
        manifest = json.loads((ROOT / 'docs/api_manifest.json').read_text())
        self.assertEqual(inventory.inventory(), manifest)
        import ast
        import inspect
        source_modules = {_package.module_name(p) for p in _package.source_files() if p.name != '__init__.py'}
        for module_name, info in manifest.items():
            module = importlib.import_module('sctidy.' + module_name)
            for name, parameters in info['public'].items():
                if isinstance(parameters, str):
                    expected = ast.parse('def f(' + parameters + '): pass').body[0].args
                    actual = inspect.signature(getattr(module, name))
                    expected_names = [x.arg for x in expected.posonlyargs + expected.args]
                    if expected.vararg:
                        expected_names.append(expected.vararg.arg)
                    expected_names.extend(x.arg for x in expected.kwonlyargs)
                    if expected.kwarg:
                        expected_names.append(expected.kwarg.arg)
                    self.assertEqual(list(actual.parameters), expected_names)
                    defaults = [None] * (len(expected.args) - len(expected.defaults)) + expected.defaults
                    for argument, default in zip(expected.args, defaults):
                        if default is None:
                            continue
                        try:
                            expected_value = ast.literal_eval(default)
                        except (ValueError, SyntaxError):
                            # Call/BinOp/Attribute defaults (for example np.inf or
                            # 1024 ** 3) are not literal-evaluable here; manifest
                            # equality above still checks their source spelling.
                            continue
                        self.assertEqual(actual.parameters[argument.arg].default, expected_value)
                    for argument, default in zip(expected.kwonlyargs, expected.kw_defaults):
                        if default is None:
                            continue
                        try:
                            expected_value = ast.literal_eval(default)
                        except (ValueError, SyntaxError):
                            continue
                        self.assertEqual(actual.parameters[argument.arg].default, expected_value)
    def test_representative_actual_error_matrix(self):
        from sctidy.core.pipeline import compile_pipeline
        from sctidy.core.pipeline_interactive import enable_pipeline
        with self.assertRaises(TypeError): compile_pipeline(1)
        with self.assertRaises(SyntaxError): compile_pipeline('1 >>> 2')
        with self.assertRaises(RuntimeError): enable_pipeline(object())
        from sctidy.core.single_cell import get_metadata, get_expression
        import anndata as ad
        import numpy as np
        with self.assertRaises(TypeError): get_metadata(object())
        a = ad.AnnData(np.ones((3, 3)))
        with self.assertRaises(ValueError): get_expression(a, source='guessed')
        with self.assertRaises(ValueError): get_expression(a, source='layer:absent')
