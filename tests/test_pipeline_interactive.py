import ast
import contextlib
import importlib.util
import io
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sctidy.core import pipeline_interactive as pi
if importlib.util.find_spec('IPython') is not None:
    from IPython.core.interactiveshell import InteractiveShell
else:
    InteractiveShell = None


class OtherTransform(ast.NodeTransformer):
    pass


@unittest.skipIf(InteractiveShell is None, 'IPython is not installed')
class InteractivePipelineTests(unittest.TestCase):
    def setUp(self):
        self.shell = InteractiveShell()
        pi.enable_pipeline(self.shell)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.shell.run_cell('def add(x, y=0): return x + y', store_history=False)

    def tearDown(self):
        pi.disable_pipeline(self.shell)
        self.shell.cleanup()

    def run_cell(self, source):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return self.shell.run_cell(source, store_history=False)

    def execute(self, source):
        result = self.run_cell(source)
        self.assertTrue(result.success, (result.error_before_exec, result.error_in_exec))
        return result

    def test_assignment_last_expression_multiline_function_and_unicode(self):
        self.execute('result = (\n    3\n    >>> add(4)\n    >>> add(2)\n)')
        self.assertEqual(self.shell.user_ns['result'], 9)
        self.execute('def f(值):\n    return (\n        值\n        >>> add(1)\n    )\n')
        self.assertEqual(self.execute('f(8) >>> add(2)').result, 11)

    def test_placeholder_order_short_circuit_and_original_tokens(self):
        self.execute("events = []\ndef source():\n    events.append('source'); return 5\ndef factory():\n    events.append('lookup'); return lambda a,b: a+b\n")
        self.execute('value = source() >>> factory()(_, 2)')
        self.assertEqual(self.shell.user_ns['events'], ['source', 'lookup'])
        self.execute('skip = False and (1 >>> missing())\nshift = 32 >> 2\ntext = ">>>"\n# >>> comment')
        self.assertEqual((self.shell.user_ns['skip'], self.shell.user_ns['shift'], self.shell.user_ns['text']), (False, 8, '>>>'))

    def test_errors_original_source_and_recovery(self):
        result = self.run_cell('result = 1 >>> add(_, _)')
        self.assertFalse(result.success)
        self.assertTrue(pi.pipeline_enabled(self.shell))
        self.execute('value_after_error = 3 >>> add(2)')
        bad = self.run_cell('result = 1 >>> add(,)')
        self.assertIsNotNone(bad.error_before_exec)
        self.assertIn('>>>', bad.error_before_exec.text)

    def test_hooks_magic_and_idempotence(self):
        other = OtherTransform()
        self.shell.ast_transformers.append(other)
        pi.enable_pipeline(self.shell)
        self.execute('%precision 4\nvalue = 3 >>> add(1)')
        self.assertEqual(self.shell.user_ns['value'], 4)
        pi.disable_pipeline(self.shell)
        self.assertIn(other, self.shell.ast_transformers)
        self.assertFalse(pi.pipeline_enabled(self.shell))

    def test_complete_and_top_level_await_and_future(self):
        self.execute('import asyncio\nasync def get_value(): return 6')
        self.assertEqual(self.shell.check_complete('value = 2 >>> add(3)')[0], 'complete')
        self.assertEqual(self.shell.check_complete('value = (\n  2 >>> add(3)')[0], 'incomplete')
        self.assertEqual(self.shell.check_complete('value = (\n  2 >>> add(3)\n)')[0], 'complete')
        self.execute('await get_value()')
        self.execute('from __future__ import annotations\ndef annotated(x: MissingType): pass')
        self.assertEqual(str(self.shell.user_ns['annotated'].__annotations__['x']), 'MissingType')

    def test_python_prompt_guard_keeps_ipython_prompt_transform(self):
        state = getattr(self.shell, pi._STATE)
        self.assertTrue(state['guards'])
        originals = [original for original, _ in state['guards']]
        self.assertTrue(all(pi._prompt_stripper(item) for item in originals))
        # The other real PromptStripper handles In[...] and must remain installed.
        other_prompts = [item for item in self.shell.input_transformer_manager.cleanup_transforms
                         if type(item).__name__ == 'PromptStripper']
        self.assertTrue(other_prompts)
        self.assertTrue(all(not pi._prompt_stripper(item) for item in other_prompts))
        self.execute('In [1]: plain_prompt_result = 7')
        self.assertEqual(self.shell.user_ns['plain_prompt_result'], 7)
        self.execute('text = """\n>>> text must remain\n"""')
        self.assertEqual(self.shell.user_ns['text'], '\n>>> text must remain\n')

    def test_import_without_shell(self):
        self.assertFalse(pi.pipeline_enabled(None))

    def test_absolute_path_reload_state_recognition(self):
        spec = importlib.util.spec_from_file_location('_pipeline_interactive_reload_test', ROOT / 'sctidy' / 'core' / 'pipeline_interactive.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.enable_pipeline(self.shell)
        self.assertTrue(pi.pipeline_enabled(self.shell))
        module.disable_pipeline(self.shell)

    def test_cleanup_append_disable_preserves_identity_order_and_third_party(self):
        pi.disable_pipeline(self.shell)
        manager = self.shell.input_transformer_manager
        cleanup = manager.cleanup_transforms
        originals = list(cleanup)
        pi.enable_pipeline(self.shell)
        self.assertIs(manager.cleanup_transforms, cleanup)
        other = lambda lines: lines
        cleanup.append(other)
        pi.disable_pipeline(self.shell)
        self.assertIs(manager.cleanup_transforms, cleanup)
        self.assertEqual(cleanup, originals + [other])
        self.execute('plain_after_disable = 32 >> 2')
        self.assertFalse(self.run_cell('3 >>> add(7)').success)

    def test_cleanup_copy_disable_preserves_replacement_and_order(self):
        manager = self.shell.input_transformer_manager
        state = getattr(self.shell, pi._STATE)
        guards = dict((guarded, original) for original, guarded in state['guards'])
        self.assertTrue(guards, 'real IPython doctest guard must be exercised')
        before = lambda lines: lines
        after = lambda lines: lines
        copied = [before, *manager.cleanup_transforms, after]
        manager.cleanup_transforms = copied
        self.assertTrue(pi.pipeline_enabled(self.shell))
        expected = [guards.get(item, item) for item in copied]
        pi.disable_pipeline(self.shell)
        self.assertIs(manager.cleanup_transforms, copied)
        self.assertEqual(copied, expected)

    def test_retained_and_third_party_wrapped_hooks_delegate_after_disable(self):
        state = getattr(self.shell, pi._STATE)
        manager = self.shell.input_transformer_manager
        original_guard, guarded = state['guards'][0]
        lines = ['3\n', '>>> add(7)\n']
        self.assertIs(guarded(lines), lines)
        ast_wrapper, check_wrapper = state['ast_wrapper'], state['check_wrapper']
        def other_ast(*args, **kwargs):
            return ast_wrapper(*args, **kwargs)
        def other_check(cell):
            return check_wrapper(cell)
        def other_cleanup(lines):
            return guarded(lines)
        self.shell.compile.ast_parse = other_ast
        manager.check_complete = other_check
        manager.cleanup_transforms = [other_cleanup if item is guarded else item
                                      for item in manager.cleanup_transforms]
        copied = manager.cleanup_transforms
        self.assertFalse(pi.pipeline_enabled(self.shell))
        pi.disable_pipeline(self.shell)
        self.assertIs(self.shell.compile.ast_parse, other_ast)
        self.assertIs(manager.check_complete, other_check)
        self.assertIs(manager.cleanup_transforms, copied)
        self.assertIn(other_cleanup, copied)
        self.assertEqual(guarded(lines), original_guard(lines))
        self.assertEqual(other_cleanup(lines), original_guard(lines))
        for parse in (ast_wrapper, other_ast):
            with self.assertRaises(SyntaxError):
                parse('3 >>> add(7)')
            self.assertEqual(ast.dump(parse('32 >> 2')),
                             ast.dump(state['ast_parse']('32 >> 2')))
        for check in (check_wrapper, other_check):
            self.assertEqual(check('3 >>> add(7)'), state['check']('3 >>> add(7)'))
        self.assertFalse(self.run_cell('3 >>> add(7)').success)
        self.execute('plain_after_wrapped_disable = 32 >> 2')

    def test_enabled_detects_required_hook_replacements(self):
        state = getattr(self.shell, pi._STATE)
        manager = self.shell.input_transformer_manager
        manager.check_complete = state['check']
        self.assertFalse(pi.pipeline_enabled(self.shell))
        manager.check_complete = state['check_wrapper']
        self.assertTrue(pi.pipeline_enabled(self.shell))
        original, guarded = state['guards'][0]
        index = manager.cleanup_transforms.index(guarded)
        manager.cleanup_transforms[index] = original
        self.assertFalse(pi.pipeline_enabled(self.shell))
        manager.cleanup_transforms[index] = guarded
        manager.cleanup_transforms.append(original)
        self.assertFalse(pi.pipeline_enabled(self.shell))
        manager.cleanup_transforms.pop()
        self.assertTrue(pi.pipeline_enabled(self.shell))
        self.shell.compile.ast_parse = state['ast_parse']
        self.assertFalse(pi.pipeline_enabled(self.shell))

    def test_unicode_separator_source_runs_without_string_corruption(self):
        # Native IPython check_complete has its own splitlines limitation;
        # run_cell compilation and our probe must still preserve the source.
        self.execute('text = "a\u2028b"\nresult = 3 >>> add(7)')
        self.assertEqual(self.shell.user_ns['text'], 'a\u2028b')
        self.assertEqual(self.shell.user_ns['result'], 10)


class AdapterStandaloneTests(unittest.TestCase):
    def test_probe_unicode_offsets_only_changes_third_pipeline_character(self):
        source = 'text = "a\u2028b"\nresult = 3 >>> add(7)'
        expected = 'text = "a\u2028b"\nresult = 3 >>  add(7)'
        self.assertEqual(pi._probe_source(source), expected)
        self.assertEqual([i for i, (a, b) in enumerate(zip(source, expected)) if a != b],
                         [source.index('>>>') + 2])
        source = 'text = "a\u2029b\x85c"\nresult = (3 >>> add(7)) >>> add(1)'
        self.assertEqual(pi._probe_source(source), source.replace('>>>', '>> '))
        self.assertEqual(pi._probe_source('text = ">>>" # >>>\n'), 'text = ">>>" # >>>\n')

    def test_load_compiler_ignores_unrelated_modules_without_file(self):
        for filename in ('missing', None):
            with self.subTest(filename=filename):
                unrelated = types.ModuleType('sctidy.core.pipeline')
                if filename is None:
                    unrelated.__file__ = None
                with patch.dict(sys.modules, {'sctidy.core.pipeline': unrelated}):
                    compiler = pi._load_compiler()
                    self.assertEqual(Path(compiler.__file__).resolve(), ROOT / 'sctidy' / 'core' / 'pipeline.py')
                    self.assertEqual(compiler.exec_pipeline('result = 2 >>> str()')['result'], '2')


if __name__ == '__main__':
    unittest.main()
