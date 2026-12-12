import linecache
from pathlib import Path
import subprocess
import sys
import tempfile
import traceback
import unittest

# Also allow: python -m tests.core.test_pipeline
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sctidy.core.pipeline import compile_pipeline, exec_pipeline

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


class PipelineTests(unittest.TestCase):
    def run_source(self, source, namespace=None):
        return exec_pipeline(source, namespace, 'synthetic.pyp')

    def test_chains_and_aliasing(self):
        ns = self.run_source('''
def add(x, n): return x + n
def keep(x): return x
x = 1
x = x >>> add(2) >>> add(4)
y = 10 >>> add(3)
items = []
same = items >>> keep()
''')
        self.assertEqual((ns['x'], ns['y']), (7, 13))
        self.assertIs(ns['same'], ns['items'])

    def test_order_and_single_evaluation(self):
        ns = self.run_source('''
events = []
def source():
    events.append('source')
    return 3
class Factory:
    @property
    def stage(self):
        events.append('lookup')
        return lambda a, b, *, c: a + b + c
factory = Factory()
def arg(label, value):
    events.append(label)
    return value
result = source() >>> factory.stage(arg('arg', 4), c=arg('keyword', 5))
''')
        self.assertEqual(ns['events'], ['source', 'lookup', 'arg', 'keyword'])
        self.assertEqual(ns['result'], 12)

    def test_keyword_placeholder_and_callable_order(self):
        ns = self.run_source('''
events = []
def mark(tag, value):
    events.append(tag)
    return value
def factory():
    events.append('lookup')
    return lambda x, *, value: (x, value)
result = mark('source', 9) >>> factory()(mark('argument', 2), value=_)
''')
        self.assertEqual(ns['result'], (2, 9))
        self.assertEqual(ns['events'], ['source', 'lookup', 'argument'])

    def test_positional_placeholder_and_none(self):
        ns = self.run_source('''
def pair(a, b): return a, b
result = 8 >>> pair(3, _)
none = None >>> pair('first', _)
''')
        self.assertEqual(ns['result'], (3, 8))
        self.assertEqual(ns['none'], ('first', None))

    def test_exception_stops_downstream(self):
        ns = {'events': []}
        with self.assertRaisesRegex(ValueError, 'stop'):
            self.run_source('''
def fail():
    events.append('fail')
    raise ValueError('stop')
def lookup():
    events.append('lookup')
    return str
fail() >>> lookup()()
''', ns)
        self.assertEqual(ns['events'], ['fail'])

    def test_multiline_return_args_nested_and_unicode(self):
        ns = self.run_source('''
def add(x, n): return x + n
def twice(x): return x * 2
def compute(值):
    return (
        值
        >>> add(2)
        >>> twice()
    )
结果 = compute(3); 另一个 = (2 >>> add((3 >>> twice())))
args = tuple([compute(1), (4 >>> twice())])
嵌套 = ((2 >>> twice()) >>> add(1))
''')
        self.assertEqual((ns['结果'], ns['另一个'], ns['args'], ns['嵌套']),
                         (10, 8, (6, 8), 5))

    def test_nested_pipeline_owns_placeholder(self):
        ns = self.run_source('''
def add(x, n): return x + n
result = 1 >>> add(2 >>> add(3, _))
''')
        self.assertEqual(ns['result'], 6)

    def test_placeholder_lambda_and_comprehension_scopes(self):
        ns = self.run_source('''
def apply(x, fn): return fn(x)
def add(x, seq): return x + sum(seq)
_ = 10
ordinary = _ + 1
result = 2 >>> apply(lambda _: _ + 3)
comp = 1 >>> add([_ for _ in range(3)])
''')
        self.assertEqual((ns['ordinary'], ns['result'], ns['comp']), (11, 5, 4))

    def test_star_arguments_and_module_member(self):
        ns = self.run_source('''
import operator
args = [4]
kwargs = {'base': 16}
a = 3 >>> operator.add(*args)
b = 'ff' >>> int(**kwargs)
''')
        self.assertEqual((ns['a'], ns['b']), (7, 255))

    def test_literal_comments_and_original_operators(self):
        ns = self.run_source('''
a = '>>>'
b = """triple >>>
>>> unchanged"""
# >>> no transform
shift = 64 >> 2
bits = 1 | 2
mixed = (64 >> 2) >>> int() >> 1 | 1
precedence = 1 + 2 >>> int() | 8
''')
        self.assertEqual(ns['a'], '>>>')
        self.assertEqual(ns['b'], 'triple >>>\n>>> unchanged')
        self.assertEqual((ns['shift'], ns['bits'], ns['mixed'], ns['precedence']),
                         (16, 3, 9, 11))

    def test_fstrings_python312(self):
        ns = self.run_source('''
def add(x, n): return x+n
text = f"literal >>> {2 >>> add(3)}"
''')
        self.assertEqual(ns['text'], 'literal >>> 5')

    def test_fstring_debug_rejected_without_text_corruption(self):
        for source in ['x = f"{2 >>> str() = }"',
                       'x = f"{(2 >>> str())=}"']:
            with self.subTest(source=source), self.assertRaisesRegex(SyntaxError, 'debug expression'):
                compile_pipeline(source)
        ns = self.run_source('x = f"{2 = } literal >>>"')
        self.assertEqual(ns['x'], '2 = 2 literal >>>')

    def test_unicode_line_separator_in_string(self):
        ns = self.run_source('text = "a b"\n结果 = 2 >>> str()\n')
        self.assertEqual(ns['text'], 'a b')
        self.assertEqual(ns['结果'], '2')

    def test_parse_error_shows_original_source(self):
        source = '结果 = 2 >>> f(,)'
        with self.assertRaises(SyntaxError) as caught:
            compile_pipeline(source, 'parse_error.pyp')
        self.assertEqual(caught.exception.text, source)

    def test_invalid_stages_and_placeholders(self):
        cases = {
            '1 >>> str': 'function call',
            '1 >>> 2': 'function call',
            '1 >>> f(_, _)': 'only one',
            '1 >>> f(_, x=_)': 'only one',
            '1 >>> f([_])': 'nested _',
            '1 >>> f(g(_))': 'nested _',
            '1 >>> factory(_)()': 'nested _',
            '1 >>> _()': 'nested _',
            '1 >>> f(*_)': 'nested _',
            '1 >>> f(**_)': 'nested _',
            '1 >>> f(lambda x: _)': 'nested _',
            '1 >>> f([x for x in _])': 'nested _',
        }
        for source, message in cases.items():
            with self.subTest(source=source), self.assertRaisesRegex(SyntaxError, message):
                compile_pipeline(source)

    def test_scope_sensitive_rhs_rejected(self):
        cases = [
            '1 >>> f(locals())', '1 >>> f(eval("x"))',
            '1 >>> f(exec("x=1"))', '1 >>> f(vars())',
            '1 >>> f(super())', '1 >>> f(x := 2)',
            'async def f():\n    return 1 >>> g(await h())',
            'def f():\n    return 1 >>> g((yield 2))',
            'def f():\n    return 1 >>> g((yield from []))',
            'class C:\n    x = 1 >>> str()',
        ]
        for source in cases:
            with self.subTest(source=source), self.assertRaises(SyntaxError):
                compile_pipeline(source)

    def test_left_walrus_and_hygiene(self):
        ns = self.run_source('''
_pipeline_value_0 = 20
result = (x := 3) >>> pow(_pipeline_value_0)
''')
        self.assertEqual(ns['x'], 3)
        self.assertEqual(ns['result'], 3 ** 20)

    def test_normalized_unicode_identifier_hygiene(self):
        ns = self.run_source('''
_pipeline_value_０ = 4
result = 2 >>> pow(_pipeline_value_０)
''')
        self.assertEqual(ns['result'], 16)

    def test_async_and_generator_upstream(self):
        ns = self.run_source('''
import asyncio
def add(x, n): return x + n
async def source(): return 4
async def compute():
    return (await source()) >>> add(3)
def generator():
    return (yield 1) >>> add(2)
result = asyncio.run(compute())
gen = generator()
first = next(gen)
try:
    gen.send(5)
except StopIteration as stop:
    final = stop.value
''')
        self.assertEqual((ns['result'], ns['first'], ns['final']), (7, 1, 7))

    def test_parser_boundaries(self):
        for source in ['1 > >> f()', '1 >>>> f()', '>>> print(1)',
                       '1 >>> f() + 2', '1 >>> f() * 2', '1 >>> (f() or g())']:
            with self.subTest(source=source), self.assertRaises(SyntaxError):
                compile_pipeline(source)
        ns = self.run_source('result = (2 >>> str()) + "!"')
        self.assertEqual(ns['result'], '2!')

    def test_traceback_and_linecache(self):
        source = '值 = 1\n结果 = 值 >>> int(base=2)\n'
        try:
            exec_pipeline(source, filename='original_unicode.pyp')
        except TypeError as exc:
            frames = traceback.extract_tb(exc.__traceback__)
            frames = [f for f in frames if f.filename == 'original_unicode.pyp']
            self.assertTrue(frames)
            self.assertTrue(all(f.lineno == 2 for f in frames))
            self.assertEqual(frames[-1].line, source.splitlines()[1])
        else:
            self.fail('expected TypeError')
        self.assertEqual(linecache.getline('original_unicode.pyp', 2), source.splitlines(True)[1])

    def test_syntax_error_unicode_location(self):
        with self.assertRaises(SyntaxError) as caught:
            compile_pipeline('值 = 1; 结果 = 值 >>> missing', 'unicode.pyp')
        self.assertEqual(caught.exception.filename, 'unicode.pyp')
        self.assertEqual(caught.exception.lineno, 1)
        self.assertEqual(caught.exception.offset, 19)
        self.assertIn('>>>', caught.exception.text)

    def test_plain_python_semantics_and_namespace_identity(self):
        source = '''
from __future__ import annotations
class C:
    value = 8 >> 1
    def method(self): return locals()['self'] is self
c = C()
result = (c.method(), C.value | 1, [x*x for x in range(4)])
def f(x: C): return x
'''
        expected, actual = {}, {}
        exec(compile(source, 'plain.py', 'exec'), expected)
        self.assertIs(self.run_source(source, actual), actual)
        self.assertEqual(actual['result'], expected['result'])
        self.assertEqual(actual['f'].__annotations__, expected['f'].__annotations__)
        self.assertIn('__builtins__', actual)

    def test_cli_example(self):
        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory) / 'basic.pyp'
            script.write_text(BASIC_EXAMPLE, encoding='utf-8')
            result = subprocess.run([sys.executable, str(ROOT / 'sctidy' / 'core' / 'pipeline.py'), str(script)],
                                    text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, 'result: 30\nkeyword: ("prefix", 7)\n')

    def test_cli_argv_import_and_exit(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            path = Path(directory)
            (path / 'helper.py').write_text('def add(x, n): return x+n\n', encoding='utf-8')
            script = path / 'script.pyp'
            script.write_text('''
import argparse, sys, __main__, pickle
assert __main__.__dict__ is globals()
def plain_function(): pass
assert pickle.loads(pickle.dumps(plain_function)) is plain_function
from helper import add
parser = argparse.ArgumentParser()
parser.add_argument('n', type=int)
args = parser.parse_args()
print(__name__, __file__ == sys.argv[0], args.n >>> add(2))
raise SystemExit(7)
''', encoding='utf-8')
            result = subprocess.run([sys.executable, str(ROOT / 'sctidy' / 'core' / 'pipeline.py'), str(script), '5'],
                                    cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(result.returncode, 7, result.stderr)
            self.assertEqual(result.stdout, '__main__ True 7\n')

    def test_cli_errors(self):
        for source, expected in [('1 >>> str\n', 'SyntaxError'),
                                 ('1 >>> int(base=2)\n', 'TypeError')]:
            with tempfile.NamedTemporaryFile(mode='w', suffix='.pyp', dir=ROOT,
                                             encoding='utf-8') as stream:
                stream.write(source)
                stream.flush()
                result = subprocess.run([sys.executable, str(ROOT / 'sctidy' / 'core' / 'pipeline.py'), stream.name],
                                        capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(expected, result.stderr)
            self.assertIn(stream.name, result.stderr)
            self.assertIn('line 1', result.stderr)
            self.assertIn(source.strip(), result.stderr)


if __name__ == '__main__':
    unittest.main()
