"""df.peek(): sctidy attaches object_display.peek to pandas DataFrame/Series without eager imports."""
import contextlib
import io
import subprocess
import sys
import unittest
import warnings
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def run(code):
    done = subprocess.run([sys.executable, '-B', '-c', code], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


class PandasPeekMethodTests(unittest.TestCase):
    def test_same_output_as_function(self):
        import sctidy  # noqa: F401  (pandas already imported -> registered at import)
        from sctidy.object_display import peek
        df = pd.DataFrame({'a': [1, 2, 3], 'b': ['x', 'y', None], 'c': pd.Categorical(['u', 'v', 'u'])})
        for args, kwargs in [((), {}), ((2,), {}), ((), {'n': 1, 'width': 40})]:
            method, function = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(method):
                self.assertIsNone(df.peek(*args, **kwargs))
            with contextlib.redirect_stdout(function):
                peek(df, n=args[0] if args else kwargs.get('n', 10), width=kwargs.get('width', 100))
            self.assertEqual(method.getvalue(), function.getvalue())
            self.assertIn('<int>', method.getvalue())
        series = io.StringIO()
        with contextlib.redirect_stdout(series):
            df['b'].peek()
        self.assertIn('<chr>', series.getvalue())
        with self.assertRaises(ValueError):
            df.peek(0)

    def test_registration_order_and_light_root_import(self):
        # pandas loaded before sctidy: available right after import
        self.assertEqual(run('import pandas as pd, sctidy; print(hasattr(pd.DataFrame, "peek"))'), 'True')
        # sctidy first: the root import stays light and registers on first top-level use
        out = run('import sys, sctidy\n'
                  'print("pandas" in sys.modules, "anndata" in sys.modules)\n'
                  'import pandas as pd\n'
                  'sctidy.load_10x_samples\n'
                  'print(hasattr(pd.DataFrame, "peek"), hasattr(pd.Series, "peek"), hasattr(pd.DataFrame, "f_filter"))')
        self.assertEqual(out.splitlines(), ['False False', 'True True True'])
        # ScTidyObject use registers it too
        out = run('import pandas as pd\nfrom sctidy.sc_tidy_object import ScTidyObject\n'
                  'print(hasattr(pd.DataFrame, "peek"))')
        self.assertEqual(out, 'True')

    def test_existing_attribute_not_replaced(self):
        out = run('import warnings\nimport pandas as pd\npd.DataFrame.peek = lambda self: "other"\n'
                  'with warnings.catch_warnings(record=True) as w:\n'
                  '    warnings.simplefilter("always")\n'
                  '    import sctidy\n'
                  'print(pd.DataFrame().peek(), any("already has a peek" in str(x.message) for x in w))')
        self.assertEqual(out, 'other True')

    def test_existing_f_verb_not_replaced(self):
        out = run('import warnings\nimport pandas as pd\npd.DataFrame.f_filter = lambda self, *a: "other"\n'
                  'with warnings.catch_warnings(record=True) as w:\n'
                  '    warnings.simplefilter("always")\n'
                  '    import sctidy\n'
                  'df = pd.DataFrame({"a": [1, 2]})\n'
                  'print(df.f_filter("a > 1"), len(df.f_arrange("a")),\n'
                  '      any("already has f_filter" in str(x.message) for x in w))')
        self.assertEqual(out, 'other 2 True')


if __name__ == '__main__':
    unittest.main()
