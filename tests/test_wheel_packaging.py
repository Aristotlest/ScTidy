"""Static packaging guards for the ``sctidy`` package layout.

The test suite imports ``sctidy`` from the source checkout, so packaging
mistakes (a subpackage without ``__init__.py``, a data file not matched by
``package-data``, a module left in the repository root) would otherwise only
surface after installing a wheel.  These checks parse ``pyproject.toml`` and
``setup.py`` and compare them with the files on disk; they do not build, install
or import scientific dependencies.  The actual wheel build + metadata check runs
in CI (``.github/workflows/ci.yml``).

Pure stdlib ``unittest``.
"""
import ast
import fnmatch
from pathlib import Path
import tomllib
import unittest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / 'sctidy'
CONFIG = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))
# Build products that setuptools generates or that are never shipped as data.
GENERATED_SUFFIXES = ('.pyc', '.so', '.pyd')
GENERATED_NAMES = ('annoy_build.json',)   # written by setup.py build_ext beside the extension


def _python_dirs():
    return sorted({path.parent for path in PACKAGE.rglob('*.py') if '__pycache__' not in path.parts})


def _package_name(directory):
    return '.'.join(directory.relative_to(ROOT).parts)


class LayoutTest(unittest.TestCase):
    def test_repository_root_has_no_library_modules(self):
        # Only the Annoy extension build script may stay in the repository root.
        self.assertEqual(sorted(p.name for p in ROOT.glob('*.py')), ['setup.py'])

    def test_every_python_directory_is_a_package(self):
        missing = [str(d.relative_to(ROOT)) for d in _python_dirs() if not (d / '__init__.py').is_file()]
        self.assertEqual(missing, [], 'directories with modules but no __init__.py are dropped by find_packages')

    def test_package_discovery_configuration(self):
        setuptools = CONFIG['tool']['setuptools']
        self.assertNotIn('py-modules', setuptools)
        self.assertNotIn('data-files', setuptools)
        self.assertEqual(setuptools['packages']['find']['include'], ['sctidy*'])

    def test_version_matches_package(self):
        tree = ast.parse((PACKAGE / '__init__.py').read_text(encoding='utf-8'))
        version = next(node.value.value for node in tree.body if isinstance(node, ast.Assign)
                       and any(getattr(t, 'id', None) == '__version__' for t in node.targets))
        self.assertEqual(version, CONFIG['project']['version'])


class DataFilesTest(unittest.TestCase):
    def setUp(self):
        self.package_data = CONFIG['tool']['setuptools']['package-data']

    def test_package_data_keys_are_packages_and_globs_match(self):
        for package, patterns in self.package_data.items():
            directory = ROOT.joinpath(*package.split('.'))
            self.assertTrue((directory / '__init__.py').is_file(), package)
            for pattern in patterns:
                if any(ch in pattern for ch in '*?['):
                    continue  # optional wildcard; coverage is checked below
                self.assertTrue((directory / pattern).is_file(), f'{package}: {pattern}')

    def test_all_non_python_package_files_are_shipped(self):
        uncovered = []
        for path in PACKAGE.rglob('*'):
            if (not path.is_file() or '__pycache__' in path.parts or path.suffix == '.py'
                    or path.name.endswith(GENERATED_SUFFIXES) or path.name in GENERATED_NAMES):
                continue
            covered = False
            for package, patterns in self.package_data.items():
                directory = ROOT.joinpath(*package.split('.'))
                try:
                    relative = path.relative_to(directory).as_posix()
                except ValueError:
                    continue
                # A pattern without '/' applies to files directly in the package.
                if any(fnmatch.fnmatchcase(relative, pattern) and relative.count('/') == pattern.count('/')
                       for pattern in patterns):
                    covered = True
                    break
            if not covered:
                uncovered.append(str(path.relative_to(ROOT)))
        self.assertEqual(sorted(uncovered), [], 'package files not matched by [tool.setuptools.package-data]')


class LicenceMetadataTest(unittest.TestCase):
    def test_licence_expression_and_files(self):
        project = CONFIG['project']
        self.assertEqual(project['license'], 'GPL-3.0-or-later')
        self.assertFalse(any(c.startswith('License ::') for c in project.get('classifiers', [])),
                         'PEP 639: licence classifiers must not accompany a licence expression')
        for pattern in project['license-files']:
            self.assertTrue(list(ROOT.glob(pattern)), f'license-files pattern matches nothing: {pattern}')
        text = (ROOT / 'LICENSE').read_text(encoding='utf-8')
        self.assertIn('GNU GENERAL PUBLIC LICENSE', text)
        self.assertIn('Version 3, 29 June 2007', text)
        self.assertIn('END OF TERMS AND CONDITIONS', text)

    def test_notice_lists_cleanroom_reimplementations(self):
        notice = (ROOT / 'NOTICE.md').read_text(encoding='utf-8')
        for token in ('Clean-room reimplementations', 'qc/ambient_rna.py', '_r/kernel_pls.py',
                      '_r/glmnet_irls.py', 'docs/cleanroom/'):
            self.assertIn(token, notice)
        self.assertNotIn('UNRESOLVED', notice)
        for name in ('soupx', 'kernelpls', 'glmnet'):
            self.assertTrue((ROOT / 'docs' / 'cleanroom' / name / 'PROVENANCE.md').is_file())
        self.assertFalse((ROOT / 'licenses' / 'soupx').exists())


class ExtensionTest(unittest.TestCase):
    def test_annoy_extension_targets_package(self):
        source = (ROOT / 'setup.py').read_text(encoding='utf-8')
        self.assertIn("'sctidy._vendor.scrublet._annoy.annoylib'", source)
        base = PACKAGE / '_vendor' / 'scrublet' / '_annoy'
        for name in ('annoymodule.cc', 'annoylib.h', 'kissrandom.h'):
            self.assertTrue((base / name).is_file(), name)


if __name__ == '__main__':
    unittest.main()
