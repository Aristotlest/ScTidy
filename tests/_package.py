"""The sctidy source modules, for tests that scan the package source (AST checks).

Modules live in subpackages (``sctidy/pp/dimensionality.py`` is ``pp.dimensionality``).
A module is private when its name or its subpackage name starts with an underscore.
The vendored sources in ``sctidy/_vendor`` are not scTidy modules and are not listed.
"""
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / 'sctidy'


def is_private(path):
    return any(part.startswith('_') for part in path.relative_to(PACKAGE).with_suffix('').parts)


def source_files(private=True):
    """Sorted paths of the package's ``.py`` files (``__init__.py`` files included)."""
    found = []
    for path in sorted(PACKAGE.rglob('*.py')):
        parts = path.relative_to(PACKAGE).parts
        if parts[0] == '_vendor' or '__pycache__' in parts or (not private and is_private(path)):
            continue
        found.append(path)
    return found


def module_name(path):
    """Dotted module name below ``sctidy``: ``sctidy/pp/dimensionality.py`` -> ``pp.dimensionality``."""
    return '.'.join(path.relative_to(PACKAGE).with_suffix('').parts)


def relpath(path):
    """Path below ``sctidy`` in POSIX form: ``pp/dimensionality.py``."""
    return path.relative_to(PACKAGE).as_posix()
