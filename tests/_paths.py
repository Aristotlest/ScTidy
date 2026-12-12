"""Machine-specific test resources, resolved without hard-coded paths.

Each resource is looked up in this order:

1. an environment variable (below);
2. ``tests/local_paths.toml`` -- git-ignored machine defaults, e.g.::

       rscript = "/opt/conda/envs/sctidy-r/bin/Rscript"
       r_libs = "/opt/conda/envs/sctidy-r/lib/R/library"
       r_scripts_dir = "/data/r_scripts"
       validation_dir = "/data/scTidy-validation"

There is no fallback for the Rscript: R oracles must run on the designated
reference environment, never on whatever Rscript happens to be on ``PATH`` or
next to ``sys.executable``.

A missing resource resolves to a path that does not exist, so the existing
``skipif`` conditions and the Rscript guard in ``conftest.py`` skip the test
instead of failing it.

Environment variables
---------------------
SCTIDY_RSCRIPT
    Rscript of the R reference environment (R 4.6.2 / Seurat 6.0.1 /
    Bioconductor 3.24; versions locked in the environment's lock record). It is
    the single baseline for every R oracle; each R package is matched by the
    one version installed there. When it is not configured it resolves to
    ``MISSING_RSCRIPT`` and the conftest Rscript guard (or a test's own
    ``skipif``) skips the oracle with that path in the reason.
SCTIDY_R_LIBS
    R library of the reference Rscript (passed as ``R_LIBS_USER``; also where
    org.*.eg.db packages are read). Defaults to ``<prefix>/lib/R/library`` of
    the reference Rscript when that directory exists.
SCTIDY_R_SCRIPTS_DIR
    Directory with the original R scripts that oracles source unchanged.
SCTIDY_VALIDATION_DIR
    Directory with pinned validation artefacts (synthetic inputs only).
SCTIDY_LIMMA_REFERENCE_ROOT
    External pylimma 0.3.0 vendoring prototype (``limma_reference_root``);
    only the source-identity checks of tests/stats/test_vendor_limma.py use it.
SCTIDY_NICHENET_SOURCE_DIR
    Directory with the six published NicheNet v2 ``.rds`` files of Zenodo
    record 7074291 (``nichenet_source_dir``); the full-prior conversion and
    rds-reader tests skip when it is absent.

Other optional keys read through :func:`setting`/:func:`directory` by single
tests (e.g. ``cellphonedb_zip``) follow the same rule: ``SCTIDY_<KEY>``.

HARMONY_EVIDENCE_DIR is read directly by tests/integration/test_internal_harmony.py, not
through this module: it holds the sha256-pinned harmonypy 0.0.10 archive.
When it is unset the test falls back to an installed harmonypy 0.0.10 whose
``harmony.py`` matches the pinned wheel RECORD hash, and skips otherwise.
"""
import os
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:     # pragma: no cover - Python < 3.11
    tomllib = None

LOCAL_CONFIG = Path(__file__).with_name('local_paths.toml')
# Named so that the conftest guard's skip reason says what is missing.
MISSING_RSCRIPT = os.path.join(os.sep, 'nonexistent', 'SCTIDY_RSCRIPT-not-configured', 'Rscript')
MISSING_DIR = Path(os.sep, 'nonexistent', 'sctidy-test-resource')


def _local():
    if tomllib is None or not LOCAL_CONFIG.is_file():
        return {}
    with LOCAL_CONFIG.open('rb') as handle:
        return tomllib.load(handle)


_LOCAL = _local()


def setting(env, key=None):
    """Value of ``env`` or of ``key`` in local_paths.toml, else None."""
    value = os.environ.get(env, '').strip()
    if value:
        return value
    value = _LOCAL.get(key or env.lower().removeprefix('sctidy_'))
    return str(value) if value else None


def _rscript():
    # No fallback: oracles must not silently run on another R installation.
    return setting('SCTIDY_RSCRIPT', 'rscript') or MISSING_RSCRIPT


def directory(env, key=None):
    """Configured directory as a Path; a nonexistent Path when unset."""
    value = setting(env, key)
    return Path(value) if value else MISSING_DIR / (key or env.lower())


RSCRIPT = _rscript()


def _r_libs():
    configured = setting('SCTIDY_R_LIBS', 'r_libs')
    if configured:
        return Path(configured)
    guess = Path(RSCRIPT).resolve().parents[1] / 'lib' / 'R' / 'library'
    return guess if guess.is_dir() else MISSING_DIR / 'r_libs'


R_LIBS = _r_libs()
R_SCRIPTS_DIR = directory('SCTIDY_R_SCRIPTS_DIR', 'r_scripts_dir')
VALIDATION_DIR = directory('SCTIDY_VALIDATION_DIR', 'validation_dir')


def r_script(name):
    """Path of an original R script in SCTIDY_R_SCRIPTS_DIR."""
    return R_SCRIPTS_DIR / name


def validation(*parts):
    """Path below SCTIDY_VALIDATION_DIR."""
    return VALIDATION_DIR.joinpath(*parts)


def r_env(base=None):
    """Environment for the reference Rscript, with R_LIBS_USER when configured."""
    env = dict(os.environ if base is None else base)
    if R_LIBS.is_dir():
        env['R_LIBS_USER'] = str(R_LIBS)
    return env
