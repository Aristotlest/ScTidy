"""Opt-in switches for R oracle tests.

Most R oracle tests run whenever their pinned ``Rscript`` exists (the guard in
``conftest.py`` skips them otherwise).  A few are *opt-in* because they are slow,
need an extra R library, or compare against pinned R outputs kept outside the
repository.  One variable enables all of them:

``SCTIDY_RUN_R_ORACLES=1``
    Run every opt-in R oracle test.  Directory-valued oracles then default to
    the pinned development directories in ``PINNED_ORACLE_DIRS`` when those
    exist (and skip otherwise).

``SCTIDY_SKIP_R_ORACLES=1``
    Wins over everything: no opt-in oracle runs (as in CI).

The older per-test variables keep working as aliases (``SCT_RUN_R_ORACLE``,
``SCT_OPTIONS_R_ORACLE``, ``SCT_RESIDUAL_R_ORACLE``, ``SCTIDY_SOUPX_RLIB`` and the
directory variables ``SCT_PUBLIC_DESIGN_ORACLE``, ``SCT_SAMPLING_ORACLE``,
``SCT_GLMGAMPOI_ORACLE``, ``SCT_1B_REFERENCE_DIR``).  With no variable set the
behaviour is unchanged: opt-in oracles are skipped.
"""
from tests import _paths
import os
from pathlib import Path

RUN_ALL = 'SCTIDY_RUN_R_ORACLES'
SKIP_ALL = 'SCTIDY_SKIP_R_ORACLES'
_TRUE = {'1', 'true', 'yes'}

_VALIDATION = _paths.VALIDATION_DIR
# Pinned R outputs on the development machine (synthetic inputs only).
# SCT fixtures: sctransform 0.4.3 / glmGamPoi 1.26.0 (R 4.6.2), regenerated
# 2026-11-27 with the earlier 0.4.2 / 1.18.0 oracle.R (only the version guard changed).
_SCT126 = _VALIDATION / 'r46-trial' / 'batch2' / 'glmgampoi126'
PINNED_ORACLE_DIRS = {
    'SCT_PUBLIC_DESIGN_ORACLE': _SCT126 / 'public_design',
    'SCT_SAMPLING_ORACLE': _SCT126 / 'sampling',
    'SCT_GLMGAMPOI_ORACLE': _SCT126 / 'design',
    'SCT_1B_REFERENCE_DIR': _SCT126 / 'coxreid',
    # R library holding CRAN SoupX 1.6.2 (soupx_rlib; the R 4.6.2 reference library on the dev machine).
    'SCTIDY_SOUPX_RLIB': Path(_paths.setting('SCTIDY_SOUPX_RLIB', 'soupx_rlib') or _paths.MISSING_DIR),
}


def _flag(name):
    return os.environ.get(name, '').strip().lower() in _TRUE


def skip_all():
    return _flag(SKIP_ALL)


def run_all():
    return _flag(RUN_ALL) and not skip_all()


def opt_in(*aliases):
    """True if opt-in R oracles guarded by ``aliases`` should run."""
    if skip_all():
        return False
    return _flag(RUN_ALL) or any(os.environ.get(a, '').strip() == '1' for a in aliases)


def oracle_dir(alias):
    """Directory for a directory-valued oracle, or ``None`` to skip.

    An explicit ``alias`` value is used as given; otherwise, under
    ``SCTIDY_RUN_R_ORACLES=1``, the pinned default is used if it exists.
    """
    if skip_all():
        return None
    value = os.environ.get(alias)
    if value:
        return value
    if run_all():
        pinned = PINNED_ORACLE_DIRS.get(alias)
        if pinned is not None and pinned.exists():
            return str(pinned)
    return None


def reason(*aliases):
    names = ' or '.join((RUN_ALL,) + aliases)
    return f'opt-in R oracle: set {names}=1' + (f' ({SKIP_ALL}=1 is set)' if skip_all() else '')
