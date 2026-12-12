"""Shared helpers for the scTidy Monocle 2 extensions (not Monocle 2 behaviour)."""
from numbers import Integral, Real

import numpy as np

EXTENSION_NOTE = ('scTidy extension; not part of Monocle 2 and not validated against an R '
                  'oracle. Diagnostics describe this run; they are not proof of a biological '
                  'trajectory.')


def check_int(value, name, low, high=None):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f'{name} must be an integer')
    value = int(value)
    if value < low or (high is not None and value > high):
        bound = f'>= {low}' if high is None else f'in [{low}, {high}]'
        raise ValueError(f'{name} must be {bound}')
    return value


def check_fraction(value, name, *, allow_one=True):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not np.isfinite(value):
        raise ValueError(f'{name} must be a finite number')
    value = float(value)
    if value <= 0 or value > 1 or (not allow_one and value == 1):
        raise ValueError(f'{name} must be in (0, 1{"]" if allow_one else ")"}')
    return value


def check_nonnegative(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not np.isfinite(value) or value < 0:
        raise ValueError(f'{name} must be a finite nonnegative number')
    return float(value)


def check_n_jobs(n_jobs):
    """Worker count; this release runs single-threaded, so only 1 is accepted (docs/DESIGN.md)."""
    from sctidy.core._threads import require_single_thread
    return require_single_thread(n_jobs, 'n_jobs')


def parallel_map(function, items, n_jobs):
    """Ordered map; n_jobs > 1 uses joblib loky processes with one BLAS/OpenMP thread each.

    Kept for a later parallel release; the public functions pass ``check_n_jobs`` (only 1).
    """
    items = list(items)
    if n_jobs == 1 or len(items) < 2:
        return [function(item) for item in items]
    from joblib import Parallel, delayed, parallel_config
    with parallel_config(backend='loky', inner_max_num_threads=1):
        return Parallel(n_jobs=min(n_jobs, len(items)))(delayed(function)(item) for item in items)


def check_trajectory(trajectory, *, need=('cells', 'nodes', 'edges', 'trajectory_graph')):
    if not isinstance(trajectory, dict) or not set(need) <= trajectory.keys():
        raise ValueError('trajectory must be an order_monocle2_cells / fit_monocle2_trajectory / '
                         'run_monocle2_trajectory result')
    cells = trajectory['cells']
    for column in ('Pseudotime', 'State'):
        if column not in cells:
            raise ValueError(f'trajectory cells table lacks {column}')
    return cells
