"""Small argument checks shared verbatim by several modules (core layer).

Each helper keeps the exact body, error type and message of the module copies it
replaced; those modules import it under their old private name. A copy that returned
nothing is merged with a helper that returns the checked value when no caller uses the
result. Checks that differ otherwise (accepted types, exception class, message) are kept
local on purpose and are not merged here.
"""
import numbers
import warnings

import numpy as np
import pandas as pd

from sctidy._utils.paths import SKIP_PACKAGE_FRAMES


def _python_bool(value, name):
    if type(value) is not bool:
        raise TypeError(f'{name} must be Python bool')
    return value


def _positive_integral(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral) or value < 1:
        raise ValueError(f'{name} must be a positive integer')
    return int(value)


def _positive_python_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")


def _integral_at_least(value, name, low=1):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral) or value < low:
        raise ValueError(f'{name} must be an integer >= {low}')
    return int(value)


def _r_logical_flag(value, name):
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f'`{name}` must be TRUE or FALSE.')
    return bool(value)


def _bool_flag(value, name):
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f'{name} must be bool')
    return bool(value)


def _whole_number(value):
    """R ``is.numeric && finite && value == floor(value)`` (logicals rejected)."""
    return (isinstance(value, numbers.Real) and not isinstance(value, (bool, np.bool_))
            and np.isfinite(value) and float(value) == np.floor(value))


def _source_spec(source):
    if not isinstance(source, str) or not (source in ('X', 'raw') or source.startswith('layer:')):
        raise ValueError("source must be 'X', an existing 'layer:<key>', or 'raw'")
    return source


def _is_source_name(value):
    return isinstance(value, str) and (value in ('X', 'raw') or
           (value.startswith('layer:') and bool(value[6:].strip())))


def _warn_user(message):
    warnings.warn(message, UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)


def _positive_int(value, name, minimum=1, maximum=None):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
            or value < minimum or (maximum is not None and value > maximum)):
        raise ValueError(f'{name} must be a non-bool integer in [{minimum}, {maximum}]')
    return int(value)


def _positive_real(value, name):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real)
            or not np.isfinite(value) or value <= 0):
        raise ValueError(f'{name} must be finite positive real, not bool')
    return float(value)


def _real(value, name, positive=False):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real)
            or not np.isfinite(value) or positive and value <= 0):
        raise ValueError(f'{name} must be finite real non-bool' + (' and positive' if positive else ''))
    return float(value)


def _mapping(value, label):
    if not isinstance(value, dict):
        raise ValueError(f'{label} must be a dict')
    return value


def _column(frame, name):
    if not isinstance(name, str) or not name.strip() or name not in frame:
        raise ValueError(f'unknown column: {name!r}')
    return frame[name]


def _strings(series, label, allow_na=False):
    # Validate declared categories too: unused numeric/malformed levels are not
    # string categories and must not be silently accepted.
    values = (series.cat.categories if isinstance(series.dtype, pd.CategoricalDtype)
              else series[series.notna()])
    if any(not isinstance(x, str) or not x.strip() for x in values):
        raise ValueError(f'{label} must contain nonempty strings (or string categories)')
    if not allow_na and series.isna().any():
        raise ValueError(f'{label} contains missing values')


def _require_backend(*modules):
    """Import only the backends required by this call, before large copies."""
    from importlib import import_module
    loaded = []
    for name in modules:
        try:
            loaded.append(import_module(name))
        except ImportError as exc:
            raise ImportError(f'This operation requires {name}; no installation or fallback performed') from exc
    return loaded[0] if len(loaded) == 1 else loaded
