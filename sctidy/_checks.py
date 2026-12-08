"""Small argument checks shared verbatim by several modules (core layer).

Each helper keeps the exact body, error type and message of the module copies it
replaced; those modules import it under their old private name. Checks that differ
between modules (accepted types, exception class, return value) are kept local on
purpose and are not merged here.
"""
import numbers
import warnings

import numpy as np

from sctidy._threads import SKIP_PACKAGE_FRAMES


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
