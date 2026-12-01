"""Sequential array sum for numba kernels, independent of other callers' ``fastmath``.

numba (observed with 0.61.2 / llvmlite 0.44.0) compiles the ``np.sum`` /
``ndarray.sum()`` overload once per signature and shares that implementation
with every later caller, whatever the caller's ``fastmath`` flag. When a
``fastmath=True`` function (for example CellRank's ``_softmax``) compiles it
first, every non-fastmath function compiled afterwards in the same process
gets the reassociated (vectorised) sum, so results depend on which code ran
earlier in the session. Cache-loaded kernels are unaffected.

:func:`sequential_sum` is numba's own ``np.sum`` algorithm (``np.nditer`` over
the array, accumulating ``v.item()`` into a float64 in iteration order), written
out so that it is compiled with the caller's flags only. For float64 arrays of
any dimension and layout it is bitwise equal to ``np.sum`` compiled without
fastmath (``tests/test_numba_sum_isolation.py``). Never compile it with
``fastmath``.
"""
import numpy as np
from numba import njit


@njit(cache=True)
def sequential_sum(a):
    """Sum of all elements of ``a`` in ``np.nditer`` order, as a float64."""
    s = 0.0
    for v in np.nditer(a):
        s += v.item()
    return s
