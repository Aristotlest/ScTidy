"""Floating-point operation order of the BLAS calls on the DESeq2 1.54.0 oracle path (private).

R 4.6.2 in the oracle environment links ``libblas.so.3`` -> OpenBLAS 0.3.34 (``DYNAMIC_ARCH``, SkylakeX
kernels on the oracle machine).  The functions here reproduce the order of the floating-point operations
of the calls that decide DESeq2 results, as measured against that library on random inputs:

* ``daxpy`` (unit stride): ``y[i] = fma(a, x[i], y[i])``.
* ``ddot`` (unit stride): the kernel takes the first ``n1 = n & -16`` elements.  Complete 32-blocks go to
  four 8-lane accumulators (element ``32 b + 8 k + l`` into accumulator ``k``, lane ``l``, as ``fma``), each
  folded to four lanes (``lane l + lane l + 4``); a remaining 16-block goes to the same four accumulators
  (element ``4 k + j`` into accumulator ``k``, lane ``j``, as ``fma``).  The accumulators are summed
  ``((a0 + a1) + a2) + a3`` and the lanes as ``(l0 + l2) + (l1 + l3)``.  The remaining elements are added
  one by one (``s = s + y[i]*x[i]``) in groups of four and the last ``n % 4`` as ``s = fma(y[i], x[i], s)``
  (bitwise on 4,314 random vectors, lengths 1-6,000).

* ``dnrm2`` (unit stride): the x87 kernel (four extended-precision partial sums of squares, then the square
  root).  NumPy has no extended-precision type usable under numba, so the routine itself is called from the
  OpenBLAS that SciPy links (``scipy.linalg.cython_blas.dnrm2``); on the oracle machine it equals the
  oracle's ``dnrm2`` bitwise (11,800 random vectors, lengths 1-59).

``fma`` is the C library's correctly rounded fused multiply-add (glibc ``fma`` via ctypes); a pure-Python
exact fallback is used when it is unavailable.  ``c_pow`` is the C library ``pow`` through ctypes: under numba,
``math.pow(v, -1.0)`` is rewritten by LLVM into ``1.0 / v``, which differs from glibc ``pow`` (called by the
compiled DESeq2 code) in about 1 in 2,000 arguments.
"""
import ctypes
import ctypes.util
from fractions import Fraction

import numpy as np

__all__ = ['fma', 'c_pow', 'ddot_list', 'ddot_seq', 'C_DNRM2', 'dnrm2']


def _load_fma():
    for name in ('libm.so.6', ctypes.util.find_library('m')):
        if not name:
            continue
        try:
            fn = ctypes.CDLL(name).fma
        except (OSError, AttributeError):
            continue
        fn.restype = ctypes.c_double
        fn.argtypes = [ctypes.c_double] * 3
        return fn
    return None


_C_FMA = _load_fma()


def _py_fma(a, b, c):
    a, b, c = float(a), float(b), float(c)
    try:
        return float(Fraction(a) * Fraction(b) + Fraction(c))
    except (ValueError, OverflowError):      # inf / nan operands
        return a * b + c


fma = _C_FMA if _C_FMA is not None else _py_fma


def _load_pow():
    import math
    for name in ('libm.so.6', ctypes.util.find_library('m')):
        if not name:
            continue
        try:
            fn = ctypes.CDLL(name).pow
        except (OSError, AttributeError):
            continue
        fn.restype = ctypes.c_double
        fn.argtypes = [ctypes.c_double] * 2
        return fn
    return math.pow


c_pow = _load_pow()


def _load_dnrm2():
    from scipy.linalg import cython_blas
    capsule = cython_blas.__pyx_capi__['dnrm2']
    get_name = ctypes.pythonapi.PyCapsule_GetName
    get_name.restype = ctypes.c_char_p
    get_name.argtypes = [ctypes.py_object]
    get_ptr = ctypes.pythonapi.PyCapsule_GetPointer
    get_ptr.restype = ctypes.c_void_p
    get_ptr.argtypes = [ctypes.py_object, ctypes.c_char_p]
    addr = get_ptr(capsule, get_name(capsule))
    proto = ctypes.CFUNCTYPE(ctypes.c_double, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)
    return proto(addr)


#: BLAS ``dnrm2(n, x, incx)`` with pointer arguments (``int *``, ``double *``, ``int *``); callable from
#: plain Python and from numba (pass ``array.ctypes.data``).
C_DNRM2 = _load_dnrm2()


def dnrm2(v):
    """BLAS ``dnrm2`` of a 1-D sequence (unit stride)."""
    x = np.ascontiguousarray(v, dtype=float)
    n = np.array([x.shape[0]], dtype=np.int32)
    inc = np.ones(1, dtype=np.int32)
    return C_DNRM2(n.ctypes.data, x.ctypes.data, inc.ctypes.data)


def ddot_seq(x, y):
    """OpenBLAS ``ddot`` operation order for two equal-length sequences (see module docstring)."""
    n = len(x)
    s = 0.0
    n1 = n & -16
    n32 = n1 & -32
    if n1:
        a = [[0.0] * 4 for _ in range(4)]
        if n32:
            acc = [[0.0] * 8 for _ in range(4)]
            for b in range(0, n32, 32):
                for k in range(4):
                    row = acc[k]
                    for lane in range(8):
                        i = b + 8 * k + lane
                        row[lane] = fma(x[i], y[i], row[lane])
            a = [[acc[k][j] + acc[k][j + 4] for j in range(4)] for k in range(4)]
        for b in range(n32, n1, 16):
            for k in range(4):
                for j in range(4):
                    i = b + 4 * k + j
                    a[k][j] = fma(x[i], y[i], a[k][j])
        t = [((a[0][j] + a[1][j]) + a[2][j]) + a[3][j] for j in range(4)]
        s = (t[0] + t[2]) + (t[1] + t[3])
    n4 = n1 + ((n - n1) & -4)
    for i in range(n1, n4):
        s = s + y[i] * x[i]
    for i in range(n4, n):
        s = fma(y[i], x[i], s)
    return s


def ddot_list(n, M, ox, oy):
    """``ddot(n, M[ox:], 1, M[oy:], 1)`` on a flat list ``M``."""
    if n <= 0:
        return 0.0
    return ddot_seq(M[ox:ox + n], M[oy:oy + n])
