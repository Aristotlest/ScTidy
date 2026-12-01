# SPDX-License-Identifier: GPL-3.0-or-later
"""Kernel PLS regression (Dayal & MacGregor 1997, algorithm 1).

Independent clean-room implementation written from a method specification
derived from the published algorithm:

    Dayal, B.S. & MacGregor, J.F. (1997) Improved PLS algorithms.
    Journal of Chemometrics 11(1):73-85.

Only the cross-product matrix ``Xc' Yc`` is deflated; X is never deflated and
``X'X`` is never formed.  Output conventions (key names, shapes, centering,
fitted values on the original response scale) follow the documented interface
of R's ``pls::kernelpls.fit`` so results can be compared with that package as
a black-box oracle.  No code from the R package ``pls`` was consulted.
Specification, decisions and provenance: docs/cleanroom/kernelpls/.

This file is part of ScTidy and is distributed under the GNU General Public
License, version 3 or (at your option) any later version.
"""

from __future__ import annotations

import numpy as np

__all__ = ["kernel_pls", "pls_r2_rmsep"]


def _as_2d_float(a, name):
    arr = np.asarray(a, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 1-D or 2-D array, got ndim={arr.ndim}")
    return arr


def _dominant_weight(S):
    """Unit weight vector: dominant left singular direction of S (p, q)."""
    p, q = S.shape
    if q == 1:
        w = S[:, 0].copy()
    elif q < p:
        # smaller eigenproblem: S'S (q x q), then map back w = S v
        _, vecs = np.linalg.eigh(S.T @ S)
        w = S @ vecs[:, -1]
    else:
        _, vecs = np.linalg.eigh(S @ S.T)
        w = vecs[:, -1].copy()
    nrm = np.linalg.norm(w)
    return w, nrm


def kernel_pls(x, y, ncomp):
    """Fit a kernel PLS regression with centred X and Y (no scaling).

    Parameters
    ----------
    x : array_like, shape (n, p)
        Predictor matrix.
    y : array_like, shape (n, q) or (n,)
        Response matrix; a 1-D array is treated as a single column.
    ncomp : int
        Number of components, ``1 <= ncomp <= min(n - 1, p)``.

    Returns
    -------
    dict
        ``scores`` (n, A), ``loadings`` (p, A), ``loading_weights`` (p, A),
        ``projection`` (p, A), ``y_loadings`` (q, A), ``y_scores`` (n, A),
        ``x_means`` (p,), ``y_means`` (q,), ``fitted`` (n, q, A) and
        ``residuals`` (n, q, A) on the original response scale, ``x_var``
        (A,) and ``x_total_var`` (float).

    Raises
    ------
    ValueError
        Non-finite input, mismatched rows, ``n < 2`` or ``ncomp`` out of range.
    FloatingPointError
        A weight vector or score vector is exactly zero (requested more
        components than the data support).
    """
    X = np.asarray(x, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"x must be a 2-D array, got ndim={X.ndim}")
    Y = _as_2d_float(y, "y")
    n, p = X.shape
    q = Y.shape[1]
    if Y.shape[0] != n:
        raise ValueError(f"x has {n} rows but y has {Y.shape[0]}")
    if n < 2:
        raise ValueError("at least 2 observations are required")
    if not (np.all(np.isfinite(X)) and np.all(np.isfinite(Y))):
        raise ValueError("x and y must contain only finite values")
    if isinstance(ncomp, (bool, np.bool_)) or not isinstance(ncomp, (int, np.integer)):
        raise ValueError("ncomp must be an integer")
    ncomp = int(ncomp)
    max_comp = min(n - 1, p)
    if not 1 <= ncomp <= max_comp:
        raise ValueError(f"ncomp must be between 1 and min(n - 1, p) = {max_comp}, got {ncomp}")

    x_means = X.mean(axis=0)
    y_means = Y.mean(axis=0)
    Xc = X - x_means
    Yc = Y - y_means

    A = ncomp
    W = np.zeros((p, A))
    R = np.zeros((p, A))
    T = np.zeros((n, A))
    P = np.zeros((p, A))
    Q = np.zeros((q, A))
    U = np.zeros((n, A))
    tts = np.zeros(A)

    S = Xc.T @ Yc
    for a in range(A):
        w, nrm = _dominant_weight(S)
        if nrm == 0.0:
            raise FloatingPointError(
                f"component {a + 1}: deflated X'Y is exactly zero; use a smaller ncomp")
        w = w / nrm
        # deterministic sign: largest |S'w| element positive (never flips when q == 1)
        g = S.T @ w
        k = int(np.argmax(np.abs(g)))
        if g[k] < 0:
            w = -w
        # projection vector so that t = Xc r
        r = w.copy()
        for j in range(a):
            r -= (P[:, j] @ w) * R[:, j]
        t = Xc @ r
        tt = float(t @ t)
        if tt == 0.0:
            raise FloatingPointError(
                f"component {a + 1}: score vector is exactly zero; use a smaller ncomp")
        p_a = (Xc.T @ t) / tt
        q_a = (S.T @ r) / tt
        # Y scores: Yc q / (q'q), then modified Gram-Schmidt against previous t's
        u = (Yc @ q_a) / (q_a @ q_a)
        for j in range(a):
            u -= T[:, j] * ((T[:, j] @ u) / tts[j])
        S = S - tt * np.outer(p_a, q_a)

        W[:, a] = w
        R[:, a] = r
        T[:, a] = t
        P[:, a] = p_a
        Q[:, a] = q_a
        U[:, a] = u
        tts[a] = tt

    fitted = np.empty((n, q, A))
    cum = np.zeros((n, q))
    for a in range(A):
        cum = cum + np.outer(T[:, a], Q[:, a])
        fitted[:, :, a] = cum + y_means
    residuals = Y[:, :, None] - fitted
    x_var = np.sum(P * P, axis=0) * tts
    x_total_var = float(np.sum(Xc * Xc))

    out = {
        "scores": T,
        "loadings": P,
        "loading_weights": W,
        "projection": R,
        "y_loadings": Q,
        "y_scores": U,
        "x_means": x_means,
        "y_means": y_means,
        "fitted": fitted,
        "residuals": residuals,
        "x_var": x_var,
        "x_total_var": x_total_var,
    }
    for key, val in out.items():
        if isinstance(val, np.ndarray):
            out[key] = np.ascontiguousarray(val, dtype=np.float64)
    return out


def pls_r2_rmsep(y, fitted):
    """Training R^2 and RMSEP for 0..A components.

    Parameters
    ----------
    y : array_like, shape (n, q) or (n,)
        Observed responses.
    fitted : array_like, shape (n, q, A)
        Cumulative fitted values as returned by :func:`kernel_pls`.

    Returns
    -------
    r2, rmsep : ndarray, shape (q, A + 1)
        Column 0 is the intercept-only model.  ``r2 = 1 - SSE/SST`` (SST is
        the corrected total sum of squares); ``rmsep = sqrt(SSE / n)``.
        A constant response column yields nan/-inf following IEEE arithmetic.
    """
    Y = _as_2d_float(y, "y")
    F = np.asarray(fitted, dtype=np.float64)
    if F.ndim != 3 or F.shape[:2] != Y.shape:
        raise ValueError(f"fitted must have shape (n, q, A) = {Y.shape + ('A',)}, got {F.shape}")
    n, q = Y.shape
    A = F.shape[2]
    sst = np.sum((Y - Y.mean(axis=0)) ** 2, axis=0)
    sse = np.empty((q, A + 1))
    sse[:, 0] = sst
    sse[:, 1:] = np.sum((Y[:, :, None] - F) ** 2, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        r2 = 1.0 - sse / sst[:, None]
    rmsep = np.sqrt(sse / n)
    return r2, rmsep
