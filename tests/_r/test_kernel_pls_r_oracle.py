# SPDX-License-Identifier: GPL-3.0-or-later
"""Black-box comparison of sctidy._r.kernel_pls with R pls 2.9.0.

The oracle is ``pls::kernelpls.fit`` and ``pls::plsr(method="kernelpls")`` +
``pls::R2`` / ``pls::RMSEP(estimate="train")`` called through
tests/fixtures/kernel_pls/pls_oracle.R (public functions only); data cross the
bridge as little-endian float64 files.  With several responses each component
may differ from pls by a sign flip (DECISIONS in docs/cleanroom/kernelpls/);
with one response the signs must match.  ``python -B -m tests._r.test_kernel_pls_r_oracle``
prints an error report.
"""

from __future__ import annotations

from tests import _paths
import os
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

from sctidy._r.kernel_pls import kernel_pls, pls_r2_rmsep

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "kernel_pls" / "pls_oracle.R"
RSCRIPT = _paths.RSCRIPT
PER_COMP = ["scores", "loadings", "loading_weights", "projection", "y_loadings", "y_scores"]
RKEY = {
    "scores": "scores", "loadings": "loadings", "loading_weights": "loading.weights",
    "projection": "projection", "y_loadings": "Yloadings", "y_scores": "Yscores",
    "x_means": "Xmeans", "y_means": "Ymeans", "fitted": "fitted.values",
    "residuals": "residuals", "x_var": "Xvar", "x_total_var": "Xtotvar",
    "coefficients": "coefficients",
}
INVARIANT = ["fitted", "residuals", "x_var", "x_total_var", "x_means", "y_means",
             "coefficients", "r2", "rmsep"]


def _gen(rng, n, p, q):
    X = rng.standard_normal((n, p)) * np.exp(rng.standard_normal(p))
    B = rng.standard_normal((min(2, p), q))
    Y = X[:, :min(2, p)] @ B + rng.standard_normal((n, q))
    return X, Y


def build_cases(seed=20261123, n_random=160):
    rng = np.random.default_rng(seed)
    cases = []
    for i in range(n_random):
        n = int(rng.integers(8, 61))
        p = int(rng.integers(2, 41))
        q = 1 if i % 2 == 0 else int(rng.integers(2, 6))
        X, Y = _gen(rng, n, p, q)
        amax = min(n - 1, p)
        ks = sorted({1, int(rng.integers(1, amax + 1)), min(amax, 10), amax})
        for k in ks:
            cases.append(dict(id=f"r{i}_k{k}", X=X, Y=Y, ncomp=k, amax=amax, tag="random"))
    # edge cases (SPEC section 6.5)
    X, Y = _gen(rng, 50, 5, 6)                                  # q > p
    cases.append(dict(id="e_qgtp", X=X, Y=Y, ncomp=5, amax=5, tag="q>p"))
    X, Y = _gen(rng, 12, 30, 1)                                 # p > n, ncomp = n-1, q=1
    cases.append(dict(id="e_pgtn1", X=X, Y=Y, ncomp=11, amax=11, tag="p>n full"))
    X, Y = _gen(rng, 15, 35, 3)                                 # p > n, ncomp = n-1, q=3
    cases.append(dict(id="e_pgtn3", X=X, Y=Y, ncomp=14, amax=14, tag="p>n full"))
    X, Y = _gen(rng, 40, 7, 1)                                  # ncomp = p < n
    cases.append(dict(id="e_peqA", X=X, Y=Y, ncomp=7, amax=7, tag="ncomp=p"))
    X, Y = _gen(rng, 40, 7, 2)
    cases.append(dict(id="e_peqA2", X=X, Y=Y, ncomp=7, amax=7, tag="ncomp=p"))
    # near-collinear design (degenerate-component exclusion path)
    X, Y = _gen(rng, 30, 6, 2)
    X[:, 5] = X[:, 4] + 1e-7 * rng.standard_normal(30)
    cases.append(dict(id="e_coll", X=X, Y=Y, ncomp=6, amax=6, tag="collinear"))
    return cases


def run_oracle(cases, workdir):
    with open(os.path.join(workdir, "manifest.tsv"), "w") as fh:
        fh.write("id\tn\tp\tq\tncomp\n")
        for c in cases:
            n, p = c["X"].shape
            q = c["Y"].shape[1]
            fh.write(f"{c['id']}\t{n}\t{p}\t{q}\t{c['ncomp']}\n")
            c["X"].ravel(order="F").astype("<f8").tofile(os.path.join(workdir, f"X_{c['id']}.bin"))
            c["Y"].ravel(order="F").astype("<f8").tofile(os.path.join(workdir, f"Y_{c['id']}.bin"))
    env = dict(os.environ, LC_ALL="C", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    subprocess.run([RSCRIPT, "--vanilla", str(FIXTURE), workdir],
                   check=True, env=env, capture_output=True)

    def rd(cid, key, shape):
        a = np.fromfile(os.path.join(workdir, f"R_{cid}_{key}.bin"), dtype="<f8")
        return a.reshape(shape, order="F")

    for c in cases:
        n, p = c["X"].shape
        q = c["Y"].shape[1]
        A = c["ncomp"]
        shapes = {"scores": (n, A), "loadings": (p, A), "loading_weights": (p, A),
                  "projection": (p, A), "y_loadings": (q, A), "y_scores": (n, A),
                  "x_means": (p,), "y_means": (q,), "fitted": (n, q, A),
                  "residuals": (n, q, A), "x_var": (A,), "x_total_var": (1,),
                  "coefficients": (p, q, A)}
        c["R"] = {k: rd(c["id"], RKEY[k], s) for k, s in shapes.items()}
        c["R"]["r2"] = rd(c["id"], "R2", (q, A + 1))
        c["R"]["rmsep"] = rd(c["id"], "RMSEP", (q, A + 1))
        c["plsr_vs_fit"] = float(rd(c["id"], "plsr_vs_fit", (1,))[0])
    return cases


def _rel(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    den = np.max(np.abs(b))
    return float(np.max(np.abs(a - b)) / den) if den > 0 else float(np.max(np.abs(a - b)))


def compare_case(c):
    """Return per-key rel errors split into the SPEC tolerance tiers."""
    X, Y, A = c["X"], c["Y"], c["ncomp"]
    q = Y.shape[1]
    py = kernel_pls(X, Y, A)
    py["coefficients"] = np.stack(
        [py["projection"][:, :a] @ py["y_loadings"][:, :a].T for a in range(1, A + 1)], axis=2)
    py["r2"], py["rmsep"] = pls_r2_rmsep(Y, py["fitted"])
    R = c["R"]
    tt = np.sum(py["scores"] ** 2, axis=0)
    degenerate = np.nonzero(tt < 1e-8 * tt[0])[0]
    a_ok = int(degenerate[0]) if degenerate.size else A   # components usable for tier (2)
    res = {"a_ok": a_ok, "A": A, "q": q}
    # sign alignment (q > 1 only)
    s = np.ones(A)
    if q > 1:
        s = np.sign(np.sum(py["loading_weights"] * R["loading_weights"], axis=0))
        s[s == 0] = 1.0
    res["n_flips"] = int(np.sum(s < 0))
    # invariant keys: whole array (only components before the first degenerate one)
    for k in INVARIANT:
        a, b = np.asarray(py[k]), R[k]
        if k in ("fitted", "residuals", "coefficients"):
            a, b = a[..., :a_ok], b[..., :a_ok]
        elif k == "x_var":
            a, b = a[:a_ok], b[:a_ok]
        elif k in ("r2", "rmsep"):
            a, b = a[:, :a_ok + 1], b[:, :a_ok + 1]
        res[k] = _rel(a, b) if a.size else 0.0
    for k in PER_COMP:
        a = py[k][:, :a_ok] * s[:a_ok]
        b = R[k][:, :a_ok]
        res[k] = _rel(a, b) if a.size else 0.0
        res[k + "_c1"] = _rel(a[:, :1], b[:, :1]) if a_ok >= 1 else 0.0
    # structural checks
    W, T, Rm, U = py["loading_weights"], py["scores"], py["projection"], py["y_scores"]
    Xc = X - X.mean(axis=0)
    res["w_norm"] = float(np.max(np.abs(np.linalg.norm(W, axis=0) - 1.0)))
    res["w_orth"] = float(np.max(np.abs(W.T @ W - np.eye(A))))
    WR = R["loading_weights"]
    res["w_orth_R"] = float(np.max(np.abs(WR.T @ WR - np.eye(A))))
    G = T.T @ T
    res["t_orth"] = float(np.max(np.abs(G - np.diag(np.diag(G)))) / np.max(tt))
    res["t_eq_xr"] = _rel(Xc @ Rm, T)
    UT = U.T @ T
    res["ut_lower"] = float(np.max(np.abs(np.tril(UT, -1))) / np.max(np.abs(UT))) if A > 1 else 0.0
    rank = np.linalg.matrix_rank(Xc)
    res["xvar_sum"] = (abs(np.sum(py["x_var"]) - py["x_total_var"]) / py["x_total_var"]
                       if A == rank else np.nan)
    res["r2_col0_zero"] = bool(np.all(py["r2"][:, 0] == 0.0))
    yc = Y - Y.mean(axis=0)
    cors = np.empty((q, A))
    for a in range(A):
        fc = py["fitted"][:, :, a] - py["fitted"][:, :, a].mean(axis=0)
        cors[:, a] = np.sum(yc * fc, axis=0) ** 2 / (np.sum(yc ** 2, axis=0) * np.sum(fc ** 2, axis=0))
    res["r2_vs_cor2"] = float(np.max(np.abs(py["r2"][:, 1:] - cors)))
    res["resid_full"] = float(np.max(np.abs(py["residuals"][:, :, -1])) / np.max(np.abs(Y)))
    res["plsr_vs_fit"] = c["plsr_vs_fit"]
    return res


@pytest.fixture(scope="module")
def results():
    cases = build_cases()
    with tempfile.TemporaryDirectory(prefix="kpls_oracle_") as d:
        run_oracle(cases, d)
    return [(c, compare_case(c)) for c in cases]


def test_oracle_used_public_plsr_identical(results):
    assert max(r["plsr_vs_fit"] for _, r in results) == 0.0


def test_invariants(results):
    for c, r in results:
        for k in INVARIANT:
            assert r[k] <= 1e-10, (c["id"], k, r[k])


def test_per_component_tiers(results):
    for c, r in results:
        for k in PER_COMP:
            if r["a_ok"] >= 1:
                assert r[k + "_c1"] <= 1e-12, (c["id"], k, r[k + "_c1"])
            if c["ncomp"] <= 10:
                assert r[k] <= 1e-8, (c["id"], k, r[k])
            assert r[k] <= 1e-6, (c["id"], k, r[k])


def test_q1_no_sign_flip(results):
    for c, r in results:
        if r["q"] == 1:
            assert r["n_flips"] == 0, c["id"]


def test_structure(results):
    for c, r in results:
        if r["a_ok"] < r["A"]:
            continue  # degenerate components: structure not guaranteed
        assert r["w_norm"] <= 1e-12, (c["id"], r["w_norm"])
        # Deviation from SPEC 6.4: W'W = I to 1e-12 is not met by pls itself
        # (loss of orthogonality across deflation steps); gate "no worse than
        # the oracle by more than 10x" instead.  See PROVENANCE.md.
        assert r["w_orth"] <= max(1e-12, 10 * r["w_orth_R"]), (c["id"], r["w_orth"], r["w_orth_R"])
        assert r["t_orth"] <= 1e-10, (c["id"], r["t_orth"])
        assert r["t_eq_xr"] <= 1e-12, (c["id"], r["t_eq_xr"])
        assert r["ut_lower"] <= 1e-10, (c["id"], r["ut_lower"])
        if not np.isnan(r["xvar_sum"]):
            assert r["xvar_sum"] <= 1e-10, (c["id"], r["xvar_sum"])
        assert r["r2_col0_zero"], c["id"]
        assert r["r2_vs_cor2"] <= 1e-10, (c["id"], r["r2_vs_cor2"])


def test_pgtn_full_residuals(results):
    for c, r in results:
        if c["tag"] == "p>n full":
            assert r["resid_full"] <= 1e-12, (c["id"], r["resid_full"])


def report():
    cases = build_cases()
    with tempfile.TemporaryDirectory(prefix="kpls_oracle_") as d:
        run_oracle(cases, d)
    rows = [(c, compare_case(c)) for c in cases]
    groups = defaultdict(list)
    for c, r in rows:
        tier = "ncomp<=10" if c["ncomp"] <= 10 else "ncomp>10"
        full = "max" if c["ncomp"] == c["amax"] else "partial"
        groups[(("q1" if r["q"] == 1 else "q>1"), tier, full)].append(r)
    print(f"cases={len(rows)}  q1={sum(r['q']==1 for _, r in rows)}  "
          f"degenerate-truncated={sum(r['a_ok']<r['A'] for _, r in rows)}  "
          f"sign flips (q>1 comps)={sum(r['n_flips'] for _, r in rows)}")
    keys = INVARIANT + PER_COMP + [k + "_c1" for k in PER_COMP] + [
        "w_norm", "w_orth", "w_orth_R", "t_orth", "t_eq_xr", "ut_lower", "xvar_sum", "r2_vs_cor2"]
    for g in sorted(groups):
        rs = groups[g]
        print(f"\n== {g} n={len(rs)}")
        for k in keys:
            vals = [r[k] for r in rs if not (isinstance(r[k], float) and np.isnan(r[k]))]
            if vals:
                print(f"  {k:22s} max={max(vals):.2e}")
    for c, r in rows:
        if c["tag"] != "random":
            print(c["id"], c["tag"], {k: f"{r[k]:.1e}" for k in ("fitted", "loadings", "resid_full")},
                  "a_ok", r["a_ok"], "/", r["A"])


if __name__ == "__main__":
    report()
