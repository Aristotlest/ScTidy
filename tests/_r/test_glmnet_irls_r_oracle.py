# SPDX-License-Identifier: GPL-3.0-or-later
"""Black-box comparison of sctidy._r.glmnet_irls with R glmnet 5.2 (family="binomial"; R 4.6.2).

The minimal lambda-path driver below exists only in this test.  It applies the
caller-side conventions of the clean-room SPEC (weights normalised to 1, weighted
1/N standardization, penalty factors rescaled to sum p, limits scaled by xs,
back-transformation) and passes an ABSOLUTE threshold (relative thresh times
null deviance times the caller factor adopted in D7) to ``irls_wls_binomial``.
The lambda sequence is copied from R.  R is called only through public glmnet
functions (tests/fixtures/glmnet_irls/glmnet_oracle.R).  Specification,
decisions and provenance: docs/cleanroom/glmnet/.
``python -B -m tests._r.test_glmnet_irls_r_oracle`` prints a report.
"""

from __future__ import annotations

from tests import _paths
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest

from sctidy._r.glmnet_binomial import _NULLDEV_TOL_FACTOR as TOL_FACTOR
from sctidy._r.glmnet_irls import binomial_deviance, binomial_null_deviance, irls_wls_binomial

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "glmnet_irls" / "glmnet_oracle.R"
RSCRIPT = _paths.RSCRIPT
PMIN, EXMX, MAX_IRLS, MAX_CD = 1e-9, 250.0, 25, 100000


# ----------------------------------------------------------------- scenarios
def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def build_scenarios():
    sc = []

    def add(name, seed, n, p, alpha, beta, weights=False, pf=None, lo=None, up=None,
            intr=True, xshift=None, lam=None):
        rng = np.random.default_rng(seed)
        X = rng.standard_normal((n, p))
        if xshift is not None:
            X = X + xshift
        b = np.zeros(p)
        b[:len(beta)] = beta
        eta = 0.3 + (X - (xshift if xshift is not None else 0.0)) @ b
        y = (rng.random(n) < _sigmoid(eta)).astype(float)
        wr = rng.uniform(0.2, 3.0, n) if weights else np.ones(n)
        sc.append(dict(id=name, X=X, y=y, wr=wr, alpha=alpha,
                       pf=np.ones(p) if pf is None else np.asarray(pf, float),
                       lo=np.full(p, -np.inf) if lo is None else np.asarray(lo, float),
                       up=np.full(p, np.inf) if up is None else np.asarray(up, float),
                       intr=intr, user_lambda=lam))

    add("S1", 101, 300, 8, 1.0, [1.0, -0.8, 0.5, 0.3])
    add("S2", 102, 150, 20, 0.5, [0.8, -0.6, 0.4, 0.4, -0.3], weights=True)
    add("S3", 103, 80, 40, 0.9, [1.0, -1.0, 0.5], weights=True)
    add("S4", 104, 500, 5, 1.0, [9.0, 9.0, 4.5])
    pf5 = np.ones(10); pf5[2] = 0.0; pf5[3] = 2.0
    lo5 = np.full(10, -np.inf); lo5[1] = -0.2
    up5 = np.full(10, np.inf); up5[0] = 0.5
    add("S5", 105, 200, 10, 0.5, [1.0, -0.8, 0.6, 0.4, -0.3], weights=True,
        pf=pf5, lo=lo5, up=up5)
    add("S6_nointercept", 106, 250, 6, 0.7, [0.9, -0.7, 0.4], weights=True, intr=False,
        xshift=np.array([0.5, -0.3, 0.2, 1.0, 0.0, -0.6]))
    lo7 = np.array([0.0, 0.0, -np.inf, -0.1, 0.0, -np.inf, 0.0])
    up7 = np.array([np.inf, 0.3, 0.0, np.inf, 0.0, np.inf, np.inf])
    pf7 = np.array([1.0, 1.0, 0.5, 1.0, 1.0, 3.0, 1.0])
    # glmnet's automatic path stops after 7 all-zero lambdas here (the largest
    # gradients belong to box-blocked coordinates), so an explicit grid is used.
    add("S7_box", 107, 220, 7, 0.3, [0.9, 0.8, 0.6, -0.5, 0.4, 0.3, -0.5], weights=True,
        pf=pf7, lo=lo7, up=up7, lam=np.geomspace(1.3, 1.3e-3, 60))
    return sc


# ----------------------------------------------------------------- R oracle
def run_oracle(scen, workdir):
    with open(os.path.join(workdir, "manifest.tsv"), "w") as fh:
        fh.write("id\tn\tp\tintercept\talpha\n")
        for s in scen:
            n, p = s["X"].shape
            fh.write(f"{s['id']}\t{n}\t{p}\t{'TRUE' if s['intr'] else 'FALSE'}\t{s['alpha']!r}\n")
            for k, a in (("X", s["X"].ravel(order="F")), ("y", s["y"]), ("w", s["wr"]),
                         ("pf", s["pf"]), ("lo", s["lo"]), ("up", s["up"])):
                np.asarray(a, "<f8").tofile(os.path.join(workdir, f"{k}_{s['id']}.bin"))
            if s["user_lambda"] is not None:
                np.asarray(s["user_lambda"], "<f8").tofile(os.path.join(workdir, f"lam_{s['id']}.bin"))
    env = dict(os.environ, LC_ALL="C", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    subprocess.run([RSCRIPT, "--vanilla", str(FIXTURE), workdir],
                   check=True, env=env, capture_output=True)
    for s in scen:
        p = s["X"].shape[1]

        def rd(k):
            return np.fromfile(os.path.join(workdir, f"R_{s['id']}_{k}.bin"), dtype="<f8")
        lam = rd("lambda")
        L = lam.size
        s["lambda"] = lam
        s["R_def"] = rd("coef_def").reshape((p + 1, L), order="F")
        s["R_tight"] = rd("coef_tight").reshape((p + 1, L), order="F")
        s["R_def_user"] = rd("coef_def_user").reshape((p + 1, L), order="F")
        s["R_dr_def"] = rd("devratio_def")
        s["R_dr_tight"] = rd("devratio_tight")
        meta = rd("meta")
        s["R_meta"] = dict(nulldev=meta[0], npasses_def=meta[2], npasses_tight=meta[3],
                           n_warnings=int(meta[4]))
    return scen


# ----------------------------------------------------------------- path driver (test only)
def prepare(s, wscale=1.0):
    X, y = s["X"], s["y"]
    n, p = X.shape
    wr = s["wr"] * wscale
    w = wr / wr.sum()
    xm = w @ X
    xs = np.sqrt(w @ (X - xm) ** 2)
    Z = (X - xm) / xs if s["intr"] else X / xs
    vp = s["pf"] * p / s["pf"].sum()
    cl = s["lo"] * xs
    cu = s["up"] * xs
    return dict(Z=np.ascontiguousarray(Z), y=np.ascontiguousarray(y), w=w, xm=xm, xs=xs,
                vp=vp, cl=cl, cu=cu, intr=s["intr"], alpha=float(s["alpha"]))


def fit_path(s, thresh_rel, lambdas=None, wscale=1.0, tol_factor=TOL_FACTOR):
    P = prepare(s, wscale)
    lambdas = s["lambda"] if lambdas is None else lambdas
    p = P["Z"].shape[1]
    dev0 = binomial_null_deviance(P["y"], P["w"], P["intr"], PMIN)
    # absolute threshold (D2) with the caller factor adopted in D7 (TOL_FACTOR).
    tol = tol_factor * thresh_rel * dev0
    beta = np.zeros(p)
    if P["intr"]:
        ybar = min(max(P["w"] @ P["y"], PMIN), 1 - PMIN)
        b0 = float(np.log(ybar / (1 - ybar)))
    else:
        b0 = 0.0
    L = len(lambdas)
    std_b = np.zeros((p, L)); std_b0 = np.zeros(L)
    coef = np.zeros((p + 1, L)); dr = np.zeros(L)
    npass = np.zeros(L, dtype=np.int64); conv = np.zeros(L, dtype=bool)
    for k, lam in enumerate(lambdas):
        beta, b0, dev, npass[k], conv[k] = irls_wls_binomial(
            P["Z"], P["y"], P["w"], P["alpha"], float(lam), P["vp"], P["cl"], P["cu"],
            P["intr"], tol, MAX_IRLS, MAX_CD, EXMX, PMIN, beta, b0)
        std_b[:, k] = beta; std_b0[k] = b0
        bo = beta / P["xs"]
        coef[1:, k] = bo
        coef[0, k] = b0 - bo @ P["xm"] if P["intr"] else 0.0
        dr[k] = 1.0 - dev / dev0
    return dict(coef=coef, devratio=dr, npass=npass, conv=conv, std_b=std_b, std_b0=std_b0,
                prep=P, dev0=dev0)


def kkt_violation(P, b, b0, lam):
    """Max violation of the SPEC section 7 conditions on the standardized scale."""
    Z, y, w, vp, cl, cu, a = P["Z"], P["y"], P["w"], P["vp"], P["cl"], P["cu"], P["alpha"]
    pr = _sigmoid(b0 + Z @ b)
    g = -(Z.T @ (w * (y - pr))) + lam * (1 - a) * vp * b
    c = lam * a * vp
    viol = 0.0
    if P["intr"]:
        viol = abs(np.sum(w * (y - pr)))

    def at(v, bound):
        return np.isfinite(bound) and abs(v - bound) <= 1e-12 * max(1.0, abs(bound))
    for j in range(b.size):
        bj, lj, uj = b[j], cl[j], cu[j]
        if lj == 0 and uj == 0:
            vj = 0.0
        elif bj == 0 and lj == 0 and uj > 0:
            vj = max(0.0, -g[j] - c[j])
        elif bj == 0 and uj == 0 and lj < 0:
            vj = max(0.0, g[j] - c[j])
        elif bj == 0:
            vj = max(0.0, abs(g[j]) - c[j])
        elif at(bj, uj) and uj > 0:
            vj = max(0.0, g[j] + c[j])
        elif at(bj, lj) and lj < 0:
            vj = max(0.0, c[j] - g[j])
        else:
            vj = abs(g[j] + c[j] * np.sign(bj))
        viol = max(viol, vj)
    return viol


# ----------------------------------------------------------------- metrics
def tight_metrics(s, py):
    R = s["R_tight"]
    rel = 0.0; sign_bad = 0; zero_bad = 0.0
    for k in range(R.shape[1]):
        mR = np.max(np.abs(R[:, k]))
        rel = max(rel, np.max(np.abs(py["coef"][:, k] - R[:, k])) / max(1.0, mR))
        big = np.abs(R[:, k]) > 1e-6 * mR
        sign_bad += int(np.sum(np.sign(py["coef"][big, k]) != np.sign(R[big, k])))
        z = R[:, k] == 0
        if np.any(z):
            zero_bad = max(zero_bad, np.max(np.abs(py["coef"][z, k])) / max(mR, 1e-300))
    ddr = float(np.max(np.abs(py["devratio"] - s["R_dr_tight"])))
    return dict(rel=rel, sign_mismatch=sign_bad, zero_leak=zero_bad, ddr=ddr)


def default_metrics(s, py):
    Rd, Rt = s["R_def"], s["R_tight"]
    E = float(np.max(np.abs(Rd - Rt)))
    d_def = float(np.max(np.abs(py["coef"] - Rd)))
    d_tight = float(np.max(np.abs(py["coef"] - Rt)))
    supp = (py["coef"] != 0) != (Rd != 0)
    sgn = np.sign(py["coef"]) != np.sign(Rd)
    mism = supp | sgn
    mag = np.maximum(np.abs(py["coef"]), np.abs(Rd))
    worst = float(np.max(mag[mism])) if np.any(mism) else 0.0
    return dict(E=E, py_vs_def=d_def, py_vs_tight=d_tight, ratio_def=d_def / E,
                ratio_tight=d_tight / E, n_mismatch=int(np.sum(mism)), n_entries=mism.size,
                worst_mismatch=worst, maxcoef=float(np.max(np.abs(Rt))),
                ddr=float(np.max(np.abs(py["devratio"] - s["R_dr_def"]))))


@pytest.fixture(scope="module")
def scen():
    sc = build_scenarios()
    with tempfile.TemporaryDirectory(prefix="glmnet_oracle_") as d:
        run_oracle(sc, d)
    for s in sc:
        s["py_tight"] = fit_path(s, 1e-16)
        s["py_def"] = fit_path(s, 1e-7)
        s["py_k14"] = fit_path(s, 1e-14)
    return sc


# ----------------------------------------------------------------- gate 1 (no oracle)
def test_null_deviance_matches_R(scen):
    for s in scen:
        P = s["py_k14"]["prep"]
        nd = binomial_null_deviance(P["y"], P["w"], P["intr"], PMIN) * s["wr"].sum()
        assert abs(nd - s["R_meta"]["nulldev"]) <= 1e-12 * s["R_meta"]["nulldev"], s["id"]


def test_kkt_converged_bounds(scen):
    for s in scen:
        py = s["py_k14"]; P = py["prep"]
        assert np.all(py["conv"]), s["id"]
        for k, lam in enumerate(s["lambda"]):
            b, b0 = py["std_b"][:, k], py["std_b0"][k]
            assert kkt_violation(P, b, b0, lam) <= 1e-7, (s["id"], k)
            assert np.all(P["cl"] <= b) and np.all(b <= P["cu"]), (s["id"], k)
            fixed0 = (P["cl"] == 0) & (P["cu"] == 0)
            assert np.all(b[fixed0] == 0.0), (s["id"], k)


def test_weight_scale_invariance(scen):
    for s in scen:
        a = s["py_k14"]["coef"]
        b = fit_path(s, 1e-14, wscale=37.25)["coef"]
        assert np.max(np.abs(a - b)) <= 1e-12 * max(1.0, np.max(np.abs(a))), s["id"]


def test_lambda_max_gives_zero(scen):
    for s in scen:
        if np.any(s["pf"] == 0) or not s["intr"]:
            continue
        P = prepare(s)
        ybar = P["w"] @ P["y"]
        lam_max = np.max(np.abs(P["Z"].T @ (P["w"] * (P["y"] - ybar))) / (P["alpha"] * P["vp"]))
        b0 = float(np.log(ybar / (1 - ybar)))
        tol = 1e-14 * binomial_null_deviance(P["y"], P["w"], True, PMIN)
        for f in (1.0 + 1e-9, 1.5, 10.0):
            b, _, _, _, conv = irls_wls_binomial(
                P["Z"], P["y"], P["w"], P["alpha"], lam_max * f, P["vp"], P["cl"], P["cu"],
                True, tol, MAX_IRLS, MAX_CD, EXMX, PMIN, np.zeros(P["Z"].shape[1]), b0)
            assert conv and np.all(b == 0.0), (s["id"], f)


# ----------------------------------------------------------------- gate 2 (tight parity)
def test_tight_parity(scen):
    for s in scen:
        m = tight_metrics(s, s["py_tight"])
        assert m["rel"] <= 1e-5, (s["id"], m)
        assert m["ddr"] <= 1e-8, (s["id"], m)
        assert m["sign_mismatch"] == 0, (s["id"], m)
        assert m["zero_leak"] <= 1e-6, (s["id"], m)


# ----------------------------------------------------------------- gate 3 (default thresh)
# DECISIONS D1(b)/D7: with the adopted caller tolerance 0.5 * thresh * nulldev
# (sctidy._r.glmnet_binomial._NULLDEV_TOL_FACTOR) the SPEC 3E/4E rule holds in
# every scenario.  (With 1.0 * thresh * nulldev it fails on S1/S6 at about 6E;
# that variant is reported by ``report()`` only.)
def test_default_threshold_rule(scen):
    for s in scen:
        m = default_metrics(s, s["py_def"])
        assert m["py_vs_def"] <= 3 * m["E"], (s["id"], m)
        assert m["py_vs_tight"] <= 4 * m["E"], (s["id"], m)
        assert m["worst_mismatch"] <= 2 * m["E"], (s["id"], m)


def report():
    sc = build_scenarios()
    with tempfile.TemporaryDirectory(prefix="glmnet_oracle_") as d:
        run_oracle(sc, d)
    for s in sc:
        pt, pd, pk = fit_path(s, 1e-16), fit_path(s, 1e-7), fit_path(s, 1e-14)
        ph = fit_path(s, 1e-7, tol_factor=1.0)
        hm = default_metrics(s, ph)
        P = pk["prep"]
        kk = max(kkt_violation(P, pk["std_b"][:, k], pk["std_b0"][k], lam)
                 for k, lam in enumerate(s["lambda"]))
        kt = max(kkt_violation(P, pt["std_b"][:, k], pt["std_b0"][k], lam)
                 for k, lam in enumerate(s["lambda"]))
        tm, dm = tight_metrics(s, pt), default_metrics(s, pd)
        print(f"{s['id']}: nlam={s['lambda'].size} R warnings={s['R_meta']['n_warnings']} "
              f"R def==R def(user lambda): {np.max(np.abs(s['R_def']-s['R_def_user'])):.1e}")
        print(f"  gate1 KKT@1e-14 max={kk:.2e}  KKT@1e-16 max={kt:.2e}  conv@1e-14 all={pk['conv'].all()} "
              f"conv@1e-16 all={pt['conv'].all()} passes py(1e-7)={pd['npass'].sum()} "
              f"R(1e-7)={s['R_meta']['npasses_def']:.0f}")
        print(f"  gate2 rel={tm['rel']:.2e} d_devratio={tm['ddr']:.1e} sign_mismatch={tm['sign_mismatch']} "
              f"zero_leak={tm['zero_leak']:.1e}")
        print(f"  gate3 E={dm['E']:.2e} (max|coef|={dm['maxcoef']:.2f}) py-vs-R(1e-7)={dm['ratio_def']:.2f}E "
              f"py-vs-tight={dm['ratio_tight']:.2f}E mismatches={dm['n_mismatch']}/{dm['n_entries']} "
              f"worst|coef|={dm['worst_mismatch']:.1e} d_devratio={dm['ddr']:.1e}")
        print(f"  gate3[caller tol=1.0*thresh*nulldev, not adopted] py-vs-R(1e-7)={hm['ratio_def']:.2f}E "
              f"py-vs-tight={hm['ratio_tight']:.2f}E abs={hm['py_vs_def']:.1e} "
              f"mismatches={hm['n_mismatch']} worst|coef|={hm['worst_mismatch']:.1e} "
              f"passes py={ph['npass'].sum()} R={s['R_meta']['npasses_def']:.0f}")


if __name__ == "__main__":
    report()
