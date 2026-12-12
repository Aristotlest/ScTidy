"""Exact ports: R 4.6.2 ``stats::nlminb`` (PORT) and glmGamPoi 1.26.0 ``overdispersion_mle``.

Live R oracles (pinned ``Rscript``; skipped by the conftest guard when R is absent):
``nlminb`` on 27 one-dimensional bounded objectives, glmGamPoi ``overdispersion_mle`` on
240 synthetic genes, and the sctransform v2 per-bin ``glm_gp(~ 1, offset)`` raw fit on
600 genes (two 500-gene bins).  All comparisons are bitwise (``==`` on doubles, exact
iteration / evaluation counts and messages).  The opt-in Visium test replays the R
inputs captured inside sctransform 0.4.3 v2 step 1 (2000 genes, 2695 spots).
"""
from tests import _paths
import math
import os
from pathlib import Path
import subprocess
import warnings

import numpy as np
import pytest
from scipy import sparse

from tests import r_oracle_switch
from sctidy._kernels import glmgampoi_overdisp as od
from sctidy._r.nlminb import nlminb
from sctidy._kernels.sct_glmgampoi_pipeline import _fit_depth_offset_model


def _rscript(tmp_path, name, code, *args, timeout=600):
    script = tmp_path/name
    script.write_text(code)
    proc = subprocess.run([_paths.RSCRIPT, '--vanilla', str(script), *map(str, args)],
                          capture_output=True, text=True, timeout=timeout)
    assert proc.returncode == 0, proc.stderr
    return proc


def _hex(text):
    special = {'NA': math.nan, 'NaN': math.nan, 'Inf': math.inf, '-Inf': -math.inf}
    return special[text] if text in special else float.fromhex(text)


def _hexvec(text):
    return np.array([_hex(t) for t in text.split(',')]) if text else np.zeros(0)


# ---------------------------------------------------------------------------
# nlminb: identical objective arithmetic on both sides (+ - * / exp log sqrt)
# ---------------------------------------------------------------------------
NLMINB_R = r'''
stopifnot(getRversion() == "4.6.2")
cases <- list(
  quad_h    = list(f=function(x) (x-3)*(x-3), g=function(x) 2*(x-3), h=function(x) 2, s=0, lo=-10, up=10),
  quad_g    = list(f=function(x) (x-3)*(x-3), g=function(x) 2*(x-3), h=NULL, s=0, lo=-10, up=10),
  upper_h   = list(f=function(x) (x-20)*(x-20), g=function(x) 2*(x-20), h=function(x) 2, s=0, lo=-10, up=10),
  upper_g   = list(f=function(x) (x-20)*(x-20), g=function(x) 2*(x-20), h=NULL, s=0, lo=-10, up=10),
  atlow_h   = list(f=function(x) x, g=function(x) 1, h=function(x) 0, s=-10, lo=-10, up=10),
  atlow_g   = list(f=function(x) x, g=function(x) 1, h=NULL, s=-10, lo=-10, up=10),
  atlow2_g  = list(f=function(x) 3*x+1, g=function(x) 3, h=NULL, s=-2, lo=-2, up=7),
  flat_h    = list(f=function(x) 5, g=function(x) 0, h=function(x) 0, s=1, lo=-10, up=10),
  flat_g    = list(f=function(x) 5, g=function(x) 0, h=NULL, s=1, lo=-10, up=10),
  tiny_h    = list(f=function(x) 1e-20*x*x, g=function(x) 2e-20*x, h=function(x) 2e-20, s=1, lo=-10, up=10),
  iter3_h   = list(f=function(x) (x*x-2)*(x*x-2), g=function(x) 4*x*(x*x-2), h=function(x) 12*x*x-4, s=10, lo=-50, up=50, ctl=list(iter.max=3)),
  iter3_g   = list(f=function(x) (x*x-2)*(x*x-2), g=function(x) 4*x*(x*x-2), h=NULL, s=10, lo=-50, up=50, ctl=list(iter.max=3)),
  eval3_g   = list(f=function(x) (x*x-2)*(x*x-2), g=function(x) 4*x*(x*x-2), h=NULL, s=10, lo=-50, up=50, ctl=list(eval.max=3)),
  quart_h   = list(f=function(x) (x*x-2)*(x*x-2), g=function(x) 4*x*(x*x-2), h=function(x) 12*x*x-4, s=10, lo=-50, up=50),
  quart_g   = list(f=function(x) (x*x-2)*(x*x-2), g=function(x) 4*x*(x*x-2), h=NULL, s=10, lo=-50, up=50),
  expo_h    = list(f=function(x) exp(x)-2*x, g=function(x) exp(x)-2, h=function(x) exp(x), s=4, lo=-5, up=5),
  expo_g    = list(f=function(x) exp(x)-2*x, g=function(x) exp(x)-2, h=NULL, s=4, lo=-5, up=5),
  logq_h    = list(f=function(x) log(1+x*x), g=function(x) 2*x/(1+x*x), h=function(x) (2-2*x*x)/((1+x*x)*(1+x*x)), s=0.9, lo=-30, up=30),
  logq_g    = list(f=function(x) log(1+x*x), g=function(x) 2*x/(1+x*x), h=NULL, s=7, lo=-30, up=30),
  nonc_h    = list(f=function(x) -x*x+x*x*x*x/10, g=function(x) -2*x+4*x*x*x/10, h=function(x) -2+12*x*x/10, s=0.1, lo=-5, up=5),
  sqrtabs_g = list(f=function(x) sqrt(abs(x)), g=function(x) if (x>0) 0.5/sqrt(x) else if (x<0) -0.5/sqrt(-x) else 0, h=NULL, s=3, lo=-5, up=5),
  nanreg_h  = list(f=function(x) -log(x)+x, g=function(x) -1/x+1, h=function(x) 1/(x*x), s=0.01, lo=-1, up=5),
  nanreg_g  = list(f=function(x) -log(x)+x, g=function(x) -1/x+1, h=NULL, s=0.01, lo=-1, up=5),
  wide_h    = list(f=function(x) exp(-x)+1e-3*x, g=function(x) -exp(-x)+1e-3, h=function(x) exp(-x), s=0, lo=log(1e-16), up=log(1e16)),
  wide_g    = list(f=function(x) exp(-x)+1e-3*x, g=function(x) -exp(-x)+1e-3, h=NULL, s=0, lo=log(1e-16), up=log(1e16)),
  lowedge_h = list(f=function(x) exp(x)+0.5*x, g=function(x) exp(x)+0.5, h=function(x) exp(x), s=2, lo=log(1e-16), up=log(1e16)),
  lowedge_g = list(f=function(x) exp(x)+0.5*x, g=function(x) exp(x)+0.5, h=NULL, s=2, lo=log(1e-16), up=log(1e16))
)
out <- character()
for (nm in names(cases)) {
  cc <- cases[[nm]]
  ctl <- if (is.null(cc$ctl)) list() else cc$ctl
  r <- suppressWarnings(nlminb(cc$s, cc$f, gradient=cc$g,
         hessian=if (is.null(cc$h)) NULL else function(x) matrix(cc$h(x), 1, 1),
         lower=cc$lo, upper=cc$up, control=ctl))
  out <- c(out, paste(nm, sprintf("%a", r$par), sprintf("%a", r$objective), r$convergence, r$iterations,
                      r$evaluations[1], r$evaluations[2], r$message, sep="\t"))
}
writeLines(out, commandArgs(TRUE)[1])
'''


def _sq_g(x):
    if x > 0:
        return 0.5/math.sqrt(x)
    if x < 0:
        return -0.5/math.sqrt(-x)
    return 0.0


def _rlog(x):
    return math.log(x) if x > 0 else (-math.inf if x == 0 else math.nan)


_E, _L = math.exp, math.log
NLMINB_CASES = {
    'quad_h': (lambda x: (x-3)*(x-3), lambda x: 2*(x-3), lambda x: 2.0, 0, -10, 10, None),
    'quad_g': (lambda x: (x-3)*(x-3), lambda x: 2*(x-3), None, 0, -10, 10, None),
    'upper_h': (lambda x: (x-20)*(x-20), lambda x: 2*(x-20), lambda x: 2.0, 0, -10, 10, None),
    'upper_g': (lambda x: (x-20)*(x-20), lambda x: 2*(x-20), None, 0, -10, 10, None),
    'atlow_h': (lambda x: x, lambda x: 1.0, lambda x: 0.0, -10, -10, 10, None),
    'atlow_g': (lambda x: x, lambda x: 1.0, None, -10, -10, 10, None),
    'atlow2_g': (lambda x: 3*x+1, lambda x: 3.0, None, -2, -2, 7, None),
    'flat_h': (lambda x: 5.0, lambda x: 0.0, lambda x: 0.0, 1, -10, 10, None),
    'flat_g': (lambda x: 5.0, lambda x: 0.0, None, 1, -10, 10, None),
    'tiny_h': (lambda x: 1e-20*x*x, lambda x: 2e-20*x, lambda x: 2e-20, 1, -10, 10, None),
    'iter3_h': (lambda x: (x*x-2)*(x*x-2), lambda x: 4*x*(x*x-2), lambda x: 12*x*x-4, 10, -50, 50, {'iter.max': 3}),
    'iter3_g': (lambda x: (x*x-2)*(x*x-2), lambda x: 4*x*(x*x-2), None, 10, -50, 50, {'iter.max': 3}),
    'eval3_g': (lambda x: (x*x-2)*(x*x-2), lambda x: 4*x*(x*x-2), None, 10, -50, 50, {'eval.max': 3}),
    'quart_h': (lambda x: (x*x-2)*(x*x-2), lambda x: 4*x*(x*x-2), lambda x: 12*x*x-4, 10, -50, 50, None),
    'quart_g': (lambda x: (x*x-2)*(x*x-2), lambda x: 4*x*(x*x-2), None, 10, -50, 50, None),
    'expo_h': (lambda x: _E(x)-2*x, lambda x: _E(x)-2, lambda x: _E(x), 4, -5, 5, None),
    'expo_g': (lambda x: _E(x)-2*x, lambda x: _E(x)-2, None, 4, -5, 5, None),
    'logq_h': (lambda x: _L(1+x*x), lambda x: 2*x/(1+x*x), lambda x: (2-2*x*x)/((1+x*x)*(1+x*x)), 0.9, -30, 30, None),
    'logq_g': (lambda x: _L(1+x*x), lambda x: 2*x/(1+x*x), None, 7, -30, 30, None),
    'nonc_h': (lambda x: -x*x+x*x*x*x/10, lambda x: -2*x+4*x*x*x/10, lambda x: -2+12*x*x/10, 0.1, -5, 5, None),
    'sqrtabs_g': (lambda x: math.sqrt(abs(x)), _sq_g, None, 3, -5, 5, None),
    'nanreg_h': (lambda x: -_rlog(x)+x, lambda x: -1/x+1, lambda x: 1/(x*x), 0.01, -1, 5, None),
    'nanreg_g': (lambda x: -_rlog(x)+x, lambda x: -1/x+1, None, 0.01, -1, 5, None),
    'wide_h': (lambda x: _E(-x)+1e-3*x, lambda x: -_E(-x)+1e-3, lambda x: _E(-x), 0, _L(1e-16), _L(1e16), None),
    'wide_g': (lambda x: _E(-x)+1e-3*x, lambda x: -_E(-x)+1e-3, None, 0, _L(1e-16), _L(1e16), None),
    'lowedge_h': (lambda x: _E(x)+0.5*x, lambda x: _E(x)+0.5, lambda x: _E(x), 2, _L(1e-16), _L(1e16), None),
    'lowedge_g': (lambda x: _E(x)+0.5*x, lambda x: _E(x)+0.5, None, 2, _L(1e-16), _L(1e16), None),
}


_PINNED_MESSAGES = {'X-convergence (3)', 'both X-convergence and relative convergence (5)'}


def test_nlminb_matches_r_bitwise(tmp_path):
    out = tmp_path/'nlminb.tsv'
    _rscript(tmp_path, 'nlminb.R', NLMINB_R, out)
    rows = {p[0]: p for p in (line.rstrip('\n').split('\t') for line in out.read_text().splitlines())}
    assert set(rows) == set(NLMINB_CASES)
    mismatches = []
    for name, (f, g, h, start, lo, up, control) in NLMINB_CASES.items():
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            r = nlminb(start, f, g, h, lower=lo, upper=up, control=control)
        got = (r['par'], r['objective'], r['convergence'], r['iterations'],
               r['evaluations'][0], r['evaluations'][1], r['message'])
        R = rows[name]
        want = (_hex(R[1]), _hex(R[2]), int(R[3]), int(R[4]), int(R[5]), int(R[6]), R[7])
        # With a gradient only, a fit that ends with the parameter pinned at a bound runs
        # DD7DGB with KA < 0, PC <= 0, where R reads NRED uninitialised (see sctidy._r.nlminb):
        # R's message is then 3 or 5 from one R process to the next (seen under pytest-xdist).
        # Every other field stays bitwise.
        pinned = h is None and r['par'] in (lo, up)
        if pinned and got[:6] == want[:6] and {got[6], want[6]} <= _PINNED_MESSAGES:
            continue
        if got != want:
            mismatches.append((name, got, want))
    assert not mismatches, mismatches
    # The oracle covers boundary, flat, budget-limited, false- and non-convergence outcomes.
    messages = {rows[k][7] for k in rows}
    assert {'X-convergence (3)', 'false convergence (8)', 'iteration limit reached without convergence (10)',
            'function evaluation limit reached without convergence (9)'} <= messages, messages


# ---------------------------------------------------------------------------
# glmGamPoi overdispersion_mle, 240 synthetic genes
# ---------------------------------------------------------------------------
MLE_R = r'''
suppressMessages(library(glmGamPoi))
stopifnot(getRversion() == "4.6.2", packageVersion("glmGamPoi") == "1.26.0")
set.seed(7)
h <- function(v) paste(sprintf("%a", v), collapse = ",")
con <- file(commandArgs(TRUE)[1], "w")
writeLines("case\ty\tmu\testimate\titerations\tmessage", con)
gen <- function(i) {
  n <- sample(c(1, 2, 3, 4, 6, 10, 25, 50, 100, 300, 1000), 1)
  kind <- i %% 8
  mu0 <- exp(rnorm(1, -1, 2))
  mu <- mu0 * exp(rnorm(n, 0, 0.7))
  y <- switch(kind + 1,
    rpois(n, mu),                                   # Poisson: far-left / flat region
    rnbinom(n, mu = mu, size = exp(rnorm(1, 0, 2))),
    rnbinom(n, mu = mu, size = 1e3),                # near Poisson (flat region)
    rnbinom(n, mu = mu * 20, size = 0.05),          # very overdispersed
    rpois(n, mu) * 0,                               # all zero
    pmax(0, round(mu + rnorm(n, 0, 0.1))),          # underdispersed
    rbinom(n, 1, 0.02) * rpois(n, 200),             # spiky
    rnbinom(n, mu = mu, size = exp(runif(1, -3, 8))))
  if (i %% 5 == 0) mu[sample(n, max(1, n %/% 4))] <- 0
  list(y = y, mu = mu)
}
for (i in 1:240) {
  g <- gen(i)
  fit <- glmGamPoi::overdispersion_mle(g$y, g$mu, model_matrix = NULL, do_cox_reid_adjustment = TRUE,
           global_estimate = FALSE, subsample = FALSE, max_iter = 200, verbose = FALSE)
  writeLines(paste(i, h(g$y), h(g$mu), sprintf("%a", fit$estimate), fit$iterations, fit$message, sep = "\t"), con)
}
close(con)
'''


@pytest.fixture(scope='module')
def mle_cases(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('mle')
    out = tmp/'mle.tsv'
    _rscript(tmp, 'mle.R', MLE_R, out)
    lines = out.read_text().splitlines()
    header = lines[0].split('\t')
    return [dict(zip(header, line.split('\t'))) for line in lines[1:]]


def _compare_mle(cases, backend):
    mismatches, messages, stages = [], {}, {}
    for d in cases:
        y, mu = _hexvec(d['y']), _hexvec(d['mu'])
        res = od.conventional_overdispersion_mle(y, mu, True, 200, backend=backend)
        want = (_hex(d['estimate']), d['iterations'], d['message'])
        got = (res['estimate'], str(res['iterations']), res['message'])
        same = (got[0] == want[0] or (math.isnan(got[0]) and math.isnan(want[0]))) and got[1:] == want[1:]
        if not same:
            mismatches.append((d['case'], got, want))
        messages[d['message']] = messages.get(d['message'], 0)+1
        stages[res['stage']] = stages.get(res['stage'], 0)+1
    return mismatches, messages, stages


def test_overdispersion_mle_synthetic_matches_glmgampoi(mle_cases):
    assert len(mle_cases) == 240
    mismatches, messages, stages = _compare_mle(mle_cases, None)
    assert not mismatches, mismatches[:5]
    # Far-left Poisson boundary, nlminb Hessian and gradient fallbacks and false convergence all occur.
    assert messages.get(od.MSG_FAR_LEFT, 0) > 0, messages
    assert any('false convergence' in m for m in messages), messages
    assert stages.get('nlminb_hessian', 0) > 0 and len(stages) >= 3, stages


@pytest.mark.skipif(od._C_LGAMMA is None, reason='C library lgamma unavailable')
def test_numba_and_python_backends_bitwise(mle_cases):
    pytest.importorskip('numba')
    for d in mle_cases[:120]:
        y, mu = _hexvec(d['y']), _hexvec(d['mu'])
        a = od.conventional_overdispersion_mle(y, mu, True, 200, backend='numba')
        b = od.conventional_overdispersion_mle(y, mu, True, 200, backend='python')
        assert (a['estimate'] == b['estimate'] or (math.isnan(a['estimate']) and math.isnan(b['estimate'])))
        assert (a['iterations'], a['message'], a['stage']) == (b['iterations'], b['message'], b['stage'])
    rng = np.random.default_rng(3)
    Y = rng.negative_binomial(2, 2/(2+np.geomspace(.05, 30, 40)[:, None]*np.ones(60))).astype(float)
    off = od.r_log_offset([math.log10(v) for v in rng.integers(500, 5000, 60).astype(float)])
    f1, f2 = (od.glm_gp_offset_first_fit(Y, off, backend=k) for k in ('numba', 'python'))
    for key in ('disp_init', 'beta_init', 'beta', 'iterations', 'mu', 'gene_means'):
        assert np.array_equal(f1[key], f2[key]), key


# ---------------------------------------------------------------------------
# sctransform v2 raw fit: per-bin glm_gp(~ 1, offset = log(10^log10_umi))
# ---------------------------------------------------------------------------
GLMGP_R = r'''
suppressMessages(library(glmGamPoi))
stopifnot(getRversion() == "4.6.2", packageVersion("glmGamPoi") == "1.26.0")
p <- commandArgs(TRUE)[1]
y <- as.matrix(read.csv(file.path(p, "counts.csv"), header = FALSE))  # genes x cells
# sctransform bins as.matrix(<dgCMatrix>): double storage (matrixStats integer sums differ)
storage.mode(y) <- "double"
log10_umi <- as.numeric(readLines(file.path(p, "log10_umi.txt")))
bins <- ceiling(seq_len(nrow(y)) / 500)
out <- character()
for (b in unique(bins)) {   # sctransform 0.4.3 get_model_pars: one glm_gp per 500-gene bin
  fit <- glm_gp(y[bins == b, , drop = FALSE], design = ~ 1, offset = log(10^log10_umi), size_factors = FALSE)
  out <- c(out, sprintf("%a\t%a\t%a", fit$overdispersions, fit$Beta[, 1], rowMeans(fit$Mu)))
}
writeLines(out, file.path(p, "fit.tsv"))
'''


def test_sct_v2_binned_glm_gp_offset_matches_r(tmp_path):
    rng = np.random.default_rng(1448)
    n, g = 70, 600
    depth_scale = rng.lognormal(0, .5, n)
    mean = np.geomspace(.02, 40, g)
    size = np.where(np.arange(g) % 7 == 0, 1e4, rng.lognormal(.5, 1, g))  # near-Poisson flat genes
    mu = mean[:, None]*depth_scale
    y = rng.negative_binomial(size[:, None], size[:, None]/(size[:, None]+mu))
    y[y.sum(1) == 0, 0] = 1
    log10_umi = np.array([math.log10(v) for v in (y.sum(0)+rng.integers(200, 2000, n)).astype(float)])
    np.savetxt(tmp_path/'counts.csv', y, delimiter=',', fmt='%d')
    (tmp_path/'log10_umi.txt').write_text('\n'.join(v.hex() for v in log10_umi))
    _rscript(tmp_path, 'glmgp.R', GLMGP_R, tmp_path)
    r = np.array([[float.fromhex(t) for t in line.split('\t')]
                  for line in (tmp_path/'fit.tsv').read_text().splitlines()])
    model = _fit_depth_offset_model(sparse.csr_matrix(y.astype(float)), od.r_log_offset(log10_umi))
    assert model['bin_size'] == 500 and len(model['trend_npoints']) == 2
    for k, key in enumerate(('alpha', 'intercept', 'fitted_row_means')):
        assert np.array_equal(model[key], r[:, k]), (key, int((model[key] == r[:, k]).sum()))


# ---------------------------------------------------------------------------
# Opt-in: Visium sctransform v2 step-1 capture (R inputs and outputs captured in R)
# ---------------------------------------------------------------------------
_VISIUM_ALIAS = 'SCT_OVERDISP_VISIUM_CAPTURE'
_VISIUM_PINNED = _paths.VALIDATION_DIR/'batch10-sctransform'/'fix2'/'visium'


def _visium_dir():
    if r_oracle_switch.skip_all():
        return None
    if os.environ.get(_VISIUM_ALIAS):
        return os.environ[_VISIUM_ALIAS]
    return str(_VISIUM_PINNED) if r_oracle_switch.run_all() and _VISIUM_PINNED.exists() else None


_VISIUM = _visium_dir()
FLAT5 = ('ENSMUSG00000019773', 'ENSMUSG00000028016', 'ENSMUSG00000054967',
         'ENSMUSG00000096718', 'ENSMUSG00000114241')


@pytest.mark.skipif(_VISIUM is None or not (Path(_VISIUM or '.')/'cap_res.tsv').exists(),
                    reason=r_oracle_switch.reason(_VISIUM_ALIAS))
def test_visium_step1_overdispersion_capture():
    root = Path(_VISIUM)
    lines = (root/'cap_res.tsv').read_text().splitlines()
    header = lines[0].split('\t'); rows = [dict(zip(header, l.split('\t'))) for l in lines[1:]]
    n, G = int(rows[0]['n']), len(rows)
    Y = np.fromfile(root/'cap_y.bin', dtype='<f8').reshape(G, n)
    MU = np.fromfile(root/'cap_mu.bin', dtype='<f8').reshape(G, n)
    genes = (root/'cap_genes.txt').read_text().split()
    assert G == 2000 and set(FLAT5) <= set(genes)
    mismatches = []
    for k, d in enumerate(rows):
        res = od.conventional_overdispersion_mle(Y[k], MU[k], True, 200)
        if (res['estimate'], str(res['iterations']), res['message']) != (
                float.fromhex(d['estimate']), d['iterations'], d['message']):
            mismatches.append(genes[k])
    assert not mismatches, mismatches[:10]


def test_fixed_mu_uses_fused_multiply_add():
    from sctidy._kernels.sct_glmgampoi_pipeline import _fixed_mu
    icpt = np.array([-7.123456789012345, -3.5])
    lu = np.array([3.9127, 4.4012345678901])
    l10 = math.log(10)
    want = np.array([[math.exp(od._libm_fma(l10, u, a)) for u in lu] for a in icpt])
    assert np.array_equal(_fixed_mu(icpt, lu), want)
    # fma(a, b, c) is the correctly rounded a*b + c.
    assert od._libm_fma(1+2**-30, 1-2**-30, -1.0) == -2.0**-60
