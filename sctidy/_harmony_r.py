"""Pure-Python port of R harmony 2.1.0 ``RunHarmony`` (private).

Source followed: harmony 2.1.0 (``R/ui.R`` ``RunHarmony.default``, ``R/utils.R``
``harmonize``, ``src/harmony.cpp``, ``src/utils.cpp``) built with the default
``SCALAR=float`` and without OpenMP, linked against RcppArmadillo 15.8.0-1.

Reproduced exactly:

* the algorithm and its control flow: k-means++-style seeding, 10 single-step
  Armadillo ``kmeans(..., keep_existing, 1)`` refinements, blockwise online
  soft-cluster updates in a shuffled cell order, the objective, both
  convergence rules (including the overlapping k-means window), the MOE ridge
  correction with its arrowhead inverse, the batch-support filter
  (``batch.prop.cutoff``) and the accumulation of corrections across clusters;
* the random stream: R ``set.seed`` + Mersenne-Twister ``unif_rand`` consumed in
  the same order and the same way as RcppArmadillo's R-backed RNG
  (``randu`` -> ``float(runif(0, 1))``; ``shuffle`` -> ``int(runif(0, RAND_MAX))``
  keys sorted ascending);
* single-precision (float32) state, including sequential float accumulation
  where harmony uses its own loop (``my_accu``) and Armadillo's k-means sums.

Not bitwise: matrix products and BLAS-backed reductions run on NumPy's BLAS,
whose float32 summation order differs from R's BLAS, so results agree to
float32 rounding rather than bit-for-bit.
"""
import numpy as np

from sctidy._r_random import _RUnif

__all__ = []

VERSION = '2.1.0'

_F = np.float32
_RAND_MAX = 2147483647
_FLT_MIN_LOG = np.log(np.finfo(np.float32).tiny, dtype=np.float32)
_FLT_MAX_LOG = np.log(np.finfo(np.float32).max, dtype=np.float32)


class _ArmaRng:
    """RcppArmadillo ``arma_rng_alt`` on top of R ``unif_rand``."""

    def __init__(self, unif):
        self.unif = unif

    def randu_f32(self, n):
        # randu fill: eT(Rf_runif(0, 1)); unif_rand already lies in (0, 1).
        return self.unif.many(n).astype(np.float32)

    def randi_max(self, n):
        # randi fill with (a, b) == (0, RAND_MAX): static_cast<int>(Rf_runif(0, RAND_MAX))
        return np.floor(_RAND_MAX * self.unif.many(n)).astype(np.int64)

    def randi_range(self, a, b):
        length = b - a + 1
        scale = float(length) / float(_RAND_MAX)
        v = int(float(_RAND_MAX * self.unif()) * scale) + a
        return min(b, v)

    def shuffle_order(self, n):
        keys = self.randi_max(n)
        # std::sort on (key, index) packets comparing keys only; ties (two equal
        # 31-bit keys) are rare and resolved here by original position.
        return np.argsort(keys, kind='stable')


def _accu(x):
    """harmony ``my_accu``: sequential float32 sum in column-major order."""
    flat = np.asarray(x, dtype=_F).ravel(order='F')
    if flat.size == 0:
        return _F(0)
    return np.cumsum(flat, dtype=_F)[-1]


def _rowsum_seq(x):
    """Armadillo ``sum(X, 1)``: columns added one after another."""
    if x.shape[1] == 0:
        return np.zeros(x.shape[0], dtype=_F)
    return np.cumsum(x, axis=1, dtype=_F)[:, -1]


def _colsum_acc2(x):
    """Armadillo ``sum(X, 0)``: per column, even/odd accumulators then combined."""
    even = np.cumsum(x[0::2], axis=0, dtype=_F)[-1]
    if x.shape[0] > 1:
        odd = np.cumsum(x[1::2], axis=0, dtype=_F)[-1]
        return (even + odd).astype(_F)
    return even.astype(_F)


def _normalise_l2(x):
    norms = np.sqrt(np.einsum('ij,ij->j', x.astype(np.float64), x.astype(np.float64))).astype(_F)
    safe = np.where(norms != 0, norms, _F(1))
    return (x / safe[None, :]).astype(_F)


def _normalise_l1(x):
    norms = _colsum_acc2(np.abs(x))
    safe = np.where(norms != 0, norms, _F(1))
    return (x / safe[None, :]).astype(_F)


def _trunc_log(x):
    out = np.empty_like(x)
    tiny = x <= np.finfo(np.float32).tiny
    big = np.isinf(x)
    mid = ~(tiny | big)
    out[mid] = np.log(x[mid])
    out[tiny] = _FLT_MIN_LOG
    out[big] = _FLT_MAX_LOG
    return out


def _sqdist_acc2(X, M):
    """Armadillo gmm ``distance<eT,1>`` for every (cell, mean) pair.

    X: N x d, M: K x d, float32. Two accumulators over even/odd dimensions.
    """
    n, d = X.shape
    k = M.shape[0]
    acc1 = np.zeros((n, k), dtype=_F)
    acc2 = np.zeros((n, k), dtype=_F)
    i = 0
    while i + 1 < d:
        ti = X[:, i, None] - M[None, :, i]
        tj = X[:, i + 1, None] - M[None, :, i + 1]
        acc1 += ti * ti
        acc2 += tj * tj
        i += 2
    if i < d:
        ti = X[:, i, None] - M[None, :, i]
        acc1 += ti * ti
    return acc1 + acc2


def _kmeans_step(means, X, rng):
    """One ``arma::kmeans(means, X, K, keep_existing, 1)`` iteration (no OpenMP).

    means: K x d, X: N x d (both float32). Returns the new K x d means.
    """
    n = X.shape[0]
    k, d = means.shape
    dist = _sqdist_acc2(X, means)
    best = np.argmin(dist, axis=1)                       # strict '<': first minimum wins
    acc = np.zeros((k, d), dtype=_F)
    np.add.at(acc, best, X)                              # sequential, in cell order
    hefts = np.bincount(best, minlength=k)
    last = np.zeros(k, dtype=np.int64)
    last[best] = np.arange(n)                            # last assignment wins
    new = np.zeros((k, d), dtype=_F)
    live = hefts >= 1
    new[live] = acc[live] / hefts[live, None].astype(_F)
    dead = np.flatnonzero(hefts == 0)
    if dead.size:
        live2 = np.sort(np.flatnonzero(hefts >= 2))[::-1]
        if live2.size == 0:
            raise RuntimeError('Clustering failed')
        count = 0
        for g in dead:
            if count < live2.size:
                lg = live2[count]
                count += 1
                if lg == g:
                    raise RuntimeError('Clustering failed')
                proposed = last[lg]
            else:
                proposed = rng.randi_range(0, n - 1)
            new[g] = X[proposed]
    if not np.isfinite(new).all():
        raise RuntimeError('Clustering failed')
    return new


def _kmeans_centers(Z, K, rng):
    """harmony ``kmeans_centers``: Z is d x N float32; returns d x K centroids."""
    d, n = Z.shape
    seeds = rng.randu_f32(K)
    idx = np.floor(seeds * _F(n - 1)).astype(np.int64)
    Y = Z[:, idx].copy()
    used = set()
    for i in range(K):
        proj = (Y[:, i] @ Z).astype(_F)
        distances = np.abs(_F(2) * (_F(1) - proj)).astype(_F)
        rn = rng.randu_f32(n)
        with np.errstate(divide='ignore', invalid='ignore'):
            prob = (-np.log(rn) / distances).astype(_F)
        index = int(np.argmin(prob))
        while index in used:
            prob[index] = np.max(prob)
            index = int(np.argmin(prob))
        used.add(index)
        Y[:, i] = Z[:, index]
    X = np.ascontiguousarray(Z.T)
    means = np.ascontiguousarray(Y.T)
    for _ in range(10):
        means = _kmeans_step(means, X, rng)
    return np.ascontiguousarray(means.T)


def _my_ceil(num):
    num = _F(num)
    inum = int(num)
    return inum if num == _F(inum) else inum + 1


class _Harmony:
    def __init__(self, Z, codes, b_vec, sigma, theta, lambda_vec, alpha, max_iter_kmeans,
                 epsilon_kmeans, epsilon_harmony, K, block_size, batch_prop_cutoff):
        self.d, self.N = Z.shape
        self.K = int(K)
        self.B = int(sum(b_vec))
        self.b_vec = list(b_vec)
        self.codes = codes                                   # list of per-covariate global row ids (N,)
        self.Z_orig = np.asarray(Z, dtype=_F)
        self.Z_corr = _normalise_l2(self.Z_orig)
        phi = np.zeros((self.B, self.N), dtype=_F)
        for c in codes:
            phi[c, np.arange(self.N)] = 1
        self.Phi = phi
        self.index = [np.flatnonzero(phi[b]) for b in range(self.B)]
        self.batch_sizes = phi.sum(axis=1, dtype=np.float64).astype(_F)
        self.Pr_b = (self.batch_sizes / _F(self.N)).astype(_F)
        self.eps_kmeans = _F(epsilon_kmeans)
        self.eps_harmony = _F(epsilon_harmony)
        self.lambda_estimation = lambda_vec is None
        self.lam = None if lambda_vec is None else np.asarray(lambda_vec, dtype=_F)
        self.sigma = np.asarray(sigma, dtype=_F)
        if self.N < 6:
            raise ValueError('Refusing to run with less than 6 cells')
        self.block_size = _F(0.2) if self.N < 40 else _F(block_size)
        self.bounds = np.cumsum(self.b_vec)
        self.theta = np.asarray(theta, dtype=_F)
        self.max_iter_kmeans = int(max_iter_kmeans)
        self.alpha = _F(alpha)
        self.cutoff = _F(batch_prop_cutoff)
        self.window = 3
        self.obj_kmeans, self.obj_dist, self.obj_entropy, self.obj_cross = [], [], [], []
        self.obj_harmony, self.kmeans_rounds = [], []

    # -- soft assignment helpers -------------------------------------------------
    def _assign_from_Y(self):
        self.dist = (_F(2) * (_F(1) - (self.Y.T @ self.Z_corr).astype(_F))).astype(_F)
        R = np.exp((-self.dist) / self.sigma[:, None]).astype(_F)
        self.R = (R / _colsum_acc2(R)[None, :]).astype(_F)
        self.E = np.outer(_rowsum_seq(self.R), self.Pr_b).astype(_F)
        self.O = (self.R @ self.Phi.T).astype(_F)

    def init_cluster(self, rng):
        self.Y = _normalise_l2(_kmeans_centers(self.Z_corr, self.K, rng))
        self._assign_from_Y()
        self.compute_objective()
        self.obj_harmony.append(self.obj_kmeans[-1])

    def compute_objective(self):
        norm_const = _F(2000) / _F(self.N)
        kmeans_error = _accu(self.R * self.dist)
        entropy = _accu(self.R * _trunc_log(self.R) * self.sigma[:, None])
        ratio = np.log((self.O + self.E + _F(1)) / ((_F(2) * self.E) + _F(1))).astype(_F)
        weights = ((self.theta[None, :] * ratio).astype(_F) @ self.Phi).astype(_F)
        cross = _accu((self.R * self.sigma[:, None]).astype(_F) * weights)
        self.obj_kmeans.append(_F(_F(_F(kmeans_error + entropy) + cross) * norm_const))
        self.obj_dist.append(_F(kmeans_error * norm_const))
        self.obj_entropy.append(_F(entropy * norm_const))
        self.obj_cross.append(_F(cross * norm_const))

    def check_convergence(self, kind):
        if kind == 0:
            old = _F(0)
            new = _F(0)
            n = len(self.obj_kmeans)
            for i in range(self.window):
                old = _F(old + self.obj_kmeans[n - 2 - i])
                new = _F(new + self.obj_kmeans[n - 1 - i])
            return bool(_F(abs(_F(old - new)) / abs(old)) < self.eps_kmeans)
        old = self.obj_harmony[-2]
        new = self.obj_harmony[-1]
        return bool(_F(_F(old - new) / abs(old)) < self.eps_harmony)

    def cluster(self, rng):
        if len(self.obj_harmony) != 1:
            self.Z_corr = _normalise_l2(self.Z_corr)
            self._assign_from_Y()
        it = 0
        while it < self.max_iter_kmeans:
            self.update_R(rng)
            self.compute_objective()
            if it > self.window and self.check_convergence(0):
                it += 1
                break
            it += 1
        self.kmeans_rounds.append(it)
        self.obj_harmony.append(self.obj_kmeans[-1])

    def update_R(self, rng):
        N = self.N
        order = rng.shuffle_order(N)
        n_blocks = int(_my_ceil(_F(1.0 / float(self.block_size))))
        cells_per_block = int(_F(_F(N) * self.block_size))
        R = self.R[:, order]
        dist = self.dist[:, order]
        codes = [c[order] for c in self.codes]
        phi_t = self.Phi[:, order].T
        for i in range(n_blocks):
            lo = i * cells_per_block
            hi = N - 1 if i == n_blocks - 1 else (i + 1) * cells_per_block - 1
            sl = slice(lo, hi + 1)
            Rc = R[:, sl]
            pt = phi_t[sl]
            self.E = (self.E - np.outer(_rowsum_seq(Rc), self.Pr_b).astype(_F)).astype(_F)
            self.O = (self.O - (Rc @ pt).astype(_F)).astype(_F)
            Rc = np.exp((-dist[:, sl]) / self.sigma[:, None]).astype(_F)
            Rc = _normalise_l1(Rc)
            ratio = ((_F(2) * self.E + _F(1)) / (self.O + self.E + _F(1))).astype(_F)
            diversity = np.power(ratio, self.theta[None, :]).astype(_F)
            for c in codes:
                Rc = (Rc * diversity[:, c[sl]]).astype(_F)
            Rc = _normalise_l1(Rc)
            self.E = (self.E + np.outer(_rowsum_seq(Rc), self.Pr_b).astype(_F)).astype(_F)
            self.O = (self.O + (Rc @ pt).astype(_F)).astype(_F)
            R[:, sl] = Rc
        reverse = np.empty(N, dtype=np.int64)
        reverse[order] = np.arange(N)
        self.R = R[:, reverse]
        self.dist = dist[:, reverse]

    def _lambda_diag(self, k, keep):
        if self.lambda_estimation:
            return np.concatenate([[_F(0)], (self.E[k, keep] * self.alpha).astype(_F)]).astype(_F)
        return np.concatenate([[_F(0)], self.lam[np.asarray(keep) + 1]]).astype(_F)

    def moe_correct_ridge(self):
        self.Z_corr = self.Z_orig.copy()
        sizes = self.batch_sizes
        n_cov = len(self.b_vec)
        for k in range(self.K):
            avg = (self.O[k] / sizes).astype(_F)
            cov_levels = [0] * n_cov
            cov = 0
            for b in range(self.B):
                if not b < self.bounds[cov]:
                    cov += 1
                if avg[b] > self.cutoff:
                    cov_levels[cov] += 1
            keep = []
            cov = 0
            for b in range(self.B):
                if cov < n_cov and not b < self.bounds[cov]:
                    cov += 1
                if avg[b] > self.cutoff and cov_levels[cov] > 1:
                    keep.append(b)
            if len(keep) == self.B:
                cols = np.arange(self.N)
            else:
                if sum(1 for lv in cov_levels if lv > 1) == 0:
                    continue
                cols = np.unique(np.concatenate([self.index[b] for b in keep]))
            keep = np.asarray(keep, dtype=np.int64)
            local = np.full(self.N, -1, dtype=np.int64)
            local[cols] = np.arange(cols.size)
            index = [local[self.index[b]] for b in keep]
            rk = self.R[k, cols].astype(_F)
            nb = keep.size
            # Phi_moe (nb+1 x n) times diag(Rk) times Phi_moe^T: sums of Rk over the
            # intercept and over each kept batch (sequential in ascending cell order).
            phi_cov = np.zeros((nb + 1, nb + 1), dtype=_F)
            phi_rows = [np.ones(cols.size, dtype=bool)] + [np.isin(np.arange(cols.size), idx) for idx in index]
            for a in range(nb + 1):
                for c in range(nb + 1):
                    mask = phi_rows[a] & phi_rows[c]
                    phi_cov[a, c] = _accu(rk[mask]) if mask.any() else _F(0)
            phi_cov[np.diag_indices(nb + 1)] += self._lambda_diag(k, keep)
            if n_cov > 1:
                inv = np.linalg.inv(phi_cov).astype(_F)
            else:
                ac = (-phi_cov[0]).astype(_F)
                ac[0] = 1
                b0 = phi_cov[0, 0]
                bb = (_F(1) / np.diag(phi_cov)).astype(_F)
                bb[0] = 0
                u = _F(b0 - _accu(np.square(ac) * bb))
                ac_b = (ac * bb).astype(_F)
                ac_b[0] = 1
                inv = ((_F(1) / u) * np.outer(ac_b, ac_b)).astype(_F)
                inv[np.diag_indices(nb + 1)] += bb
            z_tmp = (self.Z_orig[:, cols] * rk[None, :]).astype(_F)
            W = np.outer(inv[:, 0], _rowsum_seq(z_tmp)).astype(_F)
            for j, idx in enumerate(index):
                W = (W + np.outer(inv[:, j + 1], _rowsum_seq(z_tmp[:, idx]))).astype(_F)
            self.Y[:, k] = W[0]
            W[0] = 0
            # Z_corr -= W^T Phi_Rk: per cell, the kept-batch rows it belongs to, in row order.
            delta = np.zeros((self.d, cols.size), dtype=_F)
            for j, idx in enumerate(index):
                delta[:, idx] = (delta[:, idx] + W[j + 1][:, None] * rk[None, idx]).astype(_F)
            self.Z_corr[:, cols] = (self.Z_corr[:, cols] - delta).astype(_F)
        self.Y = _normalise_l2(self.Y)


def run_harmony_r(Z, batches, *, random_seed=None, unif=None, theta=None, sigma=0.1, lambda_=None,
                  nclust=None, max_iter=10, early_stop=True, alpha=0.2, tau=0.0, block_size=0.05,
                  max_iter_cluster=4, epsilon_cluster=1e-3, epsilon_harmony=1e-2,
                  batch_prop_cutoff=1e-5):
    """R ``harmony::RunHarmony(data_mat, meta_data, vars_use, ...)`` (harmony 2.1.0).

    Z: cells x dims embedding. batches: list of per-cell label arrays, one per
    variable in ``vars_use`` order; levels are ordered like R ``as.factor`` in the
    C locale (sorted unique values). Either ``random_seed`` (``set.seed``) or an
    existing ``_RUnif`` stream must be given. Defaults are ``RunHarmony`` /
    ``harmony_options()`` defaults; Seurat's ``HarmonyIntegration`` overrides
    ``max_iter_cluster=20`` and ``epsilon_cluster=1e-5``.

    Returns a dict with ``embedding`` (cells x dims float64, converted from the
    float32 state like ``getZcorr``) and diagnostics.
    """
    Z = np.asarray(Z, dtype=np.float64)
    if Z.ndim != 2:
        raise ValueError('Z must be a 2D cells x dims array')
    n = Z.shape[0]
    if unif is None:
        if random_seed is None:
            raise ValueError('random_seed or unif is required (R set.seed(NULL) is not reproducible)')
        unif = _RUnif(random_seed)
    rng = _ArmaRng(unif)
    if nclust is None:
        nclust = min(int(_r_round(n / 30)), 100)
    n_var = len(batches)
    theta = [2.0] * n_var if theta is None else list(np.atleast_1d(theta).astype(float))
    if len(theta) != n_var:
        raise ValueError('Please specify theta for each variable')
    sigma = np.atleast_1d(np.asarray(sigma, dtype=float))
    if sigma.size == 1 and nclust > 1:
        sigma = np.repeat(sigma, nclust)
    codes, b_vec, n_b, offset, all_levels = [], [], [], 0, []
    for labels in batches:
        labels = np.asarray(labels)
        if labels.ndim != 1 or labels.shape[0] != n:
            raise ValueError('number of labels do not correspond to number of samples in data matrix')
        if labels.dtype.kind not in 'iuf':
            labels = labels.astype(str)                     # code-point order == C-locale byte order
        levels, inverse = np.unique(labels, return_inverse=True)
        all_levels.append(levels)
        codes.append(inverse.astype(np.int64) + offset)
        b_vec.append(levels.size)
        n_b.append(np.bincount(inverse, minlength=levels.size).astype(float))
        offset += levels.size
    n_b = np.concatenate(n_b)
    if lambda_ is None:
        lambda_vec = None
    else:
        lam = np.atleast_1d(np.asarray(lambda_, dtype=float))
        if not (lam > 0).all():
            raise ValueError('Provided lambdas must be positive')
        if lam.size == 1:
            lambda_vec = np.concatenate([[0.0], np.repeat(lam[0], sum(b_vec))])
        elif lam.size == n_var:
            lambda_vec = np.concatenate([[0.0], np.repeat(lam, b_vec)])
        else:
            raise ValueError('one lambda per covariate is required')
    theta_vec = np.repeat(np.asarray(theta, dtype=float), b_vec)
    with np.errstate(divide='ignore', over='ignore'):
        theta_vec = theta_vec * (1 - np.exp(-(n_b / (nclust * float(tau))) ** 2))
    obj = _Harmony(Z.T, codes, b_vec, sigma, theta_vec, lambda_vec, alpha, max_iter_cluster,
                   epsilon_cluster, epsilon_harmony if early_stop else -np.inf, nclust, block_size,
                   batch_prop_cutoff)
    obj.init_cluster(rng)
    converged = False
    n_iter = 0
    for _ in range(int(max_iter)):
        n_iter += 1
        obj.cluster(rng)
        obj.moe_correct_ridge()
        if obj.check_convergence(1):
            converged = True
            break
    return dict(embedding=obj.Z_corr.T.astype(np.float64), n_iter=n_iter, converged=converged,
                nclust=int(nclust), kmeans_rounds=list(obj.kmeans_rounds), levels=all_levels,
                objective_harmony=np.asarray(obj.obj_harmony, dtype=np.float64),
                R=obj.R, Y=obj.Y)


def _r_round(x):
    """R ``round`` (IEEE round-half-even for exactly representable halves)."""
    return float(np.round(x))
