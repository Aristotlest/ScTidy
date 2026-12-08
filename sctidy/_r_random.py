"""Exact ports of R 4.x ``set.seed`` + ``sample`` / ``sample.int`` (private).

Defaults reproduced: ``RNGkind("Mersenne-Twister", "Inversion", "Rejection")``.
Covered paths (R ``src/main/random.c`` / ``RNG.c`` / ``sort.c``):

* ``sample.int(n, size)`` without replacement and without ``prob``
  (``do_sample`` and, for ``n > 1e7``, the hashed ``do_sample2``);
  ``_sample_int_fast`` is the same ``do_sample`` stream compiled with numba
  for large draws (identical indices and stream consumption);
* ``sample.int(n, size, replace = TRUE)`` without ``prob`` (``R_unif_index``);
* ``sample(x, size, prob = p)`` without replacement (``ProbSampleNoReplace``);
* ``sample(x, size, replace = TRUE, prob = p)`` when Walker's alias method is
  not used (``ProbSampleReplace``; R uses Walker only when more than 200
  entries satisfy ``n * p > 0.1``).

``FixupProb`` (normalise by a sequential sum) and ``revsort`` (heap sort into
descending order, not stable) are reproduced, because both determine which
element a uniform draw selects.
"""
import math

import numpy as np
from scipy.special import ndtri

__all__ = []

_I2_32M1 = 2.328306437080797e-10                              # 1 / (2^32 - 1)


class _RUnif:
    """R ``set.seed(seed)`` + Mersenne-Twister ``unif_rand()`` (R >= 3.6 defaults)."""

    def __init__(self, seed):
        s = int(seed) & 0xFFFFFFFF
        for _ in range(50):                                   # RNG.c Randomize: initial scrambling
            s = (69069 * s + 1) & 0xFFFFFFFF
        key = []
        for _ in range(625):                                  # RNG_Init: dummy[0] (mti) + 624 words
            s = (69069 * s + 1) & 0xFFFFFFFF
            key.append(s)
        self._bg = np.random.MT19937()
        self._bg.state = {'bit_generator': 'MT19937',
                          'state': {'key': np.array(key[1:], dtype=np.uint32), 'pos': 624}}
        self._buf, self._i = np.empty(0), 0

    def _fill(self):
        self._buf = self._bg.random_raw(4096).astype(float) * 2.3283064365386963e-10
        self._i = 0

    def __call__(self):
        if self._i >= len(self._buf):
            self._fill()
        v = self._buf[self._i]
        self._i += 1
        if v <= 0:                                            # fixup(): keep in (0, 1)
            return 0.5 * _I2_32M1
        if 1 - v <= 0:
            return 1 - 0.5 * _I2_32M1
        return v

    def _ensure(self, k):
        """Make at least ``k`` unread raw values available (stream unchanged)."""
        avail = len(self._buf) - self._i
        if avail < k:
            extra = self._bg.random_raw(max(4096, int(k) - avail)).astype(float) * 2.3283064365386963e-10
            self._buf = np.concatenate([self._buf[self._i:], extra])
            self._i = 0

    def peek(self, k):
        """The next ``k`` ``unif_rand()`` values without consuming them."""
        self._ensure(int(k))
        out = self._buf[self._i:self._i + int(k)].copy()
        out[out <= 0] = 0.5 * _I2_32M1
        out[1 - out <= 0] = 1 - 0.5 * _I2_32M1
        return out

    def skip(self, k):
        """Consume ``k`` values previously returned by :meth:`peek`."""
        if k < 0 or self._i + k > len(self._buf):
            raise ValueError('skip beyond peeked values')
        self._i += int(k)

    def many(self, k):
        """``k`` consecutive ``unif_rand()`` values (same stream as ``k`` calls)."""
        out = np.empty(int(k), dtype=float)
        pos = 0
        while pos < k:
            if self._i >= len(self._buf):
                self._fill()
            take = min(int(k) - pos, len(self._buf) - self._i)
            out[pos:pos + take] = self._buf[self._i:self._i + take]
            self._i += take
            pos += take
        out[out <= 0] = 0.5 * _I2_32M1
        out[1 - out <= 0] = 1 - 0.5 * _I2_32M1
        return out

    def index(self, dn):
        """R_unif_index(dn), sample.kind = "Rejection"."""
        if dn <= 0:
            return 0
        bits = int(math.ceil(math.log2(dn)))
        while True:
            v = 0
            for _ in range(0, bits + 1, 16):
                v = 65536 * v + int(math.floor(self() * 65536))
            v &= (1 << bits) - 1
            if dn > v:
                return v


def _r_sample(n, size, seed):
    """0-based indices of R ``set.seed(seed); sample.int(n, size)`` in R's order."""
    return _sample_int(_RUnif(seed), n, size)


def _sample_int(unif, n, size):
    """``sample.int(n, size)`` (no replacement, no prob) on an existing stream."""
    if n > 1e7 and size <= n / 2:                             # sample.int useHash -> do_sample2
        seen, out = set(), []
        while len(out) < size:
            v = unif.index(n)
            if v not in seen:
                seen.add(v)
                out.append(v)
        return np.asarray(out, dtype=np.int64)
    x = np.arange(n, dtype=np.int64)
    out = np.empty(size, dtype=np.int64)
    for i in range(size):                                     # do_sample, replace = FALSE
        j = unif.index(n)
        out[i] = x[j]
        n -= 1
        x[j] = x[n]
    return out


_DO_SAMPLE_KERNEL = None


def _do_sample_kernel():
    """numba kernel continuing ``do_sample`` (replace = FALSE) on a block of uniforms."""
    global _DO_SAMPLE_KERNEL
    if _DO_SAMPLE_KERNEL is None:
        from numba import njit

        @njit(cache=False)
        def kernel(u, n, x, out, i):
            # Draws i.. with current population n; consumes u from 0. An attempt is
            # only taken when all its uniforms are present, so stopping is exact.
            pos = 0
            nu = u.shape[0]
            k = out.shape[0]
            while i < k:
                bits = 0
                while (np.int64(1) << bits) < n:            # = ceil(log2(n)), exact for integers
                    bits += 1
                chunks = bits // 16 + 1                     # rbits: for (n = 0; n <= bits; n += 16)
                mask = (np.int64(1) << bits) - 1
                while True:
                    if pos + chunks > nu:
                        return i, pos, n
                    v = np.int64(0)
                    for c in range(chunks):
                        v = 65536 * v + np.int64(np.floor(u[pos + c] * 65536))
                    pos += chunks
                    v &= mask
                    if n > v:
                        break
                out[i] = x[v]
                n -= 1
                x[v] = x[n]
                i += 1
            return i, pos, n

        _DO_SAMPLE_KERNEL = kernel
    return _DO_SAMPLE_KERNEL


def _sample_int_fast(unif, n, size):
    """``_sample_int`` (same indices, same stream use) with a compiled ``do_sample`` loop.

    The hashed ``do_sample2`` path (``n > 1e7`` and ``size <= n / 2``) stays in
    ``_sample_int``. Uniforms are peeked in blocks and only the consumed ones
    are skipped, so the stream position afterwards equals ``_sample_int``'s.
    """
    n, size = int(n), int(size)
    if size < 0 or size > n:
        raise ValueError('cannot take a sample larger than the population')
    if n > 1e7 and size <= n / 2:
        return _sample_int(unif, n, size)
    kernel = _do_sample_kernel()
    x = np.arange(n, dtype=np.int64)
    out = np.empty(size, dtype=np.int64)
    i, cur = 0, n
    while i < size:
        u = unif.peek(min(1 << 22, 4 * (size - i) + 64))
        i, used, cur = kernel(u, np.int64(cur), x, out, np.int64(i))
        unif.skip(used)
    return out


def _sample_int_replace(unif, n, size):
    """0-based ``sample.int(n, size, replace = TRUE)`` (no prob)."""
    return np.fromiter((unif.index(n) for _ in range(int(size))), dtype=np.int64, count=int(size))


def _fixup_prob(prob, size, replace):
    """R ``FixupProb``: validate and divide by the sequential sum of positives."""
    p = np.array(prob, dtype=float, copy=True)
    if p.ndim != 1:
        raise ValueError('prob must be one-dimensional')
    if not np.isfinite(p).all():
        raise ValueError('NA in probability vector')
    if (p < 0).any():
        raise ValueError('negative probability')
    pos = p > 0
    npos = int(pos.sum())
    if npos == 0 or (not replace and size > npos):
        raise ValueError('too few positive probabilities')
    total = 0.0
    for v in p[pos]:                                          # sequential double sum, as in C
        total += float(v)
    return p / total


def _revsort(a, ib):
    """R ``revsort``: heap sort ``a`` into descending order, permuting ``ib`` alongside."""
    a = [float(v) for v in a]
    ib = [int(v) for v in ib]
    n = len(a)
    if n <= 1:
        return np.asarray(a), np.asarray(ib, dtype=np.int64)
    a.insert(0, 0.0)                                          # 1-based like the C code
    ib.insert(0, 0)
    l = (n >> 1) + 1
    ir = n
    while True:
        if l > 1:
            l -= 1
            ra = a[l]
            ii = ib[l]
        else:
            ra = a[ir]
            ii = ib[ir]
            a[ir] = a[1]
            ib[ir] = ib[1]
            ir -= 1
            if ir == 1:
                a[1] = ra
                ib[1] = ii
                break
        i = l
        j = l << 1
        while j <= ir:
            if j < ir and a[j] > a[j + 1]:
                j += 1
            if ra > a[j]:
                a[i] = a[j]
                ib[i] = ib[j]
                i = j
                j += i
            else:
                j = ir + 1
        a[i] = ra
        ib[i] = ii
    return np.asarray(a[1:]), np.asarray(ib[1:], dtype=np.int64)


def _sample_prob(unif, prob, size):
    """0-based ``sample(seq_along(prob), size, prob = prob)`` (no replacement).

    As in R, ``size < 2`` goes through the with-replacement sampler.
    """
    n = len(prob)
    size = int(size)
    p = _fixup_prob(prob, size, False)
    if size < 2:                                              # do_sample: `replace || k < 2`
        return _sample_prob_replace(unif, p, size)
    p, perm = _revsort(p, np.arange(n))
    ans = np.empty(size, dtype=np.int64)
    total = 1.0
    n1 = n - 1
    for i in range(size):
        rt = total * unif()
        # mass += p[j] sequentially and stop at the first j < n1 with rT <= mass;
        # numpy cumsum accumulates in the same order with the same rounding.
        if n1 > 0:
            mass = np.cumsum(p[:n1])
            j = int(np.searchsorted(mass, rt, side='left'))
        else:
            j = 0
        ans[i] = perm[j]
        total -= p[j]
        p = np.delete(p, j)
        perm = np.delete(perm, j)
        n1 -= 1
    return ans


def _sample_prob_replace(unif, prob, size):
    """0-based ``sample(seq_along(prob), size, replace = TRUE, prob = prob)``, non-Walker path."""
    n = len(prob)
    p = _fixup_prob(prob, int(size), True)
    if int(np.sum(n * p > 0.1)) > 200:
        raise NotImplementedError("R would use Walker's alias sampler here; it is not ported")
    p, perm = _revsort(p, np.arange(n))
    p = np.cumsum(p)                                          # p[i] += p[i - 1]
    draws = unif.many(int(size))
    j = np.searchsorted(p[:n - 1], draws, side='left')        # first j < n - 1 with rU <= p[j]
    return perm[j]


def _sample_prob_certified(unif, prob, size, tau=1e-10):
    """``_sample_prob`` plus a perturbation certificate (same draws, same stream use).

    Returns ``(indices, certificate)``. The certificate states whether every draw
    would select the same element if each weight in ``prob`` were perturbed by a
    relative error of at most ``tau`` (and the sequential sums rounded
    differently). It is used where the weights cannot be reproduced bit-for-bit
    (e.g. an FFT-based density). Each draw's uniform must lie farther than
    ``delta = 4 * tau + 4 * n * 2**-53`` (in normalised mass) from both
    cumulative boundaries of the selected element, and the selected element may
    not belong to a near-tie group (adjacent sorted weights within relative
    ``4 * tau`` but not exactly equal) whose order could differ under the
    perturbation. Exactly equal weights are assumed to be equal in the reference
    too (they arise from equal inputs).
    """
    n = len(prob)
    size = int(size)
    p = _fixup_prob(prob, size, False)
    if size < 2:
        raise ValueError('certified sampling requires size >= 2 (R uses the replacement path otherwise)')
    p, perm = _revsort(p, np.arange(n))
    gap_ok = np.ones(n, dtype=bool)                           # positions safe from near-tie reordering
    diff = p[:-1] - p[1:]
    near = (diff > 0) & (diff <= 4 * tau * p[:-1])
    gap_ok[:-1] &= ~near
    gap_ok[1:] &= ~near
    delta = 4 * tau + 4 * n * 2.0 ** -53
    ans = np.empty(size, dtype=np.int64)
    margins = np.empty(size)
    flags = np.zeros(size, dtype=bool)
    total = 1.0
    n1 = n - 1
    for i in range(size):
        rt = total * unif()
        if n1 > 0:
            mass = np.cumsum(p[:n1])
            j = int(np.searchsorted(mass, rt, side='left'))
        else:
            mass = np.empty(0)
            j = 0
        low = mass[j - 1] if j > 0 else 0.0
        high = mass[j] if j < n1 else np.inf
        margins[i] = min(rt - low, high - rt)
        flags[i] = not gap_ok[j]
        ans[i] = perm[j]
        total -= p[j]
        p = np.delete(p, j)
        perm = np.delete(perm, j)
        gap_ok = np.delete(gap_ok, j)
        n1 -= 1
    certified = bool(np.all(margins > delta) and not flags.any())
    return ans, dict(certified=certified, tau=float(tau), delta=float(delta),
                     min_margin=float(margins.min()), near_tie_draws=int(flags.sum()),
                     draws=size, candidates=n)


# R's default RNG as a pure-Python stream (formerly sc_cell_cycle._RRandom; moved
# unchanged so analysis and plotting modules need not import single-cell modules).
_MT_N, _MT_M = 624, 397


class _RRandom:
    """R's default RNG stream after ``set.seed(seed)`` (R >= 3.6)."""

    def __init__(self, seed):
        s = int(seed) & 0xFFFFFFFF
        for _ in range(50):                       # RNG_Init initial scrambling
            s = (69069 * s + 1) & 0xFFFFFFFF
        state = []
        for _ in range(_MT_N + 1):                # dummy[0] (mti) + mt[624]
            s = (69069 * s + 1) & 0xFFFFFFFF
            state.append(s)
        self._mt = state[1:]
        self._mti = _MT_N                         # FixupSeeds(initial=TRUE)

    def _genrand(self):
        mt = self._mt
        if self._mti >= _MT_N:
            for kk in range(_MT_N):
                y = (mt[kk] & 0x80000000) | (mt[(kk + 1) % _MT_N] & 0x7FFFFFFF)
                mt[kk] = mt[(kk + _MT_M) % _MT_N] ^ (y >> 1) ^ (0x9908B0DF if y & 1 else 0)
            self._mti = 0
        y = mt[self._mti]
        self._mti += 1
        y ^= y >> 11
        y ^= (y << 7) & 0x9D2C5680
        y ^= (y << 15) & 0xEFC60000
        y ^= y >> 18
        return y * 2.3283064365386963e-10

    def unif_rand(self):
        value = self._genrand()
        if value <= 0.0:
            return 0.5 * _I2_32M1
        if 1.0 - value <= 0.0:
            return 1.0 - 0.5 * _I2_32M1
        return value

    def norm_rand(self):
        big = 134217728.0                         # 2^27, R's INVERSION
        u = self.unif_rand()
        u = int(big * u) + self.unif_rand()
        return float(ndtri(u / big))

    def _rbits(self, bits):
        v = 0
        for _ in range(0, bits + 1, 16):
            v = 65536 * v + int(np.floor(self.unif_rand() * 65536))
        return v & ((1 << bits) - 1)

    def _unif_index(self, n):
        if n <= 0:
            return 0
        bits = int(np.ceil(np.log2(n)))
        while True:
            value = self._rbits(bits)
            if n > value:
                return value

    def sample_int(self, n, size):
        """Zero-based positions, as R ``sample.int(n, size)`` without replacement."""
        if size > n:
            raise ValueError('cannot take a sample larger than the population')
        pool = list(range(n))
        out = []
        for _ in range(size):
            j = self._unif_index(n)
            out.append(pool[j])
            n -= 1
            pool[j] = pool[n]
        return out
