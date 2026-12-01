"""Bit-faithful ``std::mt19937_64`` and aarand 1.1.0 ``standard_uniform<double>``.

``std::mt19937_64`` is the 64-bit Mersenne Twister fixed by the C++ standard
([rand.predef]: w=64, n=312, m=156, r=31, a=0xb5026f5aa96619e9, u=29,
d=0x5555555555555555, s=17, b=0x71d67fffeda60000, t=37, c=0xfff7eee000000000,
l=43, f=6364136223846793005); the standard's check value is the 10000th output
of a default-seeded (5489) engine, 9981545732273789042.

``standard_uniform`` follows aarand 1.1.0 (assorthead 1.8.0, MIT; see
licenses/batchelor/LICENSE-aarand): ``double(eng() - min) * factor`` with
``factor = 1 / (double(max - min) + 1)`` (= 2**-64 in double precision),
redrawn while the result is exactly 1. Python's ``float(int)`` rounds to
nearest-even like the x86-64 ``uint64 -> double`` conversion.
"""

_MASK = (1 << 64) - 1
_N, _M = 312, 156
_MATRIX_A = 0xB5026F5AA96619E9
_UPPER = 0xFFFFFFFF80000000
_LOWER = 0x7FFFFFFF
DEFAULT_SEED = 5489
_FACTOR = 1.0 / (float(_MASK) + 1.0)


class MT19937_64:
    """``std::mt19937_64(seed)``; calling the object returns the next output."""
    __slots__ = ('_mt', '_i')

    def __init__(self, seed=DEFAULT_SEED):
        mt = [0] * _N
        mt[0] = int(seed) & _MASK
        for i in range(1, _N):
            prev = mt[i - 1]
            mt[i] = (6364136223846793005 * (prev ^ (prev >> 62)) + i) & _MASK
        self._mt = mt
        self._i = _N

    def _twist(self):
        mt = self._mt
        for i in range(_N):
            x = (mt[i] & _UPPER) | (mt[(i + 1) % _N] & _LOWER)
            xa = x >> 1
            if x & 1:
                xa ^= _MATRIX_A
            mt[i] = mt[(i + _M) % _N] ^ xa
        self._i = 0

    def __call__(self):
        if self._i >= _N:
            self._twist()
        y = self._mt[self._i]
        self._i += 1
        y ^= (y >> 29) & 0x5555555555555555
        y ^= (y << 17) & 0x71D67FFFEDA60000
        y ^= (y << 37) & 0xFFF7EEE000000000
        y ^= y >> 43
        return y & _MASK


def standard_uniform(eng):
    """aarand ``standard_uniform<double>(eng)`` for a 64-bit engine (min 0)."""
    while True:
        result = float(eng()) * _FACTOR
        if result != 1.0:
            return result
