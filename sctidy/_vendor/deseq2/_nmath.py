"""R 4.6.2 nmath densities and the normal tail used by the DESeq2 port (private).

Literal ports of ``stirlerr.c`` (``stirlerr``), ``bd0.c`` (``bd0``), ``pgamma.c`` (``logcf``,
``log1pmx``, ``lgamma1p``), ``dbinom.c`` (``dbinom_raw``, log scale), ``dnbinom.c`` (``dnbinom_mu``,
log scale, finite size), ``dnorm.c`` (``dnorm4``, log scale) and ``pnorm.c`` (``pnorm_both``, Cody's
algorithm, non-log upper tail).  ``lgammafn``, ``digamma`` and ``trigamma`` are R's nmath versions
already ported in :mod:`sctidy._kernels.glmgampoi_overdisp`; ``lgamma`` (C library, used by ``stirlerr``) is
glibc's ``lgamma`` called through ctypes, as in that module.

The functions are built twice from one source: plain Python and ``numba.njit`` (see :func:`build`).
"""
import math

_M_LN_2PI = 1.837877066409345483560659472811
_M_LN_SQRT_2PI = 0.918938533204672741780329736406
_M_1_SQRT_2PI = 0.398942280401432677939946059934
_M_SQRT_32 = 5.656854249492380195206754896838
_DBL_MIN = 2.2250738585072014e-308
_DBL_MAX = 1.7976931348623157e308
_DBL_EPSILON = 2.220446049250313e-16
_SCALEFACTOR = 4294967296.0 ** 8                  # SQR(SQR(SQR(2^32))) = 2^256

_S = (0.083333333333333333333, 0.00277777777777777777778, 0.00079365079365079365079365,
      0.000595238095238095238095238, 0.0008417508417508417508417508,
      0.0019175269175269175269175262, 0.0064102564102564102564102561,
      0.029550653594771241830065352, 0.17964437236883057316493850,
      1.3924322169059011164274315, 13.402864044168391994478957,
      156.84828462600201730636509, 2193.1033333333333333333333,
      36108.771253724989357173269, 691472.26885131306710839498,
      15238221.539407416192283370, 382900751.39141414141414141)
_SFERR_HALVES = (0.0, 0.1534264097200273452913848, 0.0810614667953272582196702,
                 0.0548141210519176538961390, 0.0413406959554092940938221,
                 0.03316287351993628748511048, 0.02767792568499833914878929,
                 0.02374616365629749597132920, 0.02079067210376509311152277,
                 0.01848845053267318523077934, 0.01664469118982119216319487,
                 0.01513497322191737887351255, 0.01387612882307074799874573,
                 0.01281046524292022692424986, 0.01189670994589177009505572,
                 0.01110455975820691732662991, 0.010411265261972096497478567,
                 0.009799416126158803298389475, 0.009255462182712732917728637,
                 0.008768700134139385462952823, 0.008330563433362871256469318,
                 0.007934114564314020547248100, 0.007573675487951840794972024,
                 0.007244554301320383179543912, 0.006942840107209529865664152,
                 0.006665247032707682442354394, 0.006408994188004207068439631,
                 0.006171712263039457647532867, 0.005951370112758847735624416,
                 0.005746216513010115682023589, 0.005554733551962801371038690)
_LGAMMA1P_COEFFS = (
    0.3224670334241132182362075833230126e-0, 0.6735230105319809513324605383715000e-1,
    0.2058080842778454787900092413529198e-1, 0.7385551028673985266273097291406834e-2,
    0.2890510330741523285752988298486755e-2, 0.1192753911703260977113935692828109e-2,
    0.5096695247430424223356548135815582e-3, 0.2231547584535793797614188036013401e-3,
    0.9945751278180853371459589003190170e-4, 0.4492623673813314170020750240635786e-4,
    0.2050721277567069155316650397830591e-4, 0.9439488275268395903987425104415055e-5,
    0.4374866789907487804181793223952411e-5, 0.2039215753801366236781900709670839e-5,
    0.9551412130407419832857179772951265e-6, 0.4492469198764566043294290331193655e-6,
    0.2120718480555466586923135901077628e-6, 0.1004322482396809960872083050053344e-6,
    0.4769810169363980565760193417246730e-7, 0.2271109460894316491031998116062124e-7,
    0.1083865921489695409107491757968159e-7, 0.5183475041970046655121248647057669e-8,
    0.2483674543802478317185008663991718e-8, 0.1192140140586091207442548202774640e-8,
    0.5731367241678862013330194857961011e-9, 0.2759522885124233145178149692816341e-9,
    0.1330476437424448948149715720858008e-9, 0.6422964563838100022082448087644648e-10,
    0.3104424774732227276239215783404066e-10, 0.1502138408075414217093301048780668e-10,
    0.7275974480239079662504549924814047e-11, 0.3527742476575915083615072228655483e-11,
    0.1711991790559617908601084114443031e-11, 0.8315385841420284819798357793954418e-12,
    0.4042200525289440065536008957032895e-12, 0.1966475631096616490411045679010286e-12,
    0.9573630387838555763782200936508615e-13, 0.4664076026428374224576492565974577e-13,
    0.2273736960065972320633279596737272e-13, 0.1109139947083452201658320007192334e-13)
_PN_A = (2.2352520354606839287, 161.02823106855587881, 1067.6894854603709582, 18154.981253343561249,
         0.065682337918207449113)
_PN_B = (47.20258190468824187, 976.09855173777669322, 10260.932208618978205, 45507.789335026729956)
_PN_C = (0.39894151208813466764, 8.8831497943883759412, 93.506656132177855979, 597.27027639480026226,
         2494.5375852903726711, 6848.1904505362823326, 11602.651437647350124, 9842.7148383839780218,
         1.0765576773720192317e-8)
_PN_D = (22.266688044328115691, 235.38790178262499861, 1519.377599407554805, 6485.558298266760755,
         18615.571640885098091, 34900.952721145977266, 38912.003286093271411, 19685.429676859990727)
_PN_P = (0.21589853405795699, 0.1274011611602473639, 0.022235277870649807, 0.001421619193227893466,
         2.9112874951168792e-5, 0.02307344176494017303)
_PN_Q = (1.28426009614491121, 0.468238212480865118, 0.0659881378689285515, 0.00378239633202758244,
         7.29751555083966205e-5)


def build(jit, c_lgamma, r_lgammafn):
    """Return a dict of the nmath functions compiled with ``jit`` (identity or ``numba.njit``)."""
    import numpy as np
    S = np.array(_S)
    halves = np.array(_SFERR_HALVES)
    coeffs = np.array(_LGAMMA1P_COEFFS)
    pa, pb, pc, pd, pp, pq = (np.array(v) for v in (_PN_A, _PN_B, _PN_C, _PN_D, _PN_P, _PN_Q))
    ln_2pi = _M_LN_2PI
    ln_sqrt_2pi = _M_LN_SQRT_2PI
    inv_sqrt_2pi = _M_1_SQRT_2PI
    sqrt_32 = _M_SQRT_32
    dbl_min = _DBL_MIN
    dbl_max = _DBL_MAX
    eps_half = _DBL_EPSILON * 0.5
    scalefactor = _SCALEFACTOR

    @jit
    def logcf(x, i, d, eps):
        c1 = 2 * d
        c2 = i + d
        c4 = c2 + d
        a1 = c2
        b1 = i * (c2 - i * x)
        b2 = d * d * x
        a2 = c4 * c2 - b2
        b2 = c4 * b1 - i * b2
        while abs(a2 * b1 - a1 * b2) > abs(eps * b1 * b2):
            c3 = c2 * c2 * x
            c2 += d
            c4 += d
            a1 = c4 * a2 - c3 * a1
            b1 = c4 * b2 - c3 * b1
            c3 = c1 * c1 * x
            c1 += d
            c4 += d
            a2 = c4 * a1 - c3 * a2
            b2 = c4 * b1 - c3 * b2
            if abs(b2) > scalefactor:
                a1 /= scalefactor
                b1 /= scalefactor
                a2 /= scalefactor
                b2 /= scalefactor
            elif abs(b2) < 1 / scalefactor:
                a1 *= scalefactor
                b1 *= scalefactor
                a2 *= scalefactor
                b2 *= scalefactor
        return a2 / b2

    @jit
    def log1pmx(x):
        if x > 1 or x < -0.79149064:
            return math.log1p(x) - x
        r = x / (2 + x)
        y = r * r
        if abs(x) < 1e-2:
            two = 2.0
            return r * ((((two / 9 * y + two / 7) * y + two / 5) * y + two / 3) * y - x)
        return r * (2 * y * logcf(y, 3.0, 2.0, 1e-14) - x)

    @jit
    def lgamma1p(a):
        if abs(a) >= 0.5:
            return r_lgammafn(a + 1)
        lgam = 0.2273736845824652515226821577978691e-12 * logcf(-a / 2, 42.0, 1.0, 1e-14)
        for i in range(39, -1, -1):
            lgam = coeffs[i] - a * lgam
        return (a * lgam - 0.5772156649015328606065120900824024) * a - log1pmx(a)

    @jit
    def _series(n, k):
        nn = n * n
        acc = S[k - 1]
        for j in range(k - 2, -1, -1):
            acc = S[j] - acc / nn
        return acc / n

    @jit
    def stirlerr(n):
        if n <= 23.5:
            nn = n + n
            if n <= 15. and nn == float(int(nn)):
                return halves[int(nn)]
            if n <= 5.25:
                if n >= 1.:
                    l_n = math.log(n)
                    return c_lgamma(n) + n * (1 - l_n) + math.ldexp(l_n - ln_2pi, -1)
                return lgamma1p(n) - (n + 0.5) * math.log(n) + n - ln_sqrt_2pi
            if n > 12.8:
                return _series(n, 7)
            if n > 12.3:
                return _series(n, 8)
            if n > 8.9:
                return _series(n, 9)
            if n > 7.3:
                return _series(n, 11)
            if n > 6.6:
                return _series(n, 13)
            if n > 6.1:
                return _series(n, 15)
            return _series(n, 17)
        if n > 15.7e6:
            return S[0] / n
        if n > 6180:
            return _series(n, 2)
        if n > 205:
            return _series(n, 3)
        if n > 86:
            return _series(n, 4)
        if n > 27:
            return _series(n, 5)
        return _series(n, 6)

    @jit
    def bd0(x, np_):
        if not (abs(x) <= dbl_max) or not (abs(np_) <= dbl_max) or np_ == 0.0:
            return math.nan
        if abs(x - np_) < 0.1 * (x + np_):
            d = x - np_
            v = d / (x + np_)
            if d != 0.0 and v == 0.0:
                x_ = math.ldexp(x, -2)
                n_ = math.ldexp(np_, -2)
                v = (x_ - n_) / (x_ + n_)
            s = math.ldexp(d, -1) * v
            if abs(math.ldexp(s, 1)) < dbl_min:
                return math.ldexp(s, 1)
            ej = x * v
            v *= v
            for j in range(1, 1000):
                ej *= v
                s_ = s
                s += ej / ((j << 1) + 1)
                if s == s_:
                    return math.ldexp(s, 1)
        ratio = x / np_
        if abs(ratio) <= dbl_max:
            lg = math.log(ratio)
        else:
            lg = math.log(x) - math.log(np_)
        if x > np_:
            return x * (lg - 1.) + np_
        return x * lg + np_ - x

    @jit
    def dbinom_raw_log(x, n, p, q):
        if p == 0:
            return 0.0 if x == 0 else -math.inf
        if q == 0:
            return 0.0 if x == n else -math.inf
        if x == 0:
            if n == 0:
                return 0.0
            if p > q:
                return n * math.log(q)
            return n * math.log1p(-p)
        if x == n:
            if p > q:
                return n * math.log1p(-q)
            return n * math.log(p)
        if x < 0 or x > n:
            return -math.inf
        if not (abs(n) <= dbl_max):
            if abs(x) <= dbl_max:
                return -math.inf
            n = dbl_max
        lc = stirlerr(n) - stirlerr(x) - stirlerr(n - x) - bd0(x, n * p) - bd0(n - x, n * q)
        lf = ln_2pi + math.log(x) + math.log1p(-x / n)
        return lc - 0.5 * lf

    @jit
    def dnbinom_mu_log(x, size, mu):
        """dnbinom_mu(x, size, mu, give_log = TRUE) for integer x >= 0 and finite size > 0."""
        if x != x or size != size or mu != mu:
            return x + size + mu
        if mu < 0 or size < 0:
            return math.nan
        if x < 0 or not (abs(x) <= dbl_max):
            return -math.inf
        if x == 0 and size == 0:
            return 0.0
        if x == 0:
            if size < mu:
                return size * math.log(size / (size + mu))
            return size * math.log1p(-mu / (size + mu))
        if x < 1e-10 * size:
            if size < mu:
                p = math.log(size / (1 + size / mu))
            else:
                p = math.log(mu / (1 + mu / size))
            if x < math.sqrt(dbl_max):
                xx2s = math.ldexp(x * (x - 1), -1) / size
            else:
                xx2s = x * (math.ldexp(x, -1) / size)
            return x * p - mu - lgamma1p(x) + math.log1p(xx2s)
        if x < size:
            p = math.log1p(-x / (size + x))
        else:
            p = math.log(size / (size + x))
        ans = dbinom_raw_log(size, x + size, size / (size + mu), mu / (size + mu))
        return p + ans

    @jit
    def dnorm_log(x, mu, sigma):
        if x != x or mu != mu or sigma != sigma:
            return x + mu + sigma
        x = (x - mu) / sigma
        x = abs(x)
        return -(ln_sqrt_2pi + 0.5 * x * x + math.log(sigma))

    @jit
    def _trunc(v):
        if v >= 0:
            return float(math.floor(v))
        return float(math.ceil(v))

    @jit
    def pnorm_upper(x):
        """pnorm(x, lower.tail = FALSE) = pnorm_both(x, i_tail = 1, log_p = 0) -> ccum."""
        if x != x:
            return x
        if not (abs(x) <= dbl_max):
            return 0.0 if x > 0 else 1.0
        cum = 0.0
        ccum = 0.0
        y = abs(x)
        if y <= 0.67448975:
            if y > eps_half:
                xsq = x * x
                xnum = pa[4] * xsq
                xden = xsq
                for i in range(3):
                    xnum = (xnum + pa[i]) * xsq
                    xden = (xden + pb[i]) * xsq
            else:
                xnum = 0.0
                xden = 0.0
            temp = x * (xnum + pa[3]) / (xden + pb[3])
            ccum = 0.5 - temp
        elif y <= sqrt_32:
            xnum = pc[8] * y
            xden = y
            for i in range(7):
                xnum = (xnum + pc[i]) * y
                xden = (xden + pd[i]) * y
            temp = (xnum + pc[7]) / (xden + pd[7])
            xsq = math.ldexp(_trunc(math.ldexp(y, 4)), -4)
            dl = (y - xsq) * (y + xsq)
            cum = math.exp(-xsq * math.ldexp(xsq, -1)) * math.exp(-math.ldexp(dl, -1)) * temp
            ccum = 1.0 - cum
            if x > 0.:
                ccum = cum
        elif -8.2924 < x and x < 38.4674:
            xsq = 1.0 / (x * x)
            xnum = pp[5] * xsq
            xden = xsq
            for i in range(4):
                xnum = (xnum + pp[i]) * xsq
                xden = (xden + pq[i]) * xsq
            temp = xsq * (xnum + pp[4]) / (xden + pq[4])
            temp = (inv_sqrt_2pi - temp) / y
            xsq = math.ldexp(_trunc(math.ldexp(x, 4)), -4)
            dl = (x - xsq) * (x + xsq)
            cum = math.exp(-xsq * math.ldexp(xsq, -1)) * math.exp(-math.ldexp(dl, -1)) * temp
            ccum = 1.0 - cum
            if x > 0.:
                ccum = cum
        else:
            if x > 0:
                ccum = 0.0
            else:
                ccum = 1.0
        return ccum

    return dict(logcf=logcf, log1pmx=log1pmx, lgamma1p=lgamma1p, stirlerr=stirlerr, bd0=bd0,
                dbinom_raw_log=dbinom_raw_log, dnbinom_mu_log=dnbinom_mu_log, dnorm_log=dnorm_log,
                pnorm_upper=pnorm_upper)
