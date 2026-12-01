"""Port of edgeR 5.0.0 src/ql_weights.c (negative binomial part).

Chebyshev approximations of the QL "alpha" (deviance) and "kappa" (degrees of
freedom) weights used by the bias-adjusted QL deviance of glmQLFit
(legacy=FALSE). Every branch, constant and table index follows the C source;
the binomial weights are not ported.
"""
import math

import numpy as np
from numba import njit

from ._ql_weights_tables import (
    LOW_BOUND, POIS_ALPHA_WEIGHTS, POIS_KAPPA_WEIGHTS, NB_A_1_1, NB_A_1_2, NB_A_1_3,
    NB_K_1_1, NB_K_1_2, NB_K_1_3, NB_A_2_1, NB_A_2_2, NB_K_2_1, NB_K_2_2,
)


@njit(cache=False)
def _pois_alpha(mu):
    if mu < LOW_BOUND:
        return 0.0
    logmu = 0.0
    it = 0
    if mu < 0.0200:
        x = 2 * mu / 0.02 - 1
        logmu = math.log(mu)
    elif mu < 0.4249:
        x = (2 * mu - 0.4449) / 0.4049
        it = 10
    elif mu < 1.5000:
        x = (2 * mu - 1.9249) / 1.0751
        it = 20
    elif mu < 3.5440:
        x = (2 * mu - 5.0440) / 2.0440
        it = 30
    elif mu < 20.000:
        x = (2 * mu - 23.544) / 16.456
        it = 40
    else:
        return 1 - 1 / (6 * mu) - 1 / (2 * mu * mu)
    c0 = 1.0
    c1 = x
    out = POIS_ALPHA_WEIGHTS[it] + POIS_ALPHA_WEIGHTS[it + 1] * x
    for i in range(2, 10):
        c2 = 2 * x * c1 - c0
        out += POIS_ALPHA_WEIGHTS[it + i] * c2
        c0 = c1
        c1 = c2
    if mu < 0.0200:
        out = -out * logmu / ((1 + logmu) * (1 + logmu))
    return out


@njit(cache=False)
def _pois_kappa(mu):
    if mu < LOW_BOUND:
        return 0.0
    logmu = 0.0
    it = 0
    if mu < 0.0200:
        x = 2 * mu / 0.02 - 1
        logmu = math.log(mu) / (1 + math.log(mu))
    elif mu < 0.4966:
        x = (2 * mu - 0.5166) / 0.4766
        it = 10
    elif mu < 1.5000:
        x = (2 * mu - 1.9966) / 1.0034
        it = 20
    elif mu < 4.2714:
        x = (2 * mu - 5.7714) / 2.7714
        it = 30
    elif mu < 20.000:
        x = (2 * mu - 24.2714) / 15.7286
        it = 40
    else:
        return 1 - 1 / (2.5 * mu * mu)
    c0 = 1.0
    c1 = x
    out = POIS_KAPPA_WEIGHTS[it] + POIS_KAPPA_WEIGHTS[it + 1] * x
    for i in range(2, 10):
        c2 = 2 * x * c1 - c0
        out += POIS_KAPPA_WEIGHTS[it + i] * c2
        c0 = c1
        c1 = c2
    if mu < 0.0200:
        out = out * mu * logmu * logmu
    return out


@njit(cache=False)
def _nb_case1(mu, phi, tab1, tab2, tab3, is_alpha):
    """anbinomdevc_1 (is_alpha) / knbinomdevc_1: phi < 0.736."""
    y = phi / 0.368 - 1
    if mu < LOW_BOUND:
        return 0.0
    it = 0
    if mu > 60:
        if is_alpha:
            if mu > 120:
                it = 12
            elif mu > 80:
                it = 6
        else:
            if mu > 250:
                it = 18
            elif mu > 120:
                it = 12
            elif mu > 80:
                it = 6
        yc = np.empty(6)
        yc[0] = 1.0
        yc[1] = y
        out = tab3[it] + tab3[it + 1] * y
        for i in range(2, 6):
            yc[i] = 2 * y * yc[i - 1] - yc[i - 2]
            out += tab3[it + i] * yc[i]
        if is_alpha:
            return out * (1 - 1 / (6 * mu) - 1 / (2 * mu * mu))
        return out * (1 - 1 / (2.5 * mu * mu))
    if mu > 20:
        if mu < 25:
            x = (2 * mu - 45) / 5
        elif mu < 30:
            x = (2 * mu - 55) / 5
            it = 7
        elif mu < 40:
            x = (mu - 35) / 5
            it = 14
        else:
            x = (mu - 50) / 10
            it = 21
        xc = np.empty(7)
        yc = np.empty(7)
        xc[0] = 1.0
        xc[1] = x
        yc[0] = 1.0
        yc[1] = y
        w1 = tab2[it] + tab2[it + 1] * y
        w2 = tab2[it + 7] + tab2[it + 8] * y
        w3 = tab2[it + 35] + tab2[it + 36] * x
        for i in range(2, 7):
            xc[i] = 2 * x * xc[i - 1] - xc[i - 2]
            yc[i] = 2 * y * yc[i - 1] - yc[i - 2]
            w1 += tab2[it + i] * yc[i]
            w2 += tab2[it + 7 + i] * yc[i]
            w3 += tab2[it + 35 + i] * xc[i]
        if is_alpha:
            return (w2 + (w1 - w2) * w3) * (1 - 1 / (6 * mu) - 1 / (2 * mu * mu))
        return (w2 + (w1 - w2) * w3) * (1 - 1 / (2.5 * mu * mu))
    if mu < 0.01:
        x = 200 * mu - 1
    elif mu < 0.33:
        x = (2 * mu - 0.34) / 0.32
        it = 49
    elif is_alpha and mu < 1.77:
        x = (2 * mu - 2.10) / 1.44
        it = 98
    elif (not is_alpha) and mu < 1.30:
        x = (2 * mu - 1.63) / 0.97
        it = 98
    elif mu < 4.00:
        if is_alpha:
            x = (2 * mu - 5.77) / 2.23
        else:
            x = (2 * mu - 5.30) / 2.70
        it = 147
    elif mu < 10.0:
        x = (mu - 7) / 3
        it = 196
    else:
        x = (mu - 15) / 5
        it = 245
    xc = np.empty(7)
    yc = np.empty(7)
    xc[0] = 1.0
    xc[1] = x
    yc[0] = 1.0
    yc[1] = y
    for i in range(2, 7):
        xc[i] = 2 * x * xc[i - 1] - xc[i - 2]
        yc[i] = 2 * y * yc[i - 1] - yc[i - 2]
    out = 0.0
    for i in range(7):
        for j in range(7):
            out += tab1[it] * xc[j] * yc[i]
            it += 1
    if is_alpha:
        return out * _pois_alpha(mu)
    return out * _pois_kappa(mu)


@njit(cache=False)
def _nb_case2(mu, phi, tab1, tab2, is_alpha):
    """anbinomdevc_2 (is_alpha) / knbinomdevc_2: phi >= 0.736 (capped at 4)."""
    y = phi / 2 - 1
    if mu < LOW_BOUND:
        return 0.0
    it = 0
    if mu < 50:
        if mu < 0.01:
            x = mu / 0.01 - 1
        elif is_alpha and mu < 0.43:
            x = (mu - 0.22) / 0.21
            it = 100
        elif (not is_alpha) and mu < 0.50:
            x = (2 * mu - 0.51) / 0.49
            it = 100
        elif is_alpha and mu < 3.62:
            x = (2 * mu - 4.05) / 3.19
            it = 200
        elif (not is_alpha) and mu < 3.88:
            x = (2 * mu - 4.38) / 3.38
            it = 200
        elif mu < 10.0:
            if is_alpha:
                x = (2 * mu - 13.62) / 6.38
            else:
                x = (2 * mu - 13.88) / 6.12
            it = 300
        elif mu < 30.0:
            x = mu / 10 - 2
            it = 400
        else:
            x = mu / 10 - 4
            it = 500
        xc = np.empty(10)
        yc = np.empty(10)
        xc[0] = 1.0
        xc[1] = x
        yc[0] = 1.0
        yc[1] = y
        for i in range(2, 10):
            xc[i] = 2 * x * xc[i - 1] - xc[i - 2]
            yc[i] = 2 * y * yc[i - 1] - yc[i - 2]
        out = 0.0
        for i in range(10):
            for j in range(10):
                out += tab1[it] * xc[j] * yc[i]
                it += 1
        if mu < 0.01:
            if is_alpha:
                logmu = math.log(mu)
                out = out * (logmu / ((1 + logmu) * (1 + logmu)))
            else:
                logmu = math.log(mu) / (1 + math.log(mu))
                out = out * mu * logmu * logmu
        return out
    if mu < 5000:
        if mu < 100:
            x = 200 / mu - 3
        elif mu < 1000:
            x = (2000 / mu - 11) / 9
            it = 10
        else:
            x = 2500 / mu - 1.5
            it = 20
        xc = np.empty(10)
        yc = np.empty(10)
        xc[0] = 1.0
        xc[1] = x
        yc[0] = 1.0
        yc[1] = y
        w1 = tab2[it] + tab2[it + 1] * y
        w2 = tab2[it + 10] + tab2[it + 11] * y
        w3 = tab2[it + 40] + tab2[it + 41] * x
        for i in range(2, 10):
            xc[i] = 2 * x * xc[i - 1] - xc[i - 2]
            yc[i] = 2 * y * yc[i - 1] - yc[i - 2]
            w1 += tab2[it + i] * yc[i]
            w2 += tab2[it + 10 + i] * yc[i]
            w3 += tab2[it + 40 + i] * xc[i]
        return w1 + (w2 - w1) * w3
    it = 30
    yc = np.empty(10)
    yc[0] = 1.0
    yc[1] = y
    out = tab2[it] + tab2[it + 1] * y
    for i in range(2, 10):
        yc[i] = 2 * y * yc[i - 1] - yc[i - 2]
        out += tab2[it + i] * yc[i]
    return out


@njit(cache=False)
def compute_weight_negbin(u, phi, prior):
    """compute_weight_negbin: (alpha, kappa) weights at mean u/prior."""
    mu = u / prior
    if phi < 0.736:
        return (_nb_case1(mu, phi, NB_A_1_1, NB_A_1_2, NB_A_1_3, True),
                _nb_case1(mu, phi, NB_K_1_1, NB_K_1_2, NB_K_1_3, False))
    phi = min(phi, 4.000)
    return (_nb_case2(mu, phi, NB_A_2_1, NB_A_2_2, True),
            _nb_case2(mu, phi, NB_K_2_1, NB_K_2_2, False))
