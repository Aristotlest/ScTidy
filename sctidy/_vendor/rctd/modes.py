"""spacexr RCTD_helper.R restricted-mode search (GPL-3.0).

Defaults to identity cell-type classes, as create.RCTD does. Scores are negative
log likelihoods of *unnormalized* fits; only the final restricted weights are
normalized. See licenses/rctd/NOTICE.md for pinned source attribution.
"""
from itertools import combinations

import numpy as np

from . import fit, likelihood


def _check_pairs_type(my_type, pairs, minimum, confidence, singles, classes):
    """Port check_pairs_type; classes is an index-aligned class sequence."""
    plausible = [pair for pair, value in pairs.items() if value < minimum + confidence]
    all_pairs = all(my_type in pair for pair in plausible)
    all_pairs_class = all(any(classes[t] == classes[my_type] for t in pair)
                          for pair in plausible)
    single = singles[my_type]
    if all_pairs_class and not all_pairs:
        alternatives = {t for pair in plausible for t in pair
                        if classes[t] == classes[my_type]}
        single = min([single] + [singles[t] for t in alternatives])
    return dict(all_pairs=all_pairs, all_pairs_class=all_pairs_class,
                singlet_score=single)


def restricted(s, y, numi, sigma, mode, *, max_types=4, confidence=5., penalty=20.,
               classes=None):
    """Return normalized restricted weights and named search diagnostics."""
    all_weights, conv_all, _ = fit(s, y, numi, sigma=sigma)
    candidates = np.flatnonzero(all_weights > .01).tolist()
    score_converged = True

    def score(types):
        nonlocal score_converged
        design = s[:, types]
        w, ok, _ = fit(design, y, numi, sigma=sigma, iterations=25)
        score_converged &= ok
        return float(-likelihood(y, design @ w, sigma)[0].sum())

    details = {'conv_all': bool(conv_all)}
    if mode == 'multi':
        if not candidates:
            raise RuntimeError('RCTD multi: no cell types passed full-weight threshold .01')
        chosen, current = [], 1e10
        for _ in range(max_types):
            minimum, best = current, None
            for t in candidates:
                value = score(chosen + [t])
                if value < minimum:
                    minimum, best = value, t
            # Strict > matches spacexr: equality with the penalty is accepted.
            if minimum > current - penalty or best is None:
                break
            chosen.append(best)
            candidates.remove(best)
            current = minimum
        if not chosen:
            raise RuntimeError('RCTD multi: no finite improving initial candidate')
        confident = [not any(score([v for v in chosen if v != t] + [u]) < current + confidence
                             for u in candidates) for t in chosen]
        details.update(cell_type_indices=tuple(chosen), confidence=tuple(confident),
                       min_score=current)
    else:
        if not candidates:
            candidates = list(range(min(3, s.shape[1])))
        if len(candidates) == 1:
            candidates.append(1 if candidates[0] == 0 else 0)
        singles = {t: score([t]) for t in candidates}
        pairs = {(t, u): score([t, u]) for t, u in combinations(candidates, 2)}
        first, second = min(pairs, key=pairs.get)
        minimum = pairs[first, second]
        class_labels = tuple(range(s.shape[1])) if classes is None else classes
        checks = {t: _check_pairs_type(t, pairs, minimum, confidence, singles, class_labels)
                  for t in (first, second)}
        p1, p2 = checks[first], checks[second]
        first_class = second_class = False
        if not p1['all_pairs_class'] and not p2['all_pairs_class']:
            spot_class, single = 'reject', minimum + 2*penalty
        elif p1['all_pairs_class'] and not p2['all_pairs_class']:
            spot_class, single = 'doublet_uncertain', p1['singlet_score']
            first_class = not p1['all_pairs']
        elif not p1['all_pairs_class'] and p2['all_pairs_class']:
            spot_class, single = 'doublet_uncertain', p2['singlet_score']
            first_class = not p2['all_pairs']
            first, second = second, first
        else:
            spot_class, single = 'doublet_certain', min(p1['singlet_score'], p2['singlet_score'])
            first_class, second_class = not p1['all_pairs'], not p2['all_pairs']
            if p2['singlet_score'] < p1['singlet_score']:
                first, second = second, first
                first_class, second_class = second_class, first_class
        if single - minimum < penalty:
            spot_class = 'singlet'
        chosen = [first, second]
        details.update(spot_class=spot_class, first_index=first, second_index=second,
                       first_class=first_class, second_class=second_class,
                       all_pairs=tuple(checks[t]['all_pairs'] for t in chosen),
                       all_pairs_class=tuple(checks[t]['all_pairs_class'] for t in chosen),
                       min_score=minimum,
                       singlet_score=single, candidate_indices=tuple(candidates),
                       pair_scores=tuple((t, u, v) for (t, u), v in pairs.items()),
                       singlet_scores=tuple(singles.items()))
    sub, conv_sub, _ = fit(s[:, chosen], y, numi, sigma=sigma)
    if not np.isfinite(sub).all() or sub.sum() <= 0:
        raise RuntimeError('RCTD restricted fit has undefined normalized weights')
    weights = np.zeros(s.shape[1])
    weights[chosen] = sub / sub.sum()
    details.update(conv_sub=bool(conv_sub), score_converged=bool(score_converged))
    return weights, details
