# SPDX-License-Identifier: GPL-3.0-or-later
"""Explicit-cluster sparse simulation; scDblFinder 1.28.0 defaults.

No automatic clustering or experiment policy dispatch. Local Generator only.
"""
import numpy as np
from scipy import sparse


def trim_pools(x, clusters):
    totals = np.asarray(x.sum(axis=1)).ravel()
    pools = {}
    for c in np.unique(clusters):
        idx = np.flatnonzero(clusters == c)
        lo, hi = (0, totals[idx].max()) if len(idx) < 10 else np.quantile(totals[idx], [.05, .95])
        pool = idx[(totals[idx] > 0) & (totals[idx] >= lo) & (totals[idx] <= hi)]
        if len(pool):
            pools[c] = pool
    return pools


def draw_pairs(pools, n, rng):
    # expand.grid filtered i<j: first coordinate varies fastest.
    keys = list(pools)
    combinations = [(keys[i], keys[j]) for j in range(len(keys)) for i in range(j)]
    if not combinations:
        raise ValueError('cluster simulation requires at least two nonempty trimmed clusters')
    expected = np.array([2*len(pools[a])*len(pools[b]) for a, b in combinations], float)
    expected *= n/expected.sum()
    quotas = np.ceil(n*(expected+5)/(expected+5).sum()).astype(int)
    parents, origins, log = [], [], []
    for (a, b), quota in zip(combinations, quotas):
        aa = rng.choice(pools[a], quota, replace=quota > len(pools[a]))
        bb = rng.choice(pools[b], quota, replace=quota > len(pools[b]))
        unique = list(dict.fromkeys(zip(map(int, aa), map(int, bb))))
        parents.extend(unique)
        origins.extend([[str(a), str(b)]]*len(unique))
        log.append(dict(origin=[str(a), str(b)], quota=int(quota), actual=len(unique)))
    return np.asarray(parents, int).reshape(-1, 2), origins, log


def create_pairs(x, parents, clusters, rng, *, adjust=.25, half=.25, resamp=.25, fixed_draws=None):
    """scDblFinder 1.28.0 createDoublets: size-adjusted pairs replace their own position.

    Size adjustment reproduces R exactly: ``x[, adj[,1]] * adj$factor``
    multiplies a genes x m matrix by a length-m vector, so R recycles the
    factors element by element in column-major order. The entry of adjusted
    pair j (in sampling order) and feature g uses factor[(j*G + g) mod m], not
    factor[j]; each adjusted profile is then rescaled to the summed parent
    library size. Round only when resamp=0, as upstream defines. Otherwise
    unresampled size adjusted entries can remain fractional.
    """
    # Private replay hook: only tests supply fixed draws; production uses local RNG.
    if fixed_draws is not None:
        required = {'adjusted_indices', 'half_indices', 'poisson_indices', 'poisson_values'}
        if not isinstance(fixed_draws, dict) or set(fixed_draws) != required:
            raise ValueError('fixed_draws requires exactly adjusted/half/poisson indices and poisson_values')
    a, b = parents.T
    n = len(parents)
    totals = np.asarray(x.sum(axis=1)).ravel()

    def replay_indices(name):
        values = np.asarray(fixed_draws[name])
        if values.ndim != 1 or (values.size and not np.issubdtype(values.dtype, np.integer)):
            raise ValueError(f'fixed {name} must be a one-dimensional integer array')
        values = values.astype(int, copy=False)
        if np.any(values < 0) or np.any(values >= n) or len(np.unique(values)) != len(values):
            raise ValueError(f'fixed {name} contains out-of-range or duplicate indices')
        return values

    if fixed_draws is None:
        adjusted = rng.choice(n, int(np.rint(adjust*n)), replace=False)
    else:
        adjusted = replay_indices('adjusted_indices')
    out = (x[a].astype(float)+x[b]).tocsr()
    factors = np.empty(0)
    if len(adjusted):
        medians = {c:np.median(totals[clusters == c]) for c in np.unique(clusters)}
        i, j = a[adjusted], b[adjusted]
        ma = np.array([medians[c] for c in clusters[i]])
        mb = np.array([medians[c] for c in clusters[j]])
        factors = np.clip((totals[i]/(totals[i]+totals[j])+ma/(ma+mb))/2, .2, .8)
        m, genes = len(adjusted), x.shape[1]
        xa, xb = x[i].tocoo(), x[j].tocoo()
        fa = factors[(xa.row*genes + xa.col) % m]           # R column-major recycling
        fb = 1 - factors[(xb.row*genes + xb.col) % m]
        blend = (sparse.csr_matrix((xa.data*fa, (xa.row, xa.col)), shape=(m, genes)) +
                 sparse.csr_matrix((xb.data*fb, (xb.row, xb.col)), shape=(m, genes)))
        blend = (sparse.diags((totals[i]+totals[j])/np.asarray(blend.sum(axis=1)).ravel())@blend).tocsr()
        keep = np.ones(n, dtype=bool)
        keep[adjusted] = False
        order = np.r_[np.flatnonzero(keep), adjusted]
        stacked = sparse.vstack([out[keep], blend], format='csr')
        out = stacked[np.argsort(order, kind='stable')].tocsr()
    if fixed_draws is None:
        hs = rng.choice(n, int(np.ceil(half*n)), replace=False) if half else np.empty(0, int)
        rs = hs if resamp == half else (rng.choice(n, int(np.ceil(resamp*n)), replace=False) if resamp else np.empty(0, int))
    else:
        hs = replay_indices('half_indices')
        rs = replay_indices('poisson_indices')
        if (len(adjusted) != int(np.rint(adjust*n)) or
                len(hs) != int(np.ceil(half*n)) or len(rs) != int(np.ceil(resamp*n))):
            raise ValueError('fixed draw subset sizes do not match transform fractions')
        if half == resamp and not np.array_equal(hs, rs):
            raise ValueError('equal half/resamp fractions require shared ordered indices')
        if not isinstance(fixed_draws['poisson_values'], (list, tuple)) or len(fixed_draws['poisson_values']) != len(rs):
            raise ValueError('fixed Poisson draw count does not match selected rows')
    scales = np.ones(n); scales[hs] = .5
    out = (sparse.diags(scales)@out).tocsr()
    # Canonical feature order makes test-only R Poisson replay unambiguous.
    out.sort_indices()
    pre_poisson = out.copy() if fixed_draws is not None else None
    poisson_values = []
    for pos, i in enumerate(rs):
        sl = slice(out.indptr[i], out.indptr[i+1])
        if fixed_draws is None:
            draw = rng.poisson(out.data[sl])
        else:
            raw = np.asarray(fixed_draws['poisson_values'][pos])
            if raw.ndim != 1 or len(raw) != sl.stop-sl.start:
                raise ValueError('fixed Poisson draw length does not match sparse row')
            if (not np.issubdtype(raw.dtype, np.number) or
                    not np.isfinite(raw).all() or np.any(raw < 0) or
                    np.any(raw != np.floor(raw))):
                raise ValueError('fixed Poisson draws must be finite nonnegative integers')
            draw = raw.astype(out.dtype, copy=False)
        out.data[sl] = draw
        poisson_values.append(np.asarray(draw).tolist())
    if not resamp:
        out.data = np.rint(out.data)
    out.eliminate_zeros()
    return out, dict(adjusted_indices=adjusted.tolist(), half_indices=hs.tolist(),
                    poisson_indices=rs.tolist(), poisson_values=poisson_values,
                    adjust_factors=factors.tolist(), pre_poisson=pre_poisson)


def metacells(x, pools, rng, number=2, cap=30, *, fixed_members=None):
    """Build profiles; optional ordered local-index memberships replay native R draws.

    Replay validates cluster membership, size and sampling without replacement,
    and consumes no RNG. Default sampling is unchanged.
    """
    if fixed_members is not None:
        if not isinstance(fixed_members, (list, tuple)) or len(fixed_members) != len(pools)*number:
            raise ValueError('fixed_members must contain one member vector per metacell')
        validated = []
        for pool in pools.values():
            for _ in range(number):
                w = np.asarray(fixed_members[len(validated)])
                if (w.ndim != 1 or not np.issubdtype(w.dtype, np.integer) or
                        len(w) != min(int(np.ceil(.6*len(pool))), cap) or
                        len(np.unique(w)) != len(w) or not np.isin(w, pool).all()):
                    raise ValueError('fixed_members contains invalid size, indices or cluster membership')
                validated.append(w.astype(int, copy=False))
    rows, labels, members = [], [], []
    for c, pool in pools.items():
        for _ in range(number):
            w = (rng.choice(pool, min(int(np.ceil(.6*len(pool))), cap), replace=False)
                 if fixed_members is None else validated[len(members)])
            rows.append(sparse.csr_matrix(x[w].sum(axis=0)/len(w)))
            labels.append(c); members.append(w.tolist())
    return sparse.vstack(rows, format='csr'), np.asarray(labels), members


def simulate(x, n, rng, clusters, *, fixed_members=None):
    # Private local-index replay, separately for ordinary and triplet metacells.
    if fixed_members is not None and (not isinstance(fixed_members, dict) or
                                      set(fixed_members) != {'metacell', 'triplet'}):
        raise ValueError('fixed_members requires metacell and triplet entries')
    clusters = np.asarray(clusters).astype(str)
    if len(np.unique(clusters)) < 2:
        raise ValueError('explicit cluster mode requires at least two clusters; no random fallback')
    pools = trim_pools(x, clusters)
    if len(pools) < 2:
        raise ValueError('fewer than two clusters survive trimming; no random fallback')
    # createDoublets receives the trimmed matrix: medians must exclude trimmed cells.
    retained = np.sort(np.concatenate(list(pools.values())))
    tx = x[retained]; tc = clusters[retained]
    local = {c:np.flatnonzero(tc == c) for c in np.unique(tc)}
    meta_enabled = len(local) >= 3
    pairs, origins, quotas = draw_pairs(local, int(np.ceil(.9*n)) if meta_enabled else n, rng)
    ordinary, transform = create_pairs(tx, pairs, tc, rng)
    parents = retained[pairs].tolist()
    kinds = ['ordinary']*len(pairs)
    ids = ['dbl.'+str(i+1) for i in range(len(pairs))]
    blocks = [ordinary]
    details = dict(trimmed_indices=retained.tolist(), ordinary_quotas=quotas, ordinary_transform=transform)
    if meta_enabled:
        mu, mc, members = metacells(tx, local, rng, fixed_members=None if fixed_members is None else fixed_members['metacell'])
        mpools = {c:np.flatnonzero(mc == c) for c in np.unique(mc)}
        pairs, oo, qq = draw_pairs(mpools, int(np.ceil(.1*n)), rng)
        mm, md = create_pairs(mu, pairs, mc, rng, adjust=0, half=0, resamp=1)
        blocks.append(mm); origins.extend(oo); kinds.extend(['metacell']*len(pairs))
        parents.extend([[retained[members[i]].tolist(), retained[members[j]].tolist()] for i, j in pairs])
        ids.extend(['artMetaDbl.'+str(i+1) for i in range(len(pairs))])
        details.update(metacell_members=[retained[w].tolist() for w in members], metacell_pairs=pairs.tolist(), metacell_quotas=qq, metacell_transform=md)
        eligible = {c:w for c, w in local.items() if len(w) >= len(tc)/10}
        if len(eligible) >= 3:
            tm, labels, members = metacells(tx, eligible, rng, number=1, cap=100,
                                             fixed_members=None if fixed_members is None else fixed_members['triplet'])
            triples = [(i, j, k) for k in range(len(labels)) for j in range(k) for i in range(j)]
            tt = (tm[[v[0] for v in triples]]+tm[[v[1] for v in triples]]+tm[[v[2] for v in triples]])*.5
            tt = tt.tocsr(); tt.data = np.rint(tt.data); tt.eliminate_zeros()
            start = sum(block.shape[0] for block in blocks)
            blocks.append(tt); origins.extend([None]*len(triples)); kinds.extend(['triplet']*len(triples))
            ids.extend(['artTriplet.'+str(start+i+1) for i in range(len(triples))])
            parents.extend([[retained[members[i]].tolist() for i in v] for v in triples])
            details.update(triplet_members=[retained[w].tolist() for w in members], triplet_clusters=[[str(labels[i]) for i in v] for v in triples])
    out = sparse.vstack(blocks, format='csr')
    return out, dict(requested=int(n), actual=out.shape[0], parents=parents, origins=origins, kind=kinds, artificial_ids=ids, details=details,
                    public_propRandom=0., halfSize=.25, resamp=.25, adjustSize=.25)


def origin_exclusions(scores, nreal, clusters, origins):
    """Stable .filterUnrecognizableDoublets group statistics on inferred origins."""
    clusters = np.asarray(clusters).astype(str)
    remove = np.zeros(len(scores)-nreal, bool)
    groups = {}
    for i, origin in enumerate(origins[nreal:]):
        if origin is not None and len(origin) == 2:
            groups.setdefault(tuple(origin), []).append(i)
    global_median = float(np.median(scores[:nreal])); log = {}
    for origin, indices in groups.items():
        if len(indices) < 5:
            continue
        q10, med = np.quantile(scores[nreal+np.asarray(indices)], [.1, .5])
        refs = [np.quantile(scores[:nreal][clusters == c], [.5, .9]) for c in origin]
        reject = any(q10 < q[1] for q in refs) or med-max([global_median]+[q[0] for q in refs]) < .1
        remove[indices] = reject
        log['+'.join(origin)] = dict(n=len(indices), q10=float(q10), median=float(med), rejected=bool(reject))
    return remove, log


def infer_origins(indices, distances, known):
    """Stable .getMostLikelyOrigins, including known-origin overrides.

    Origin tokens are tuples, never split label strings (labels may contain '+').
    """
    inferred, ambiguous = [], []
    for row, dist in zip(indices, distances):
        values = [known[int(j)] for j in row]
        present = sorted({tuple(v) for v in values if v is not None})
        if not present:
            inferred.append(None); ambiguous.append(None); continue
        counts = [sum(v is not None and tuple(v) == o for v in values) for o in present]
        winners = [o for o, n in zip(present, counts) if n == max(counts)]
        if len(winners) == 1:
            inferred.append(list(winners[0])); ambiguous.append(False); continue
        # Upstream tie branch considers nearest distance of ALL represented
        # origins, not only the count-tied winners.
        nearest = sorted((min(float(d) for v, d in zip(values, dist)
                              if v is not None and tuple(v) == o), o) for o in present)
        inferred.append(list(nearest[0][1]))
        ambiguous.append(bool((nearest[1][0]-nearest[0][0])/nearest[0][0] <= .2))
    for i, origin in enumerate(known):
        if origin is not None:
            inferred[i] = list(origin); ambiguous[i] = False
    return inferred, ambiguous


def difficulty(values, nreal, origins, *, postfit=False, active=None):
    """R initial difficulty and post-fit diagnostic (predictors remain frozen)."""
    if active is None:
        active = np.ones(len(values)-nreal, bool)
    groups = {}
    for i in range(nreal, len(values)):
        if active[i-nreal] and origins[i] is not None:
            groups.setdefault(tuple(origins[i]), []).append(float(values[i]))
    means = {o:float(np.mean(v)) for o, v in groups.items()}
    default = float(np.mean(list(means.values()))) if postfit and means else 1.
    out = np.full(len(values), default)
    for i, o in enumerate(origins):
        if o is not None:
            out[i] = 1-means.get(tuple(o), np.nan)
    return out


def expected_fn(artificial_ids, clusters):
    """Only rDbl.-named random generated artificials receive homo allowance."""
    _, counts = np.unique(clusters, return_counts=True)
    if len(counts) < 2:
        return 0.
    return sum(str(v).startswith('rDbl.') for v in artificial_ids)*float(np.sum((counts/counts.sum())**2))
