# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 ScTidy contributors
# Derived algorithm rules: scDblFinder (Germain et al.), scDblFinderPy
# (ETHZ-INS), py-scDblFinder (omicverse). See licenses/scdblfinder/NOTICE.md.
"""Private, bounded CPU scDblFinder-style stages; not an R parity port."""
import hashlib
import numpy as np
from scipy import sparse
from scipy.stats import binom

VERSION = 'sctidy-style-3.0-development'
DEVELOPMENT_POLICY = 'B0'
# Only frozen development variants change these constants; never dataset-driven.
DEVELOPMENT_ABLATION = None
REFERENCES = {
    'ETHZ-INS/scDblFinderPy': '9f09ca0c4b491b517902130c7d42fb96427f970e',
    'omicverse/py-scDblFinder': '5af42f9336302dad6e3de9b0e605e47edfe6ba7b',
    'plger/scDblFinder': '1a0831bd096dad402af8c3b3e4d6e472b88ffab8',
}


def _library_seed(seed, label):
    identity = ('str:' + label) if isinstance(label, str) else ('int:' + str(int(label)))
    digest = hashlib.sha256(identity.encode('utf8')).digest()
    words = np.frombuffer(digest, dtype='<u4').tolist()
    return int(np.random.SeedSequence([seed, *words]).generate_state(1)[0])


def _normalize(x):
    """Feature-selection transform only: fixed target 10k and natural log1p."""
    totals = np.asarray(x.sum(axis=1)).ravel()
    out = sparse.diags(10000. / np.maximum(totals, 1)) @ x.astype(float)
    out = out.tocsr()
    out.data = np.log1p(out.data)
    return out


def _pca_normalize(x):
    """Pinned R processing rule: mean-library-size factors, sparse log2(1+x/sf)."""
    totals = np.asarray(x.sum(axis=1), dtype=float).ravel()
    positive = totals > 0
    if not positive.any():
        return sparse.csr_matrix(x.shape, dtype=float)
    mean_library = float(totals[positive].mean())
    factors = np.ones_like(totals)
    factors[positive] = totals[positive] / mean_library
    out = (sparse.diags(1. / factors) @ x.astype(float)).tocsr()
    out.data = np.log2(1. + out.data)
    out.eliminate_zeros()
    return out


def _corrected_rate(raw_rate, *, clusters=None, artificial_scores=None, n_real=None):
    """R-inspired heterotypic expected rate, recalculated from current scores."""
    raw_rate = float(raw_rate)
    if clusters is not None and len(np.unique(clusters)) >= 2:
        _, counts = np.unique(clusters, return_counts=True)
        proportions = counts / counts.sum()
        hhat = float(np.dot(proportions, proportions))
        return raw_rate * (1. - hhat), hhat
    if artificial_scores is not None:
        if n_real is None or len(artificial_scores) == 0:
            raise ValueError('n_real and artificial scores are required for unclustered correction')
        q = len(artificial_scores) / (n_real + len(artificial_scores))
        hhat = float(np.mean(np.asarray(artificial_scores) < q))
        return raw_rate * (1. - hhat), hhat
    return raw_rate, 0.


def _select_features(x, n, clusters=None):
    """Stable selFeatures default propMarkers=0, deterministic index ties.

    Random mode selects highest raw mean. Cluster mode interleaves each
    cluster's highest pseudobulk totals, de-duplicates, then takes n.
    """
    if x.shape[1] <= n:
        return np.arange(x.shape[1])
    indices = np.arange(x.shape[1])
    if clusters is None:
        mean = np.asarray(x.mean(axis=0)).ravel()
        return np.lexsort((indices, -mean))[:n]
    ordered = []
    for c in np.unique(clusters):
        totals = np.asarray(x[clusters == c].sum(axis=0)).ravel()
        ordered.append(np.lexsort((indices, -totals))[:n])
    return np.array(list(dict.fromkeys(np.asarray(ordered).T.ravel()))[:n], dtype=int)


def _simulate(x, n, rng, clusters=None):
    """Stable getArtificialDoublets/createDoublets random-mode rules.

    Unlike R, replenish rejected self-pairs to honor Python's exact n contract.
    Clustered sampling retains v1 cross-cluster support (not metacell parity).
    Equal halfSize/resamp=.25 use the SAME subset; no rounding outside it.
    """
    totals = np.asarray(x.sum(axis=1)).ravel()
    pool = np.flatnonzero((totals > 0) &
        (totals >= np.quantile(totals, .05)) & (totals <= np.quantile(totals, .95)))
    if len(pool) < 2:
        pool = np.arange(x.shape[0])
    a = rng.choice(pool, n)
    b = np.empty(n, dtype=int)
    for i in range(n):
        candidates = pool[pool != a[i]]
        if clusters is not None and rng.random() >= .1:
            cross = candidates[clusters[candidates] != clusters[a[i]]]
            if len(cross):
                candidates = cross
        b[i] = rng.choice(candidates)
    result = (x[a].astype(float) + x[b]).tocsr()
    subset = rng.choice(n, int(np.ceil(.25*n)), replace=False)
    scales = np.ones(n)
    scales[subset] = .5
    result = (sparse.diags(scales) @ result).tocsr()
    for i in subset:
        sl = slice(result.indptr[i], result.indptr[i+1])
        result.data[sl] = rng.poisson(result.data[sl])
    result.eliminate_zeros()
    return result, a, b


def _cxds(x, nreal, ntop=500):
    """Stable R 1.20.2 cxds2: merged marginals, real pair observations.

    Dense intermediates are bounded gene-pair matrices, not cells x genes.
    Undefined constant-score normalization returns zero rather than R's NaN.
    """
    x = x.copy().astype(float).tocsr()
    x.eliminate_zeros()
    threshold = 1.
    if x.nnz / max(1, np.prod(x.shape)) > .5:
        prevalence = np.asarray((x > 0).mean(axis=0)).ravel()
        sel = np.argsort(prevalence, kind='stable')[:ntop]
        x = x[:, sel].tocsr()
        threshold = max(1., float(np.quantile(x.data, prevalence.mean() * .5)))
    binary = x.copy()
    binary.data = (binary.data >= threshold).astype(float)
    binary.eliminate_zeros()
    p = np.asarray(binary.mean(axis=0)).ravel()
    sel = np.argsort(-(p*(1-p)), kind='stable')[:ntop]
    binary = binary[:, sel].tocsr()
    p = p[sel]
    real = binary[:nreal]
    counts = np.asarray(real.sum(axis=0)).ravel()
    co = (real.T @ real).toarray()
    obs = np.rint(counts[:, None] + counts[None, :] - 2*co)
    prob = p[:, None]*(1-p[None, :]) + p[None, :]*(1-p[:, None])
    weights = -binom.logsf(obs-1, nreal, prob)
    finite = weights[np.isfinite(weights)]
    weights = np.nan_to_num(weights, nan=0., posinf=float(finite.max(initial=0.)), neginf=0.)
    out = np.empty(x.shape[0])
    for i in range(x.shape[0]):
        genes = binary.indices[binary.indptr[i]:binary.indptr[i+1]]
        out[i] = weights[np.ix_(genes, genes)].sum()
    out -= out.min(initial=0.) if not len(out) else out.min()
    return out / max(float(out.max(initial=0.)), 1e-12)


def _exact_neighbors(pcs, k, jobs):
    """Bounded exact Euclidean top-k; distance then index resolves all ties.

    Partition, not all-neighbor sort. Boundary ties include all candidates
    before stable lexicographic selection. Memory <=128 x n distances.
    """
    from sklearn.metrics import pairwise_distances
    n = len(pcs)
    indices = np.empty((n, k), dtype=int)
    distances = np.empty((n, k), dtype=float)
    for start in range(0, n, 128):
        block = pairwise_distances(pcs[start:start+128], pcs, n_jobs=jobs)
        for row in range(len(block)):
            i = start + row
            block[row, i] = np.inf
            boundary = np.partition(block[row], k-1)[k-1]
            candidates = np.flatnonzero(block[row] <= boundary)
            chosen = candidates[np.lexsort((candidates, block[row, candidates]))[:k]]
            indices[i] = chosen
            distances[i] = block[row, chosen]
    return distances, indices


def _knn_features(pcs, nreal, jobs):
    """Stable .defaultKnnKs and .evaluateKNN/.defTrainFeatures.

    Returns weighted, distanceToNearestReal, then ratio.k in R grid order.
    Approximate Annoy upstream is replaced by deterministic exact search.
    """
    kmax = max(int(np.ceil(np.sqrt(nreal/2))), 25)
    ks = list(dict.fromkeys(k for k in (3, 10, 15, 20, 25, 50, kmax)
                            if k <= kmax and k < len(pcs)))
    distances, indices = _exact_neighbors(pcs, max(ks), jobs)
    positive = distances[:, 0][distances[:, 0] > 0]
    distances[distances == 0] = positive.min() if len(positive) else 1.
    artificial = indices >= nreal
    weight = np.sqrt(max(ks) - np.arange(1, max(ks)+1)) / distances
    weight /= np.maximum(weight.sum(axis=1, keepdims=True), 1e-12)
    weighted = (weight * artificial).sum(axis=1)
    real_distance = np.where(~artificial, distances, np.inf).min(axis=1)
    real_distance[~np.isfinite(real_distance)] = 2 * distances[:, 0].max()
    return np.column_stack([weighted, real_distance] +
        [artificial[:, :k].mean(axis=1) for k in ks]), ks


def _cv_round(mean, sd, tolerance=.25):
    best = int(np.argmin(mean))
    return int(np.flatnonzero(np.asarray(mean) <= mean[best] + tolerance*sd[best])[0])+1


def _cross_validate(xgb, predictors, labels, params, seed, jobs):
    # xgboost.cv calls np.random.seed even with explicit folds. Train folds
    # directly to keep the caller's legacy NumPy RNG completely untouched.
    from sklearn.model_selection import StratifiedKFold
    split = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    folds = []
    for train, test in split.split(predictors, labels):
        dtrain = xgb.DMatrix(predictors[train], label=labels[train], nthread=jobs)
        dtest = xgb.DMatrix(predictors[test], label=labels[test], nthread=jobs)
        folds.append((xgb.Booster(params, cache=[dtrain, dtest]), dtrain, dtest))
    means, sds = [], []
    best, stale = np.inf, 0
    for iteration in range(200):
        losses = []
        for model, train, test in folds:
            model.update(train, iteration)
            text = model.eval_set([(test, 'test')], iteration)
            losses.append(float(text.rsplit(':', 1)[1]))
        means.append(float(np.mean(losses)))
        sds.append(float(np.std(losses)))
        if means[-1] < best:
            best, stale = means[-1], 0
        else:
            stale += 1
        if stale >= 2:
            break
    # Same retained evaluation range as xgb.cv early-stopping result.
    end = int(np.argmin(means))+1
    return _cv_round(np.asarray(means[:end]), np.asarray(sds[:end])), end


def _threshold(scores, nreal, rate, include, importance=1., stringency=.5, *, raw_rate=None,
               sd_rate_fraction=.3, strict=False):
    # Stable 1.20.2 uses .3*raw rate + .025 and strict calls for exclusion.
    sd_rate = float(rate if raw_rate is None else raw_rate)
    sd = sd_rate_fraction*sd_rate + .025
    expected = np.array([max(0., rate-sd), min(1., rate+sd)])*nreal + 1
    candidates = np.r_[0., np.unique(scores), np.nextafter(float(scores.max()), np.inf)]
    best = None
    for th in candidates:
        call = scores >= th
        observed = 1+(scores[:nreal] >= th).sum()
        dev = 0. if expected[0] <= observed <= expected[1] else float(np.min(abs(observed-expected)/expected))
        fnr = float((~call[nreal:]).mean())
        relevant = include[:nreal]
        fpr = float(call[:nreal][relevant].mean()) if relevant.any() else 0.
        cost = importance*dev**2 + 2*(1-stringency)*fnr + 2*stringency*fpr
        item = (cost, -float(th), float(th), fnr, fpr, dev**2)
        if best is None or item[:2] < best[:2]:
            best = item
    return best[2], dict(cost=best[0], fnr=best[3], fpr=best[4], squared_deviation=best[5],
                         expected_lower=float(expected[0]-1), expected_upper=float(expected[1]-1),
                         sd_rate_fraction=float(sd_rate_fraction), strict_exclusion=bool(strict),
                         original_real_training_count=int(include[:nreal].sum()))


def _assessable(x, features):
    if len(features) < 3:
        return 'fewer_than_three_variable_features'
    z = _normalize(x[:, features])
    # Collinear normalized expression profiles cannot support a manifold call.
    from scipy.sparse.linalg import LinearOperator, svds
    mean = np.asarray(z.mean(axis=0)).ravel()
    op = LinearOperator(z.shape, dtype=float,
        matvec=lambda v: z@v-mean@v,
        rmatvec=lambda u: z.T@u-mean*u.sum(),
        matmat=lambda v: z@v-np.ones((z.shape[0], 1))@(mean@v)[None, :])
    s = svds(op, k=2, return_singular_vectors=False, v0=np.ones(min(z.shape)))
    if s[0] <= max(s[-1], 1)*1e-8:
        return 'normalized_expression_rank_below_two'
    return ''


def _score_library(x, *, rate, clusters, n_features, n_components, n_artificial,
                   n_iterations, seed, n_jobs, ablation=None, policy=None):
    from sklearn.decomposition import PCA
    import xgboost as xgb
    import json
    ablation = DEVELOPMENT_ABLATION if ablation is None else ablation
    from benchmarks.scdblfinder.experiments._scdblfinder_simulation import (counts_clusters, cluster_simulate, thinning_simulate,
        residual_qc, origin_exclusions, ensemble_seeds, aggregate_members)
    policy = DEVELOPMENT_POLICY if policy is None else policy
    if policy.endswith('-ensemble'):
        base_policy = policy.removesuffix('-ensemble')
        # Private recursive dispatch is argument-based; no process-global mutation.
        return _ensemble_library(x, rate=rate, clusters=clusters, n_features=n_features,
            n_components=n_components, n_artificial=n_artificial, n_iterations=n_iterations,
            seed=seed, n_jobs=n_jobs, ablation=ablation, policy=base_policy)
    legacy_training = ablation == 'legacy_training'
    rng = np.random.default_rng(seed)
    cluster_audit = None
    simulation_clusters = clusters
    if policy == 'B1' and clusters is None:
        simulation_clusters, cluster_audit = counts_clusters(x, seed)
    features = _select_features(x, n_features, clusters)
    reason = _assessable(x, features)
    if reason:
        return None, None, {'reason': reason, 'selected_features': len(features)}
    selected = x[:, features]
    if policy == 'B1':
        artificial, simulation = cluster_simulate(selected,n_artificial,rng,simulation_clusters)
        clusters = simulation_clusters
        a = b = np.empty(0,dtype=int)
    elif policy == 'B2':
        artificial, simulation = thinning_simulate(selected,n_artificial,rng)
        a,b = np.asarray(simulation['parents'],dtype=int).T
    else:
        artificial, a, b = _simulate(selected, n_artificial, rng, clusters)
        simulation = dict(kind=['S5_random']*len(a), parents=np.c_[a,b].tolist(),
                          origins=[None]*len(a),requested=n_artificial,actual=len(a))
    n_artificial = artificial.shape[0]
    merged = sparse.vstack([selected, artificial], format='csr')
    z = _pca_normalize(merged)
    dims = min(n_components, min(z.shape)-1)
    pca_seed = int(rng.integers(0, 2**31-1))
    pca = PCA(n_components=dims, svd_solver='arpack', random_state=pca_seed)
    pcs = pca.fit_transform(z)  # sklearn >=1.4 supports centered sparse ARPACK
    rank = int((pca.explained_variance_ > pca.explained_variance_[0]*1e-10).sum())
    if rank < 2:
        return None, None, {'reason': 'pca_rank_below_two', 'selected_features': len(features)}
    pcs = pcs[:, :rank]
    knn, ks = _knn_features(pcs, x.shape[0], n_jobs)
    cxds = _cxds(merged, x.shape[0])
    totals = np.asarray(merged.sum(axis=1)).ravel()
    above = merged.copy()
    above.data = (above.data > 2).astype(float)
    metrics = np.c_[totals, np.diff(merged.indptr),
                    np.asarray(above.sum(axis=1)).ravel(), cxds]
    schema = ['weighted', 'distanceToNearestReal'] + [f'ratio.k{k}' for k in ks] + \
             ['lsizes', 'nfeatures', 'nAbove2', 'cxds_score']
    blocks = [knn, metrics]
    if ablation != 'no_pc':
        pc_count = min(19, max(0, rank-1))
        blocks.append(pcs[:, :pc_count])
        schema.extend(f'PC{i+1}' for i in range(pc_count))
    if ablation not in ('no_nearest_real', 'no_nearest_qc'):
        pass
    else:
        blocks[0] = np.delete(blocks[0], 1, axis=1)
        schema.remove('distanceToNearestReal')
    if ablation not in ('no_selected_qc', 'no_nearest_qc'):
        pass
    else:
        blocks[1] = np.delete(blocks[1], [0, 1, 2], axis=1)
        schema = [name for name in schema if name not in ('lsizes', 'nfeatures', 'nAbove2')]
    qc_audit = None
    if policy == 'B3':
        residual, qc_audit = residual_qc(totals,np.diff(merged.indptr),
            np.asarray(above.sum(axis=1)).ravel(),x.shape[0])
        blocks[1] = np.c_[residual,cxds]
        pos = schema.index('lsizes')
        schema[pos:pos+3] = ['detection_depth_residual','above2_depth_residual']
    predictors = np.column_stack(blocks).astype(np.float32)
    nreal = x.shape[0]
    labels = np.r_[np.zeros(nreal), np.ones(n_artificial)]
    ratio = knn[:, -1]
    scores = (cxds + ratio/max(float(ratio.max()), 1e-12))/2
    original_include = np.ones(len(scores), dtype=bool)
    train_include = original_include.copy()
    trace = {}
    all_data = xgb.DMatrix(predictors, nthread=n_jobs)
    audit = dict(predictor_schema=schema, feature_indices=features.tolist(),
                 artificial_count=int(n_artificial), iterations={},
                 training_mode='S4_legacy' if legacy_training else 'stable_1.20.2_aligned',
                 cluster_scope='approximate_cross_cluster_no_metacell_no_origin_filter' if clusters is not None else 'default_random',
                 xgboost=dict(cv_subsample=.75, final_subsample=.75 if legacy_training or ablation == 'final_subsample_075' else 1.))
    unidentifiable_cutoff = 0. if clusters is not None else .2
    raw_rate = float(rate)
    rate_trace = {}
    origin_removed = np.zeros(n_artificial,dtype=bool)
    audit.update(policy=policy,simulation_json=json.dumps(simulation),cluster_derivation_json=json.dumps(cluster_audit),qc_transform_json=json.dumps(qc_audit),
                 actual_artificial_count=n_artificial)
    if policy == 'B1': audit['cluster_scope']='cluster_simulation_known_origin_filter_no_difficulty_covariate'
    for iteration in range(n_iterations):
        importance = (2.**(-iteration) if legacy_training or ablation == 'decayed_prior' else
                      1. if ablation != 'no_prior' else 0.)
        corrected_rate, hhat = _corrected_rate(raw_rate, clusters=clusters,
            artificial_scores=None if clusters is not None else scores[nreal:], n_real=nreal)
        sd_fraction = .5 if legacy_training or ablation == 'legacy_sd' else .3
        rate_trace[str(iteration + 1)] = dict(raw_rate=raw_rate, corrected_rate=corrected_rate,
                                              raw_rate_sd=sd_fraction*raw_rate+.025,
                                              unidentifiable_fraction=hhat)
        active_art = ~origin_removed
        threshold_indices = np.r_[np.arange(nreal), nreal+np.flatnonzero(active_art)]
        threshold_scores = scores[threshold_indices]
        threshold_include = (train_include if legacy_training else original_include)[threshold_indices]
        th, threshold_diag = _threshold(threshold_scores, nreal, corrected_rate, threshold_include,
            importance, .7, raw_rate=raw_rate, sd_rate_fraction=sd_fraction, strict=True)
        real_exclude = np.flatnonzero(scores[:nreal] >= th) if legacy_training else np.flatnonzero(scores[:nreal] > th)
        if len(real_exclude) > nreal/3:
            cap = int(.2*nreal) if ablation != 'dynamic_cap' else int(min(.5, .2/importance)*nreal)
            real_exclude = np.argsort(-scores[:nreal], kind='stable')[:cap]
        art_exclude = np.flatnonzero(scores[nreal:] < unidentifiable_cutoff)+nreal
        if len(art_exclude) > n_artificial/4:
            art_exclude = np.argsort(scores[nreal:], kind='stable')[:int(.1*n_artificial)]+nreal
        train_include = original_include.copy()
        art_exclude = np.union1d(art_exclude,nreal+np.flatnonzero(origin_removed))
        train_include[np.r_[real_exclude, art_exclude]] = False
        model_seed = int(rng.integers(0, 2**31-1))
        cv_params = dict(objective='binary:logistic', eval_metric='logloss', max_depth=4,
                         eta=.3, subsample=.75, tree_method='exact', nthread=n_jobs,
                         seed=model_seed, reg_lambda=1., reg_alpha=0., min_child_weight=1.,
                         gamma=0., colsample_bytree=1., base_score=.5, device='cpu')
        final_params = {k:v for k,v in cv_params.items() if k != 'subsample'}
        if legacy_training or ablation == 'final_subsample_075':
            final_params['subsample'] = .75
        train = xgb.DMatrix(predictors[train_include], label=labels[train_include], nthread=n_jobs)
        rounds, cv_rounds = _cross_validate(xgb, predictors[train_include], labels[train_include],
                                           cv_params, model_seed, n_jobs)
        try:
            model = xgb.train(final_params, train, num_boost_round=rounds)
            scores = model.predict(all_data).astype(float)
        except Exception as exc:
            raise RuntimeError(f'xgboost final fit failed at iteration {iteration+1}: {exc}') from exc
        if not np.isfinite(scores).all():
            raise ValueError('nonfinite classifier predictions')
        if iteration == 0 and policy == 'B1':
            origin_removed, origin_diagnostics = origin_exclusions(scores,nreal,clusters,simulation)
            audit['origin_filter'] = dict(excluded_indices=np.flatnonzero(origin_removed).tolist(),
                excluded_count=int(origin_removed.sum()),groups_json=json.dumps(origin_diagnostics))
        trace[str(iteration+1)] = dict(seed=model_seed, rounds=rounds,
            excluded_real_indices=real_exclude.tolist(), excluded_artificial_indices=art_exclude.tolist(),
            postfit_scores=scores.tolist(),
            cv_rounds=cv_rounds, raw_rate_sd=sd_fraction*raw_rate+.025,
            excluded_real=len(real_exclude), excluded_artificial=len(art_exclude),
            prior_importance=importance, threshold=th, threshold_diagnostics=threshold_diag,
            included_real_training=int(train_include[:nreal].sum()),
            original_real_include=int(original_include[:nreal].sum()),
            unidentifiable_cutoff=unidentifiable_cutoff, corrected_rate=corrected_rate, raw_rate=raw_rate,
            predictor_schema=schema, cv_params=cv_params, final_fit_params=final_params)
        audit['iterations'][str(iteration+1)] = trace[str(iteration+1)]
    if np.ptp(scores) < 1e-8:
        audit['rate_correction'] = rate_trace
        audit['constant_classifier_scores'] = True
        return None, None, {'reason': 'constant_classifier_scores', 'iterations': trace,
                           'selected_features': len(features), 'pca_dimensions': rank,
                           'rates': rate_trace, 'unidentifiable_cutoff': unidentifiable_cutoff,
                           'audit': audit, 'ablation': ablation or 'full_s5'}
    corrected_rate, final_hhat = _corrected_rate(raw_rate, clusters=clusters,
        artificial_scores=None if clusters is not None else scores[nreal:], n_real=nreal)
    final_sd_fraction = .5 if legacy_training or ablation == 'legacy_sd' else .3
    final_indices = np.r_[np.arange(nreal), nreal+np.flatnonzero(~origin_removed)]
    th, diagnostics = _threshold(scores[final_indices], nreal, corrected_rate, train_include[final_indices],
        raw_rate=raw_rate, sd_rate_fraction=final_sd_fraction)
    diagnostics.update(raw_rate=raw_rate, corrected_rate=corrected_rate,
                       raw_rate_sd=final_sd_fraction*raw_rate+.025,
                       final_unidentifiable_fraction=final_hhat)
    audit['final_threshold'] = float(th)
    audit['final_threshold_diagnostics'] = diagnostics
    return scores[:nreal], th, dict(reason='assessed', selected_features=len(features),
        pca_dimensions=rank, pca_seed=pca_seed, knn_k=np.array(ks), iterations=trace,
        threshold_diagnostics=diagnostics, artificial_count=n_artificial,
        raw_expected_rate=raw_rate, corrected_expected_rate=corrected_rate,
        rate_correction=rate_trace, unidentifiable_cutoff=unidentifiable_cutoff,
        parent_mode='within_library_only', simulated_same_parent=int((a == b).sum()),
        audit=audit, ablation=ablation or 'full_s5')


def _ensemble_library(x, *, policy, seed, **kwargs):
    from benchmarks.scdblfinder.experiments._scdblfinder_simulation import ensemble_seeds, aggregate_members
    members=[]; details=[]; thresholds=[]
    for member_seed in ensemble_seeds(seed):
        score,threshold,detail=_score_library(x,seed=member_seed,policy=policy,**kwargs)
        details.append(detail)
        if score is None or threshold is None:
            return None,None,dict(reason='ensemble_member_unassessed',members=details)
        members.append(score);thresholds.append(threshold)
    scores,threshold=aggregate_members(members,thresholds)
    import json
    return scores,threshold,dict(reason='assessed',ensemble_seeds=ensemble_seeds(seed),
        aggregation='arithmetic_mean_score_margin',member_scores=np.asarray(members),
        member_thresholds=thresholds,
        audit=dict(policy=policy+'-ensemble',member_audits_json=json.dumps([d['audit'] for d in details]),
                   final_threshold=threshold,aggregation='mean_score_ge_mean_native_threshold'))
