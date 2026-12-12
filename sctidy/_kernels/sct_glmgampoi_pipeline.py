"""Bounded fixed-offset SCT integration; no runtime R or general-design claim.

Use raw CR NB alpha for SCT theta, but refit beta at the local NB-alpha
trend as glmGamPoi 1.18.0/1.26.0 does. QL posterior is deliberately not consumed.
The intercept-design overdispersion (``glmGamPoi:::conventional_overdispersion_mle``)
is the exact glmGamPoi 1.26.0 port in ``sctidy._kernels.glmgampoi_overdisp`` (R 4.6.2
``nlminb``/PORT port in ``sctidy._r.nlminb``). The glmGamPoi_offset raw fit follows
sctransform 0.4.3 ``get_model_pars``: one ``glm_gp(~ 1, offset = log(10^log10_umi),
size_factors = FALSE)`` per 500-gene bin, ported bitwise in ``_glmgampoi_overdisp``.
"""
import math

import numpy as np
from sctidy._kernels.glmgampoi_overdisp import conventional_overdispersion_mle
from sctidy._kernels.sct_kernels import _bw_sj, _smooth, _outliers

# exp(log(1e-16)) and exp(log(1e16)): the nlminb bounds in alpha.
_PORT_LOWER = math.exp(math.log(1e-16))
_PORT_UPPER = math.exp(math.log(1e16))
_PORT_SCORE_KIND = ('glmGamPoi 1.26.0 conventional_overdispersion_mle: R 4.6.2 nlminb (PORT) on '
                    'log(alpha) with the fallback chain (sctidy._kernels.glmgampoi_overdisp)')


def _glmgampoi_dispersion(y, mu):
    """Intercept-design Cox-Reid overdispersion, glmGamPoi 1.26.0 exactly.

    ``glmGamPoi::overdispersion_mle(y, mean = mu, model_matrix = NULL,
    do_cox_reid_adjustment = TRUE)`` as called by ``sctransform:::fit_overdisp_mle``
    and by ``glm_gp`` for ``design = ~ 1``: all-zero counts give 0; zero Mu is
    replaced by 1e-6; a negative score at alpha = 1e-8 gives 0 (``far-left``
    Poisson boundary); otherwise ``nlminb`` on log(alpha) in [1e-16, 1e16] from the
    moment start, retried without Hessian and then without the Cox-Reid term when
    it does not converge (``sctidy._kernels.glmgampoi_overdisp``). R returns the estimate of
    the last ``nlminb`` call whatever its convergence code, and so does this
    function. ``status``: ``all_zero``, ``poisson_boundary``, ``converged`` (last
    ``nlminb`` call converged) or ``not_converged``; ``stage`` names the call that
    produced the estimate; ``objective`` is that call's objective (negative
    log-likelihood, Cox-Reid adjusted unless ``stage`` is
    ``nlminb_gradient_no_cr``); ``iterations`` and ``message`` are R's.
    """
    r = conventional_overdispersion_mle(np.asarray(y, dtype=float), np.asarray(mu, dtype=float),
                                        do_cox_reid_adjustment=True, max_iter=200)
    alpha = float(r['estimate'])
    stage = r['stage']
    if stage == 'all_zero':
        status = boundary = 'all_zero'
    elif stage == 'far_left':
        status = boundary = 'poisson_boundary'
    else:
        status = 'converged' if r['convergence'] == 0 else 'not_converged'
        boundary = ('upper_boundary' if alpha == _PORT_UPPER else
                    'lower_boundary' if alpha == _PORT_LOWER else None)
    # AnnData-storable values: -1 / (0, 0) when no nlminb call was made.
    return dict(alpha=alpha, objective=float(r['objective']), iterations=int(r['iterations']),
                message=r['message'], stage=stage,
                nlminb_convergence=-1 if r['convergence'] is None else int(r['convergence']),
                evaluations=np.asarray(r['evaluations'] or (0, 0), dtype=np.int64),
                converged=status == 'converged', status=status,
                boundary=boundary, search_domain=(0.0, 1e-16, 1e16), score_kind=_PORT_SCORE_KIND)


# Every outcome is a value R returns (R uses the last nlminb estimate even when it
# reports non-convergence), so no outcome is an optimizer failure.
_USABLE_DISPERSION = ('converged', 'not_converged', 'poisson_boundary', 'all_zero')


def _diff_theta_hits(ratio):
    """Positions where get_model_pars assigns theta = Inf (theta_mm/theta_mle < 1e-3).

    Pinned get_model_pars uses ``rownames(model_pars[mask, ])``: a single hit drops
    to a vector whose rownames are NULL, so exactly one hit assigns nothing.
    """
    with np.errstate(invalid='ignore'):
        hits = np.flatnonzero(np.asarray(ratio) < .001)
    return hits if len(hits) > 1 else hits[:0]


def _fit_batch_raw(counts, batch_design, *, method='glmGamPoi', theta_given=None,
                   exclude_poisson=False):
    """Private partition-1 raw fit; no SCT smoothing or derived outputs.

    The offset batch branch has zero offset and free batch-specific depth
    slopes. Full-design CR is essential: the scalar offset fitter is invalid.
    Counts are selected genes x selected cells; depth must already have been
    computed from the full source before selection by the caller.
    """
    from sctidy._kernels.sct_glmgampoi_design import _design

    if method not in ('glmGamPoi', 'glmGamPoi_offset', 'nb_theta_given'):
        raise ValueError('unsupported source batch raw method')
    if not isinstance(exclude_poisson, (bool, np.bool_)):
        raise ValueError('exclude_poisson must be boolean')
    x = np.asarray(batch_design['matrix'])
    _design(x, counts.shape[1])
    if method == 'glmGamPoi_offset' and not any(
            name.startswith('log_umi:') for name in batch_design['coefficient_names']):
        raise ValueError('batch offset branch requires log_umi interactions')
    if method == 'nb_theta_given':
        theta = np.asarray(theta_given)
        if (theta.shape != (counts.shape[0],) or theta.dtype.kind not in 'iuf'
                or np.isnan(theta).any() or np.any(theta <= 0)):
            raise ValueError('theta_given must match selected genes and be positive or +Inf')
        with np.errstate(over='ignore'):
            alpha = 1/theta
        if not np.isfinite(alpha).all():
            raise ValueError('unrepresentable supplied alpha')
        options = dict(overdispersion=alpha, overdispersion_shrinkage=False)
    else:
        if theta_given is not None:
            raise ValueError('theta_given is only supported with nb_theta_given')
        options = dict(overdispersion=True, overdispersion_shrinkage=True)
    from sctidy._kernels.sct_glmgampoi_design import _fit_glmgampoi
    model = _fit_glmgampoi(counts, x, offset=0., size_factors=False,
                          poisson_objective_ties=True, **options)
    for j, d in enumerate(model['diagnostics']):
        if not d['usable']:
            raise ValueError(f"batch raw gene {j} failed: {d['status']}; no fallback")
    source_theta = (theta.astype(float, copy=True) if method == 'nb_theta_given'
                    else model['theta'].copy())
    if method != 'nb_theta_given' and not exclude_poisson:
        source_theta = np.minimum(source_theta, model['mu'].mean(axis=1)/1e-4)
    return dict(model=model, parameters=np.column_stack([source_theta, model['beta']]),
                coefficient_names=list(batch_design['coefficient_names']),
                source_method=method, offset_policy='zero; batch-specific slopes are fitted',
                regularization='not implemented in partition 1')


def _regularize_batch(raw_parameters, counts, cell_attr, batch_design, *,
                      gene_ids, step1_gene_ids, step1_cell_ids,
                      theta_regularization='od_factor', bw_adjust=3,
                      gmean_eps=1, use_geometric_mean=True,
                      exclude_poisson=False, fix_slope=False,
                      fix_intercept=False):
    """Pinned reg_model_pars batch branch, isolated from raw fit stopping.

    Counts are full eligible cells x genes in the supplied exact ID order.
    Step-1 raw rows follow step1_gene_ids, not full-gene or sorted ID order.
    Source locally disables exclude_poisson/fix_slope, NOT earlier sampling
    or raw-theta rules. No nonreg, correction, public API or runtime R here.
    """
    import re
    import pandas as pd
    from scipy import sparse
    from sctidy._kernels.sct_sampling import _gene_abundance, _abundance_options

    _abundance_options(gmean_eps, use_geometric_mean)
    for key, value in [('exclude_poisson', exclude_poisson),
                       ('fix_slope', fix_slope), ('fix_intercept', fix_intercept)]:
        if not isinstance(value, (bool, np.bool_)):
            raise ValueError(f'{key} must be boolean')
    if fix_intercept:
        # Source's global (Intercept) replacement is absent from batch design.
        raise ValueError('source batch fix_intercept has no (Intercept) column')
    if theta_regularization not in ('od_factor', 'log_theta'):
        raise ValueError('unsupported theta_regularization')
    if (isinstance(bw_adjust, (bool, np.bool_)) or
            not isinstance(bw_adjust, (int, float, np.integer, np.floating)) or
            not np.isfinite(bw_adjust) or bw_adjust <= 0):
        raise ValueError('bw_adjust must be finite and positive')
    def exact_ids(values, label):
        ids = pd.Index(values)
        if ids.has_duplicates or ids.hasnans or len(ids) == 0:
            raise ValueError(f'{label} must be nonempty unique exact IDs')
        return ids
    genes = exact_ids(gene_ids, 'gene_ids')
    step_genes = exact_ids(step1_gene_ids, 'step1_gene_ids')
    cells = exact_ids(cell_attr.index, 'cell_attr index')
    step_cells = exact_ids(step1_cell_ids, 'step1_cell_ids')
    gi, ci = genes.get_indexer(step_genes), cells.get_indexer(step_cells)
    if np.any(gi < 0) or np.any(ci < 0):
        raise ValueError('step1 IDs must belong to the full exact axes')
    if counts.shape != (len(cells), len(genes)):
        raise ValueError('counts axes must match cell_attr and gene_ids')
    c = sparse.csr_matrix(counts, dtype=float, copy=True)
    if not np.isfinite(c.data).all() or np.any(c.data < 0):
        raise ValueError('counts must be finite and nonnegative')
    names = list(batch_design['coefficient_names'])
    batch_column = batch_design['batch_column']
    if len(set(names)) != len(names) or batch_column not in cell_attr:
        raise ValueError('invalid batch coefficient schema')
    batch = cell_attr[batch_column]
    if (not isinstance(batch.dtype, pd.CategoricalDtype) or batch.isna().any()
            or list(batch.cat.categories) != list(batch_design['levels'])):
        raise ValueError('batch categorical schema mismatch')
    for level in batch.cat.categories:
        if not np.any((batch.iloc[ci] == level).to_numpy()):
            raise ValueError('step1 cells dropped batch levels')
    raw = np.asarray(raw_parameters, dtype=float)
    if (raw.shape != (len(gi), len(names)+1) or
            not np.isfinite(raw[:, 1:]).all() or np.isnan(raw[:, 0]).any()
            or np.any(raw[:, 0] <= 0)):
        raise ValueError('invalid raw parameter axes or values')
    abundance = _gene_abundance(c, gmean_eps, use_geometric_mean)
    if not np.all(abundance > 0):
        raise ValueError('full genes must have positive abundance')
    x = np.log10(abundance)
    with np.errstate(divide='ignore'):
        dispersion = (np.log10(raw[:, 0]) if theta_regularization == 'log_theta'
                      else np.log10(1+abundance[gi]/raw[:, 0]))
    if not np.isfinite(dispersion).all():
        raise ValueError('source outlier calculation requires finite dispersion transform')
    transformed = np.column_stack([dispersion, raw[:, 1:]])
    out = np.logical_or.reduce([_outliers(v, x[gi]) for v in transformed.T])
    support = gi[~out]
    if len(support) < 2:
        raise ValueError('too few non-outlier genes for SJ regularization')
    bandwidth = _bw_sj(x[support])*bw_adjust
    points = np.clip(x, x[support].min(), x[support].max())
    def source_smooth(sx, values, px):
        # R ksmooth returns NA when its truncated normal window is empty.
        covered = np.any(abs(px[:, None]-sx) <= bandwidth*.3706506*4, axis=1)
        result = np.full(len(px), np.nan)
        result[covered] = _smooth(sx, values, px[covered], bandwidth)
        return result
    fitted_dispersion = source_smooth(x[support], dispersion[~out], points)
    beta = np.full((len(genes), len(names)), np.nan)
    batch_abundance = {}
    # R unique() is encounter order, not categorical level order. grepl is
    # deliberately source regex matching, including overlapping batch labels.
    for level in batch.unique():
        full_mask = (batch == level).to_numpy()
        selected = full_mask & cells.isin(step_cells)
        with np.errstate(divide='ignore'):
            sx = np.log10(_gene_abundance(c[selected][:, support], gmean_eps,
                                          use_geometric_mean))
            px = np.log10(_gene_abundance(c[full_mask], gmean_eps,
                                          use_geometric_mean))
        finite = sx[np.isfinite(sx)]
        if len(finite) == 0:
            raise ValueError('source batch support has no finite abundance')
        sx[np.isneginf(sx)] = finite.min()
        px = np.maximum(px, sx.min())  # Source has NO upper clamp here.
        batch_abundance[str(level)] = dict(support_log_abundance=sx,
                                           evaluation_log_abundance=px)
        for j, name in enumerate(names):
            if re.search(batch_column+str(level), name):
                beta[:, j] = source_smooth(sx, raw[~out, j+1], px)
    with np.errstate(divide='ignore', over='ignore'):
        theta = (10**fitted_dispersion if theta_regularization == 'log_theta'
                 else abundance/(10**fitted_dispersion-1))
    return dict(parameters=np.column_stack([theta, beta]),
                parameter_names=['theta']+names, gene_ids=genes.to_numpy(),
                step1_gene_ids=step_genes.to_numpy(), step1_cell_ids=step_cells.to_numpy(),
                support_gene_ids=genes[support].to_numpy(), outliers=out,
                global_log_abundance=x, bandwidth=float(bandwidth),
                batch_abundance=batch_abundance,
                requested_controls=dict(exclude_poisson=bool(exclude_poisson),
                                        fix_slope=bool(fix_slope)),
                effective_controls=dict(exclude_poisson=False, fix_slope=False))


def _batch_inputs(counts, parameters, cell_attr, latent_var, batch_column, gene_ids):
    """Validate exact private axes and rebuild the full-cell source design."""
    import pandas as pd
    from scipy import sparse
    from sctidy._kernels.sct_glmgampoi_design import _batch_design

    genes = pd.Index(gene_ids)
    cells = cell_attr.index
    if (genes.has_duplicates or genes.hasnans or not len(genes)
            or cells.has_duplicates or cells.hasnans or not len(cells)):
        raise ValueError('batch axes require nonempty unique exact IDs')
    c = sparse.csr_matrix(counts, dtype=float, copy=True)
    if (c.shape != (len(cells), len(genes)) or not np.isfinite(c.data).all()
            or np.any(c.data < 0)):
        raise ValueError('invalid batch counts or exact axes')
    design = _batch_design(cell_attr, latent_var, batch_column)
    pars = np.asarray(parameters, dtype=float)
    if (pars.shape != (len(genes), len(design['coefficient_names'])+1)
            or np.isnan(pars[:, 0]).any() or np.any(pars[:, 0] <= 0)
            or not np.isfinite(pars[:, 1:]).all()):
        raise ValueError('nonfinite smooth output or invalid regularized parameters; no fallback')
    return c, pars, design, genes.to_numpy(copy=True)


def _fit_batch_nonreg(counts, parameters, cell_attr, latent_var, nonreg_var,
                      batch_column, *, gene_ids):
    """Private pinned full-cell fixed-theta NB with regularized logMu offset."""
    from sctidy._kernels.sct_glmgampoi_design import _batch_design
    c, pars, design, genes = _batch_inputs(
        counts, parameters, cell_attr, latent_var, batch_column, gene_ids)
    nonreg = _batch_design(cell_attr, nonreg_var, batch_column)
    coefficients, diagnostics = _fit_nonreg(c, pars, design['matrix'], nonreg['matrix'])
    return dict(coefficients=coefficients, coefficient_names=nonreg['coefficient_names'],
                gene_ids=genes, cell_ids=cell_attr.index.to_numpy(copy=True),
                log_mu_offset=pars[:, 1:] @ design['matrix'].T,
                design=nonreg, diagnostics=diagnostics)


def _derive_batch(counts, parameters, cell_attr, latent_var, batch_column, *, gene_ids,
                  nonreg_var=(), nonreg_coefficients=None, min_variance=-np.inf,
                  scale_factor=None, residual_type='pearson', return_corrected_umi=True,
                  as_is=False, do_round=True, do_pos=True):
    """Private source arithmetic; correction excludes nonreg and retains batch.

    Target model.matrix is rebuilt AFTER source numeric median substitution.
    Factor latent terms are legal for residuals/as_is but source correct rejects
    them for median substitution. No dummy-column medians or additive proxy.
    """
    from sctidy._kernels.sct_glmgampoi_design import _batch_design
    c, pars, design, genes = _batch_inputs(
        counts, parameters, cell_attr, latent_var, batch_column, gene_ids)
    for name, value in [('as_is', as_is), ('do_round', do_round), ('do_pos', do_pos),
                        ('return_corrected_umi', return_corrected_umi)]:
        if not isinstance(value, (bool, np.bool_)):
            raise ValueError(f'{name} must be boolean')
    if residual_type not in ('pearson', 'deviance', 'none'):
        raise ValueError('unknown residual_type')
    if return_corrected_umi and residual_type != 'pearson':
        raise ValueError('corrected UMI requires Pearson residuals')
    if (scale_factor is not None and
            (isinstance(scale_factor, (bool, np.bool_)) or not np.isscalar(scale_factor)
             or not np.isfinite(scale_factor) or scale_factor <= 0)):
        raise ValueError('scale_factor must be finite and positive')
    if isinstance(min_variance, str):
        if min_variance not in ('umi_median', 'model_mean', 'model_median'):
            raise ValueError('unknown min_variance')
    elif (isinstance(min_variance, (bool, np.bool_)) or not np.isscalar(min_variance)
          or np.isnan(min_variance) or min_variance == np.inf):
        raise ValueError('invalid min_variance')
    linear = design['matrix'] @ pars[:, 1:].T
    if nonreg_var:
        nd = _batch_design(cell_attr, nonreg_var, batch_column)
        nb = np.asarray(nonreg_coefficients, dtype=float)
        if nb.shape != (len(genes), nd['matrix'].shape[1]) or not np.isfinite(nb).all():
            raise ValueError('invalid nonreg coefficient axes or values')
        linear += nd['matrix'] @ nb.T
    elif nonreg_coefficients is not None:
        raise ValueError('nonreg coefficients require nonreg_var')
    result = dict(gene_ids=genes, cell_ids=cell_attr.index.to_numpy(copy=True),
                  coefficient_names=design['coefficient_names'])
    if residual_type == 'none':
        return dict(result, residual=None, corrected=None)
    with np.errstate(over='ignore'):
        mu = np.exp(linear)
    if not np.isfinite(mu).all() or np.any(mu <= 0):
        raise ValueError('nonfinite batch mean; no fallback')
    theta = pars[:, 0]
    variance = mu+mu**2/theta
    floor = ((np.median(c.data[c.data > 0])/5)**2 if min_variance == 'umi_median'
             else np.mean(mu, axis=0) if min_variance == 'model_mean'
             else np.median(mu, axis=0) if min_variance == 'model_median'
             else min_variance)
    y = c.toarray()
    residual = ((y-mu)/np.sqrt(np.maximum(variance, floor)) if residual_type == 'pearson'
                else np.column_stack([_signed_deviance(y[:, j], mu[:, j], t)
                                      for j, t in enumerate(theta)]))
    corrected = None
    target = None
    if return_corrected_umi:
        attrs = cell_attr.copy(deep=True)
        if not as_is:
            for term in latent_var:
                # R class must be exactly numeric, not integer/logical/factor.
                if attrs[term].dtype.kind != 'f':
                    raise ValueError('source correct median requires numeric (float) latent metadata')
                attrs[term] = float(np.median(attrs[term]))
        if scale_factor is not None:
            attrs['log_umi'] = np.log10(scale_factor)
        target = _batch_design(attrs, latent_var, batch_column, _check_rank=False)
        if target['coefficient_names'] != design['coefficient_names']:
            raise ValueError('correction design schema changed')
        with np.errstate(over='ignore'):
            mu0 = np.exp(target['matrix'] @ pars[:, 1:].T)
            corrected = mu0+residual*np.sqrt(mu0+mu0**2/theta)
        if do_round:
            corrected = np.rint(corrected)
        if do_pos:
            corrected = np.maximum(corrected, 0)
    if not np.isfinite(residual).all() or (corrected is not None and not np.isfinite(corrected).all()):
        raise ValueError('nonfinite batch residual/correction; no fallback')
    return dict(result, residual=residual, corrected=corrected, mu=mu,
                correction_design=target, variance_floor=floor)


def _fit_library_batch(counts, cell_attr, batch_design, *, gene_ids, selection,
                       min_cells, method, theta_given, latent_var, nonreg_var,
                       do_regularize, exclude_poisson, theta_regularization,
                       bw_adjust, gmean_eps, use_geometric_mean, **outputs):
    """Public integration of accepted private stages; preserve exact axes."""
    from sctidy._kernels.sct_glmgampoi_design import _batch_design
    genes = np.asarray(gene_ids, dtype=str)
    eligible = np.flatnonzero(np.asarray((counts > 0).sum(axis=0)).ravel() >= min_cells)
    selected = selection['genes']
    cells = selection['cells']
    sd = _batch_design(cell_attr.iloc[cells], latent_var, batch_design['batch_column'])
    raw = _fit_batch_raw(counts[cells][:, selected].T, sd, method=method,
        theta_given=None if theta_given is None else theta_given[selected],
        exclude_poisson=exclude_poisson)
    raw_pars = raw['parameters'].copy()
    if exclude_poisson:
        # get_model_pars applies the full-eligible moment ratio after raw fitting.
        mean = np.asarray(counts.mean(axis=0)).ravel()[selected]
        variance = (np.asarray(counts.power(2).sum(axis=0)).ravel()[selected]
                    - counts.shape[0]*mean**2)/(counts.shape[0]-1)
        with np.errstate(divide='ignore', invalid='ignore'):
            ratio = mean**2/(variance-mean)/raw_pars[:, 0]
        raw_pars[_diff_theta_hits(ratio), 0] = np.inf
    raw_pars[:, 0] = np.maximum(raw_pars[:, 0], 1e-7)
    reg = {}
    if do_regularize:
        reg = _regularize_batch(raw_pars, counts[:, eligible], cell_attr, batch_design,
            gene_ids=genes[eligible], step1_gene_ids=genes[selected],
            step1_cell_ids=cell_attr.index[cells], theta_regularization=theta_regularization,
            bw_adjust=bw_adjust, gmean_eps=gmean_eps,
            use_geometric_mean=use_geometric_mean, exclude_poisson=exclude_poisson)
        fitted, modeled = reg['parameters'], eligible
    else:
        fitted, modeled = raw_pars, selected
    # Always validate smoothing, even when outputs are explicitly disabled.
    _batch_inputs(counts[:, modeled], fitted, cell_attr, latent_var,
                  batch_design['batch_column'], genes[modeled])
    nonreg = None
    diag = dict(raw_parameters=raw_pars, raw_gene_ids=genes[selected],
                modeled_gene_ids=genes[modeled], cell_ids=cell_attr.index.to_numpy(dtype=str),
                coefficient_names=batch_design['coefficient_names'],
                raw_offset_policy=raw['offset_policy'])
    if reg:
        diag['regularization'] = reg
    if nonreg_var:
        nr = _fit_batch_nonreg(counts[:, modeled], fitted, cell_attr, latent_var,
            nonreg_var, batch_design['batch_column'], gene_ids=genes[modeled])
        nonreg = nr['coefficients']
        diag.update(nonreg_coefficients=nonreg,
                    nonreg_coefficient_names=nr['coefficient_names'], nonreg=nr['diagnostics'])
    derived = _derive_batch(counts[:, modeled], fitted, cell_attr, latent_var,
        batch_design['batch_column'], gene_ids=genes[modeled], nonreg_var=nonreg_var,
        nonreg_coefficients=nonreg, **outputs)
    pars = np.full((counts.shape[1], fitted.shape[1]+2), np.nan)
    pars[modeled, :-2] = fitted
    pars[modeled, -2:] = 0
    if reg:
        pars[selected, -1] = reg['outliers']
    r = None
    c = None
    if derived['residual'] is not None:
        r = np.full(counts.shape, np.nan); r[:, modeled] = derived['residual']
    if derived['corrected'] is not None:
        c = np.zeros(counts.shape); c[:, modeled] = derived['corrected']
    return r, c, pars, diag


def _fixed_intercept(eligible_counts, geometric=False):
    """Pinned fixed-control offset: eligible genes, full cells, eps=1 always."""
    from sctidy._kernels.sct_sampling import _gene_abundance
    mean = (_gene_abundance(eligible_counts) if geometric else
            np.asarray(eligible_counts.mean(axis=0)).ravel())
    return np.log(mean)-np.log(float(np.asarray(eligible_counts.sum(axis=1)).mean()))


def _fixed_mu(intercept, log_umi):
    """``exp(fma(log(10), log_umi, intercept))`` per entry with C libm (R BLAS / exp)."""
    from sctidy._kernels.glmgampoi_overdisp import _libm_fma
    l10 = math.log(10)
    return np.array([[math.exp(_libm_fma(l10, u, a)) for u in log_umi] for a in intercept])


def _fit_library_design(counts, min_cells, design, selection=None,
                        theta_regularization='od_factor', bw_adjust=3,
                        do_regularize=True, exclude_poisson=True, compute_outputs=True,
                        gmean_eps=1, use_geometric_mean=True,
                        fix_intercept=False, fix_slope=False,
                        use_geometric_mean_offset=False, theta_given=None):
    """Full numeric latent-var SCT; upstream regularized terms, not nonreg OLS.

    All design columns correspond to sctransform latent_var (including its
    intercept). Upstream latent_var_nonreg is a distinct fixed-theta offset
    fit and is deliberately not represented by this interface.
    """
    from sctidy._kernels.sct_glmgampoi_model import fit_glmgampoi

    n, p = counts.shape
    detected = np.asarray((counts > 0).sum(axis=0)).ravel()
    indices = np.flatnonzero(detected >= min_cells)
    c = counts[:, indices].astype(float)
    mean = np.asarray(c.mean(axis=0)).ravel()
    variance = (np.asarray(c.power(2).sum(axis=0)).ravel()-n*mean**2)/(n-1)
    from sctidy._kernels.sct_sampling import _gene_abundance
    gmean = _gene_abundance(c, gmean_eps, use_geometric_mean)
    x = np.log10(gmean)
    poisson = (variance <= mean) | (mean < .001)
    step = np.flatnonzero(variance > mean)
    if not (do_regularize and exclude_poisson):
        step = np.arange(len(indices))
    if do_regularize and len(step) < 5:
        raise ValueError('Too few overdispersed genes for SCT regularization')
    cells = np.arange(n) if selection is None else selection['cells']
    if selection is not None:
        step = np.searchsorted(indices, selection['genes'])
    if theta_given is not None:
        # Source nb_theta_given is a fixed-theta NB mean, not glm_gp shrinkage.
        supplied = np.asarray(theta_given)[indices[step]]
        model = fit_glmgampoi(c[cells][:, step].T, np.asarray(design)[cells],
                             size_factors=False, overdispersion=1/supplied,
                             overdispersion_shrinkage=False)
        # Preserve the supplied theta without a round-trip inverse.
        model['theta'] = supplied.copy()
    elif fix_intercept or fix_slope:
        if design.shape[1] != 2:
            raise ValueError('source fixed-Mu branch requires intercept and log_umi only')
        intercept = _fixed_intercept(c, use_geometric_mean_offset)
        # sctransform: exp(tcrossprod(pars[, -1], model.matrix(~ log_umi))); R's BLAS forms
        # each eta as one fused multiply-add, log_umi = log10(colSums(umi)) (C library).
        log_umi = np.array([math.log10(v) for v in np.asarray(counts.sum(axis=1)).ravel()[cells]])
        if not np.allclose(log_umi, np.asarray(design, dtype=float)[cells, 1], rtol=0, atol=1e-12):
            raise ValueError('source fixed-Mu branch requires design column 2 = log10 library depth')
        mu = _fixed_mu(intercept[step], log_umi)
        alpha = []; stages = []
        for k, j in enumerate(step):
            # sctransform:::fit_overdisp_mle: overdispersion_mle(umi, mu, model_matrix = NULL,
            # do_cox_reid_adjustment = TRUE) -> intercept design.
            d = _glmgampoi_dispersion(c[cells, j].toarray().ravel(), mu[k])
            d['usable'] = d['status'] in _USABLE_DISPERSION
            d['search_domain'] = np.asarray(d['search_domain'], dtype=float)
            alpha.append(d['alpha']); stages.append(d)
        alpha = np.asarray(alpha)
        model = dict(theta=np.divide(1., alpha, out=np.full_like(alpha, np.inf), where=alpha>0),
            beta=np.column_stack([intercept[step], np.full(len(step), np.log(10))]),
            alpha=alpha, alpha_for_mean=alpha.copy(), mu=mu, diagnostics=stages,
            residual_df=len(cells)-1, rank=1,
            sequence='source fixed Mu -> intercept-design CR alpha; no mean/trend/QL refit',
            numerical_policy='glmGamPoi 1.26.0 conventional_overdispersion_mle (exact port: '
                             'R 4.6.2 nlminb/PORT, fallback chain, far-left Poisson boundary)')
    else:
        # Same Poisson tie rule as the batch path: a near-Poisson gene whose alpha=1e-16 objective
        # beats alpha=0 only by float roundoff is fitted as Poisson instead of aborting the run.
        from sctidy._kernels.sct_glmgampoi_design import _fit_glmgampoi
        model = _fit_glmgampoi(c[cells][:, step].T, np.asarray(design)[cells], size_factors=False,
                               overdispersion=True, overdispersion_shrinkage=True,
                               poisson_objective_ties=True)
    for k, d in enumerate(model['diagnostics']):
        if not d['usable']:
            raise ValueError(f"glmGamPoi raw gene {indices[step[k]]} failed: {d['status']}; no fallback")
    # SCT consumes inverse RAW alpha, and coefficients refitted at NB trend.
    # QL posterior is never a theta. exclude_poisson=True allows infinite theta.
    raw = np.full((len(indices), design.shape[1]+1), np.nan)
    raw[step] = np.column_stack([model['theta'], model['beta']])
    before_sct = raw.copy()
    if not exclude_poisson and theta_given is None and not (fix_intercept or fix_slope):
        raw[step, 0] = np.minimum(raw[step, 0], model['mu'].mean(axis=1)/1e-4)
    if not do_regularize:
        return _unregularized_result(counts, indices, step, raw, before_sct, model,
                                     design, exclude_poisson, compute_outputs=compute_outputs)
    if exclude_poisson and (selection is not None or fix_intercept or fix_slope or theta_given is not None):
        with np.errstate(divide='ignore', invalid='ignore'):
            ratio = mean[step]**2/(variance[step]-mean[step])/raw[step, 0]
        raw[step[_diff_theta_hits(ratio)], 0] = np.inf
    raw[step, 0] = np.maximum(raw[step, 0], 1e-7)
    dispersion = (np.log10(raw[step, 0]) if theta_regularization == 'log_theta'
                  else np.log10(1+gmean[step]/raw[step, 0]))
    # Actual reg_model_pars tests EVERY latent-var coefficient for outliers.
    out = _outliers(dispersion, x[step])
    if exclude_poisson or not (fix_intercept or fix_slope or theta_given is not None):
        out |= ~np.isfinite(raw[step, 0])
    for column in range(1, raw.shape[1]):
        out |= _outliers(raw[step, column], x[step])
    support = step[~out & (~poisson[step] if exclude_poisson else True)]
    if len(support) < 5:
        raise ValueError('Too few non-outlier genes for SCT regularization')
    bandwidth = _bw_sj(x[support])*bw_adjust
    points = np.clip(x, x[support].min(), x[support].max())
    disp_support = (np.log10(raw[support, 0]) if theta_regularization == 'log_theta'
                    else np.log10(1+gmean[support]/raw[support, 0]))
    smoothed = _smooth(x[support], disp_support, points, bandwidth)
    theta = (10**smoothed if theta_regularization == 'log_theta'
             else gmean/np.expm1(smoothed*np.log(10)))
    beta = np.column_stack([_smooth(x[support], raw[support, k], points, bandwidth)
                            for k in range(1, raw.shape[1])])
    if exclude_poisson:
        theta[poisson] = np.inf
        beta[poisson] = 0.
        beta[poisson, 0] = np.log(mean[poisson]/float(np.asarray(c.sum(axis=1)).mean()))
        beta[poisson, 1] = np.log(10)
    if fix_intercept:
        beta[:, 0] = _fixed_intercept(c, use_geometric_mean_offset)
    if fix_slope:
        beta[:, 1] = np.log(10)
    if not (np.all((theta > 0) & (np.isfinite(theta) | np.isposinf(theta)))
            and np.isfinite(beta).all()):
        raise ValueError('glmGamPoi invalid regularized parameters; no fallback')
    floor = (np.median(c.data[c.data > 0])/5)**2
    # correct() replaces EVERY numeric latent_var by its median, not only depth.
    reference = np.median(np.asarray(design), axis=0)
    reference[0] = 1.
    residual = np.full((n, p), np.nan) if compute_outputs else None
    corrected = np.zeros((n, p)) if compute_outputs else None
    for k, j in (enumerate(indices) if compute_outputs else ()):
        with np.errstate(over='ignore', invalid='ignore'):
            mu = np.exp(np.asarray(design) @ beta[k])
            var = mu+mu**2/theta[k]
            r = (c[:, k].toarray().ravel()-mu)/np.sqrt(np.maximum(var, floor))
            mu0 = np.exp(reference @ beta[k])
            corrected[:, j] = np.maximum(0, np.rint(mu0+r*np.sqrt(mu0+mu0**2/theta[k])))
        if not (np.isfinite(mu).all() and (mu > 0).all() and np.isfinite(r).all()
                and np.isfinite(corrected[:, j]).all()):
            raise ValueError('glmGamPoi numerical residual/corrected UMI failure')
        residual[:, j] = r
    pars = np.full((p, design.shape[1]+3), np.nan)
    pars[indices, :design.shape[1]+1] = np.column_stack([theta, beta])
    pars[indices, -2] = poisson; pars[indices[step], -1] = out
    raw_pars = np.full((p, raw.shape[1]), np.nan); raw_pars[indices] = before_sct
    gene = dict(detected_cells=detected, eligible=detected >= min_cells,
                raw_parameters=raw_pars, raw_alpha=np.full(p, np.nan),
                nb_alpha_trend=np.full(p, np.nan),
                regularization_support=np.zeros(p, dtype=bool),
                parameter_valid=np.zeros(p, dtype=bool),
                fit_status=np.where(detected == 0, 'all_zero_ineligible', 'ineligible').astype('<U32'))
    gene['fit_status'][indices] = ('poisson_replacement' if selection is None and exclude_poisson
                                   else 'regularized_only')
    if exclude_poisson:
        gene['fit_status'][indices[poisson]] = 'poisson_replacement'
    gene['fit_status'][indices[step]] = [d['status'] for d in model['diagnostics']]
    gene['raw_alpha'][indices[step]] = model['alpha']
    gene['nb_alpha_trend'][indices[step]] = model['alpha_for_mean']
    gene['regularization_support'][indices[support]] = True
    gene['parameter_valid'][indices] = True
    # Store diagnostics only, not a duplicate genes x cells Mu or QL posterior.
    def serial(value):
        if value is None:
            return 'not_attempted'
        if isinstance(value, dict):
            return {str(k): serial(v) for k, v in value.items()}
        if isinstance(value, tuple):
            return np.asarray(value)
        return value
    gene['stages'] = {str(indices[j]): serial(model['diagnostics'][k]) for k, j in enumerate(step)}
    diag = dict(gene=gene, bandwidth=float(bandwidth), min_variance=float(floor),
                correction_reference=reference, residual_df=model['residual_df'], rank=model['rank'],
                target_depth=float(10**reference[1]),
                raw_sequence=model['sequence'],
                numerical_policy=model['numerical_policy'],
                correction_reference_policy='median of every numeric latent_var; upstream correct(as_is=False)')
    return residual, corrected, pars, diag


def _unregularized_result(counts, indices, step, raw, before_sct, model,
                          design, exclude_poisson, trend=None, refit=None, compute_outputs=True):
    """vst no-SCT-regularization branch; retain glm_gp's own mean trend."""
    n, p = counts.shape
    detected = np.asarray((counts > 0).sum(axis=0)).ravel()
    ids = indices[step]
    mean = np.asarray(counts.mean(axis=0)).ravel()
    variance = (np.asarray(counts.power(2).sum(axis=0)).ravel()-n*mean**2)/(n-1)
    if exclude_poisson:
        with np.errstate(divide='ignore', invalid='ignore'):
            ratio = mean[ids]**2/(variance[ids]-mean[ids])/raw[step, 0]
        hits = step[ratio < .001]
        # Pinned get_model_pars uses rownames(matrix[mask, ]): R drops a
        # singleton row to a vector, whose rownames are NULL. Preserve this
        # observable source quirk rather than silently repairing its semantics.
        if len(hits) > 1:
            raw[hits, 0] = np.inf
    raw[step, 0] = np.maximum(raw[step, 0], 1e-7)
    q = 2 if design is None else design.shape[1]
    pars = np.full((p, q+3), np.nan)
    pars[ids, :2] = raw[step, :2]
    if design is None:
        pars[ids, 2] = np.log(10)
    else:
        pars[ids, 1:1+q] = raw[step, 1:]
    pars[indices, -2] = (variance[indices] <= mean[indices]) | (mean[indices] < .001)
    pars[ids, -1] = False
    raw_pars = np.full((p, before_sct.shape[1]), np.nan)
    raw_pars[indices] = before_sct
    wrapper_pars = np.full_like(raw_pars, np.nan)
    wrapper_pars[indices] = raw
    gene = dict(wrapper_parameters=wrapper_pars,
        detected_cells=detected, eligible=np.isin(np.arange(p), indices),
        raw_parameters=raw_pars, raw_alpha=np.full(p, np.nan),
        nb_alpha_trend=np.full(p, np.nan), regularization_support=np.zeros(p, dtype=bool),
        parameter_valid=np.isin(np.arange(p), ids),
        fit_status=np.where(detected == 0, 'all_zero_ineligible', 'ineligible').astype('<U40'))
    gene['fit_status'][indices] = 'sampled_detection_ineligible'
    gene['fit_status'][ids] = [d['status'] for d in model['diagnostics']]
    gene['raw_alpha'][ids] = model['alpha']
    gene['nb_alpha_trend'][ids] = model['alpha_for_mean'] if trend is None else trend
    def serial(value):
        if value is None:
            return 'not_attempted'
        if isinstance(value, dict):
            return {str(k): serial(v) for k, v in value.items()}
        if isinstance(value, tuple):
            return np.asarray(value)
        return value
    gene['stages'] = {str(j): serial(model['diagnostics'][k]) for k, j in enumerate(ids)}
    if refit is not None:
        for k, j in enumerate(ids):
            gene['stages'][str(j)]['trend_refit'] = refit[k]
    if compute_outputs:
        r, c, diag = _derive_options(counts, pars, design, 'umi_median', None)
    else:
        r, c, diag = None, None, {}
    diag.update(gene=gene, bandwidth='not_applicable', raw_sequence=model['sequence'],
                regularization='disabled; no smoothing or outlier replacement',
                ratio_assignment_policy='pinned R singleton row-drop: one hit is not assigned Inf')
    return r, c, pars, diag


def _fit_nonreg(counts, pars, design, nonreg_design):
    """Pinned get_model_pars_nonreg: full-cell NB mean at supplied theta/logMu.

    Keep this intercept separate from the regularized intercept. Infinite theta
    uses alpha=0 (Poisson); no dispersion estimation or shrinkage is allowed.
    """
    from sctidy._kernels.sct_glmgampoi_model import fit_glmgampoi

    n, p = counts.shape
    if design is None:
        design = np.column_stack([np.ones(n), np.log10(np.asarray(counts.sum(axis=1)).ravel())])
    eligible = np.flatnonzero((pars[:, 0] > 0) & ~np.isnan(pars[:, 0]))
    coefficients = np.full((p, nonreg_design.shape[1]), np.nan)
    status = np.full(p, 'ineligible', dtype='<U32')
    stages = {}
    if len(eligible):
        offset = pars[eligible, 1:1+design.shape[1]] @ design.T
        model = fit_glmgampoi(counts[:, eligible].T, nonreg_design, offset=offset,
                              size_factors=False, overdispersion=1/pars[eligible, 0],
                              overdispersion_shrinkage=False)
        for k, j in enumerate(eligible):
            d = model['diagnostics'][k]
            if not d['usable'] or not np.isfinite(model['beta'][k]).all():
                raise ValueError(f"nonreg fixed-theta mean gene {j} failed: {d['status']}; no fallback")
            if model['alpha'][k] != 1/pars[j, 0] or d['dispersion']['status'] != 'supplied':
                raise ValueError('nonreg changed supplied alpha; no fallback')
            coefficients[j] = model['beta'][k]
            status[j] = 'poisson_supplied' if np.isposinf(pars[j, 0]) else 'nb_supplied'
            stages[str(j)] = dict(status=status[j],
                initial_mean=d['initial_mean'], final_mean=d['final_mean'])
    return coefficients, dict(coefficients=coefficients, fit_status=status, stages=stages,
        rank=int(nonreg_design.shape[1]), residual_df=int(n-nonreg_design.shape[1]),
        n_cells=int(n), alpha_policy='1 / regularized theta; fixed, no shrinkage',
        offset_policy='full-cell fitted regularized linear predictor',
        correction_policy='regularized reference only; nonreg enters residual, not target mean')


def _derive_options(counts, pars, design, min_variance, scale_factor,
                    nonreg_design=None, nonreg_coefficients=None, *,
                    residual_type='pearson', return_corrected_umi=True,
                    as_is=False, do_round=True, do_pos=True):
    """Source residuals and Pearson-only correct BEFORE clipping; no refitting."""
    if residual_type not in ('pearson', 'deviance', 'none'):
        raise ValueError('unknown residual_type')
    if residual_type != 'pearson' and return_corrected_umi:
        raise ValueError('corrected UMI requires Pearson residuals')
    if residual_type == 'none':
        return None, None, dict(residual_calculation='skipped')
    n, p = counts.shape
    if design is None:
        design = np.column_stack([np.ones(n), np.log10(np.asarray(counts.sum(axis=1)).ravel())])
    reference = np.median(design, axis=0)
    reference[0] = 1.
    if scale_factor is not None:
        reference[1] = np.log10(scale_factor)
    eligible = (pars[:, 0] > 0) & ~np.isnan(pars[:, 0])
    eligible_counts = counts[:, eligible]
    floor = ((np.median(eligible_counts.data[eligible_counts.data > 0])/5)**2
             if min_variance == 'umi_median' else min_variance)
    residual = np.full((n, p), np.nan) if residual_type != 'none' else None
    corrected = np.zeros((n, p)) if return_corrected_umi else None
    floors = np.full(p, np.nan)
    target_design = np.asarray(design).copy() if as_is else reference
    if as_is and scale_factor is not None:
        target_design[:, 1] = np.log10(scale_factor)
    for j in np.flatnonzero((pars[:, 0] > 0) & ~np.isnan(pars[:, 0])):
        theta = pars[j, 0]
        beta = pars[j, 1:1+design.shape[1]]
        linear = design @ beta
        if nonreg_design is not None:
            linear = linear + nonreg_design @ nonreg_coefficients[j]
        with np.errstate(over='ignore', invalid='ignore'):
            mu = np.exp(linear)
        if not np.isfinite(mu).all() or np.any(mu <= 0):
            raise ValueError('nonfinite option-derived mean; no fallback')
        f = (np.mean(mu) if min_variance == 'model_mean' else
             np.median(mu) if min_variance == 'model_median' else floor)
        y = counts[:, j].toarray().ravel()
        if residual_type == 'deviance':
            r = _signed_deviance(y, mu, theta)
        else:
            floors[j] = f
            r = (y-mu)/np.sqrt(np.maximum(mu+mu**2/theta, f))
        if return_corrected_umi:
            mu0 = np.exp(target_design @ beta)
            value = mu0+r*np.sqrt(mu0+mu0**2/theta)
            if do_round:
                value = np.rint(value)
            if do_pos:
                value = np.maximum(0, value)
            corrected[:, j] = value
        if not (np.isfinite(r).all() and (corrected is None or np.isfinite(corrected[:, j]).all())):
            raise ValueError('nonfinite option-derived residual/correction; no fallback')
        residual[:, j] = r
    return residual, corrected, dict(variance_floor_by_gene=floors,
        min_variance=floor if residual_type == 'pearson' else 'not_applied_deviance',
        correction_reference=target_design, target_depth=float(10**reference[1]))


def _signed_deviance(y, mu, theta):
    """Signed NB deviance; explicit continuous Poisson limit at infinite theta.

    R 0.4.2/0.4.3's literal Inf*log(Inf/Inf) is nonfinite. The limit is a
    scientific extension, not source nonfinite parity or a Pearson fallback.
    """
    from scipy.special import xlogy
    y = np.asarray(y, dtype=float)
    first = xlogy(y, y/mu)
    second = (y-mu if np.isposinf(theta) else
              (y+theta)*np.log1p((y-mu)/(mu+theta)))
    d = 2*(first-second)
    bound = 64*np.finfo(float).eps*(np.abs(first)+np.abs(second)+1)
    if not np.isfinite(d).all() or np.any(d < -bound):
        raise ValueError('invalid NB deviance; no fallback')
    return np.sign(y-mu)*np.sqrt(np.maximum(d, 0))


# sctransform 0.4.3 get_model_pars fits step-1 genes in bins of ``bin_size = 500``
# (vst default); each bin is one glm_gp call, so the dispersion trend is per bin.
_SCT_BIN_SIZE = 500


def _fit_depth_offset_model(counts, off, bin_size=_SCT_BIN_SIZE):
    """sctransform 0.4.3 ``fit_glmGamPoi_offset`` raw fit, glmGamPoi 1.26.0 exactly.

    ``counts``: genes x cells (step-1 genes in sctransform order, sampled cells in
    draw order); ``off``: the natural-log offsets sctransform passes,
    ``log(10^log10_umi)`` (:func:`sctidy._kernels.glmgampoi_overdisp.r_log_offset`).
    Per bin of ``bin_size`` genes, ``glm_gp(~ 1, offset, size_factors = FALSE)``:
    moment dispersion -> group-wise Newton beta -> Mu -> Cox-Reid overdispersion
    (``_glmgampoi_dispersion``) -> ``loc_median_fit`` dispersion trend of the bin ->
    second Newton beta at the trend. All stages are bitwise ports (validated
    against R 4.6.2 / glmGamPoi 1.26.0 / matrixStats 1.5.0).
    """
    from scipy import sparse
    from sctidy._kernels.glmgampoi_overdisp import (
        glm_gp_offset_first_fit,
        glm_gp_offset_refit,
        loc_median_fit,
    )
    counts = sparse.csr_matrix(counts)
    off = np.asarray(off, dtype=float)
    g, n = counts.shape
    alpha = np.full(g, np.nan); theta = np.full(g, np.nan)
    initial_means = np.full(g, np.nan); intercept = np.full(g, np.nan)
    row_means = np.full(g, np.nan); trend = np.full(g, np.nan)
    diagnostics, refit, npoints = [], [], []
    for start in range(0, g, bin_size):
        stop = min(g, start+bin_size)
        y = counts[start:stop].toarray().astype(float)
        first = glm_gp_offset_first_fit(y, off)
        for k in range(stop-start):
            disp = _glmgampoi_dispersion(y[k], first['mu'][k])
            # AnnData supports numeric arrays, not an immutable tuple.
            disp['search_domain'] = np.asarray(disp['search_domain'], dtype=float)
            diagnostics.append(dict(
                initial_alpha=float(first['disp_init'][k]),
                initial_mean=dict(beta_init=float(first['beta_init'][k]), intercept=float(first['beta'][k]),
                                  iterations=int(first['iterations'][k]), status='converged',
                                  converged=True, tolerance=1e-8, max_iter=100),
                dispersion=disp, status=disp['status'], converged=disp['converged']))
            alpha[start+k] = disp['alpha']
        initial_means[start:stop] = first['gene_means']
        # glm_gp_impl: overdispersion_shrinkage(..., npoints = max(0.1 * G, 100))$dispersion_trend
        bin_points = max(.1*(stop-start), 100)
        npoints.append(float(bin_points))
        trend[start:stop] = loc_median_fit(first['gene_means'], alpha[start:stop], bin_points)
        second = glm_gp_offset_refit(y, off, trend[start:stop], first['beta'])
        intercept[start:stop] = second['beta']
        row_means[start:stop] = second['row_means']
        refit.extend(dict(intercept=float(second['beta'][k]), alpha=float(trend[start+k]),
                          iterations=int(second['iterations'][k]), status='converged',
                          converged=True) for k in range(stop-start))
    theta[:] = np.divide(1., alpha, out=np.full(g, np.inf), where=alpha != 0)
    return dict(alpha=alpha, theta=theta, initial_means=initial_means, intercept=intercept,
                fitted_row_means=row_means, trend=trend, refit=refit, diagnostics=diagnostics,
                bin_size=int(bin_size), trend_npoints=np.asarray(npoints),
                sequence=('per 500-gene bin: moment alpha -> group-wise Newton beta -> raw CR alpha '
                          '-> loc_median_fit alpha trend -> Newton beta at the trend'),
                dispersion_budget_scope='per gene: R nlminb iter.max = 200 per call, at most three '
                                        'calls (glmGamPoi 1.26.0 fallback chain)')


def _fit_library_v2(counts, min_cells, selection=None, **options):
    """Pinned sctransform 0.4.3 ``vst.flavor='v2'`` optional selected raw fits.

    The pinned wrapper selects glmGamPoi_offset, excludes empirical-Poisson
    genes from regularization, fixes the log10-depth slope, uses od_factor
    smoothing and the umi_median variance floor.  This explicit adapter keeps
    those v2 choices separate from the older public offset entry; the native
    scalar fit is scientifically equivalent under these deliberately fixed
    options, but is not a general glmGamPoi implementation.
    """
    options['exclude_poisson'] = True
    return _fit_library(counts, min_cells, selection=selection, **options)


def _fit_library(counts, min_cells, selection=None,
                 theta_regularization='od_factor', bw_adjust=3,
                 do_regularize=True, exclude_poisson=True, compute_outputs=True,
                        gmean_eps=1, use_geometric_mean=True,
                        fix_intercept=False, fix_slope=False,
                        use_geometric_mean_offset=False, gene_stats=None):
    """Pinned glmGamPoi_offset SCT library fit (genes are columns of ``counts``).

    ``gene_stats`` (private, facade only): dict of full-axis ``mean`` and ``variance``
    computed in sctransform's own arithmetic (``rowMeans``, ``row_var``); they replace
    the local moment formulas for the Poisson / overdispersion tests and the
    theta_mm / theta_mle ratio. ``None`` keeps the historical local formulas.
    """
    n, p = counts.shape
    depth = np.asarray(counts.sum(axis=1)).ravel().astype(float)
    detected = np.asarray((counts > 0).sum(axis=0)).ravel()
    eligible = detected >= min_cells
    indices = np.flatnonzero(eligible)
    c = counts[:, indices].astype(float)
    if gene_stats is None:
        mean = np.asarray(c.mean(axis=0)).ravel()
        variance = (np.asarray(c.power(2).sum(axis=0)).ravel()-n*mean**2)/(n-1)
    else:
        mean = np.asarray(gene_stats['mean'], dtype=float)[indices]
        variance = np.asarray(gene_stats['variance'], dtype=float)[indices]
    from sctidy._kernels.sct_sampling import _gene_abundance
    gmean = _gene_abundance(c, gmean_eps, use_geometric_mean)
    x = np.log10(gmean)
    poisson = (variance <= mean) | (mean < .001)
    step = np.flatnonzero(variance > mean)
    if not (do_regularize and exclude_poisson):
        step = np.arange(len(indices))
    if do_regularize and len(step) < 5:
        raise ValueError('Too few overdispersed genes for SCT regularization')
    off = np.log(depth)
    # sctransform passes glm_gp the offset log(10^log10_umi) (C library pow/log).
    from sctidy._kernels.glmgampoi_overdisp import r_log_offset
    glm_off = r_log_offset([math.log10(v) for v in depth])
    cells = np.arange(n) if selection is None else selection['cells']
    if selection is not None:
        step = np.searchsorted(indices, selection['genes'])
    model = _fit_depth_offset_model(c[cells][:, step].T, glm_off[cells])
    # Every glmGamPoi port outcome is a value R returns; only mean-stage failures raise.
    for k, diag in enumerate(model['diagnostics']):
        if diag['status'] not in _USABLE_DISPERSION:
            raise ValueError(f"glmGamPoi_offset raw gene {indices[step[k]]} failed: {diag['status']}; no fallback")
    alpha = model['alpha']
    # glm_gp_impl forms the trend from Mu BEFORE its second beta fit (per gene bin).
    means = model['initial_means']
    trend = model['trend']
    beta = model['intercept']
    refit = model['refit']
    npoints = model['trend_npoints']
    raw = np.full((len(indices), 2), np.nan)
    raw[step] = np.column_stack([model['theta'], beta])
    # Preserve genuinely raw theta separately, before SCT ratio/floor handling.
    before_sct = raw.copy()
    if not exclude_poisson:
        # fit_glmGamPoi_offset: pmin(1/overdispersions, rowMeans(fit$Mu)/1e-4)
        raw[step, 0] = np.minimum(raw[step, 0], model['fitted_row_means']/1e-4)
    if not do_regularize:
        return _unregularized_result(counts, indices, step, raw, before_sct, model,
                                     None, exclude_poisson, trend=trend, refit=refit,
                                     compute_outputs=compute_outputs)
    if exclude_poisson:
        with np.errstate(divide='ignore', invalid='ignore'):
            ratio = mean[step]**2/(variance[step]-mean[step])/raw[step, 0]
        raw[step[_diff_theta_hits(ratio)], 0] = np.inf
    raw[step, 0] = np.maximum(raw[step, 0], 1e-7)
    disp = (np.log10(raw[step, 0]) if theta_regularization == 'log_theta'
            else np.log10(1+gmean[step]/raw[step, 0]))
    out = (_outliers(disp, x[step]) | _outliers(raw[step, 1], x[step])
           | ~np.isfinite(raw[step, 0]))
    support = step[~out & (~poisson[step] if exclude_poisson else True)]
    if len(support) < 5:
        raise ValueError('Too few non-outlier genes for SCT regularization')
    bandwidth = _bw_sj(x[support])*bw_adjust
    points = np.clip(x, x[support].min(), x[support].max())
    disp_support = (np.log10(raw[support, 0]) if theta_regularization == 'log_theta'
                    else np.log10(1+gmean[support]/raw[support, 0]))
    smoothed = _smooth(x[support], disp_support, points, bandwidth)
    theta = (10**smoothed if theta_regularization == 'log_theta'
             else gmean/np.expm1(smoothed*np.log(10)))
    intercept = _smooth(x[support], raw[support, 1], points, bandwidth)
    if exclude_poisson:
        theta[poisson] = np.inf
        intercept[poisson] = np.log(mean[poisson]/float(np.asarray(c.sum(axis=1)).mean()))
    if fix_intercept:
        intercept = _fixed_intercept(c, use_geometric_mean_offset)
    if not (np.all((theta > 0) & (np.isfinite(theta) | np.isposinf(theta)))
            and np.isfinite(intercept).all()):
        raise ValueError('glmGamPoi_offset invalid regularized parameters; no fallback')
    floor = (np.median(c.data[c.data > 0])/5)**2
    target = np.exp(np.median(off))
    residual = np.full((n, p), np.nan) if compute_outputs else None
    corrected = np.zeros((n, p)) if compute_outputs else None
    for k, j in (enumerate(indices) if compute_outputs else ()):
        with np.errstate(over='ignore', invalid='ignore'):
            mu = np.exp(intercept[k]+off)
            var = mu+mu**2/theta[k]
            r = (c[:, k].toarray().ravel()-mu)/np.sqrt(np.maximum(var, floor))
            mu0 = target*np.exp(intercept[k])
            corrected[:, j] = np.maximum(0, np.rint(mu0+r*np.sqrt(mu0+mu0**2/theta[k])))
        if not (np.isfinite(mu).all() and (mu > 0).all() and np.isfinite(r).all()
                and np.isfinite(corrected[:, j]).all()):
            raise ValueError('glmGamPoi_offset numerical residual/corrected UMI failure')
        residual[:, j] = r
    pars = np.full((p, 5), np.nan)
    pars[indices, :3] = np.column_stack([theta, intercept, np.full(len(indices), np.log(10))])
    pars[indices, 3] = poisson; pars[indices[step], 4] = out
    raw_pars = np.full((p, 2), np.nan); raw_pars[indices] = before_sct
    gene = dict(detected_cells=detected, eligible=eligible, raw_parameters=raw_pars,
                fit_status=np.where(detected == 0, 'all_zero_ineligible', 'ineligible').astype('<U32'),
                raw_alpha=np.full(p, np.nan), nb_alpha_trend=np.full(p, np.nan),
                regularization_support=np.zeros(p, dtype=bool),
                parameter_valid=np.zeros(p, dtype=bool), stages={})
    gene['fit_status'][indices] = ('poisson_replacement' if selection is None and exclude_poisson
                                   else 'regularized_only')
    if exclude_poisson:
        gene['fit_status'][indices[poisson]] = 'poisson_replacement'
    gene['fit_status'][indices[step]] = [d['status'] for d in model['diagnostics']]
    gene['raw_alpha'][indices[step]] = alpha
    gene['nb_alpha_trend'][indices[step]] = trend
    gene['regularization_support'][indices[support]] = True
    gene['parameter_valid'][indices] = True
    # Keys are positional indices, not arbitrary gene names; no full Mu duplicate.
    for k, j in enumerate(step):
        gene['stages'][str(indices[j])] = dict(raw=model['diagnostics'][k], trend_refit=refit[k])
    diag = dict(gene=gene, bandwidth=bandwidth, min_variance=float(floor), target_depth=float(target),
                trend_npoints=npoints, abundance_ties=bool(len(np.unique(means)) != len(means)),
                trend_tie_policy='glmGamPoi loc_median_fit: stable order(), R dnorm weights (per 500-gene bin)',
                raw_sequence=model['sequence'], dispersion_budget_scope=model['dispersion_budget_scope'])
    return residual, corrected, pars, diag
