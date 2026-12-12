# Interface of the module to be specified and implemented: `glmnet_binomial.py`

This file was written by the maintainer. It is the only description of scTidy's existing interface that the clean-room stages receive.

- It fixes names, signatures, argument meanings and returned fields.
- It does not say how glmnet computes anything. Behaviour must come from glmnet's documentation and black-box runs, as described in the stage contracts.

## Module-level names other scTidy code uses

- **`_NULLDEV_TOL_FACTOR = 0.5`**
  - The absolute tolerance passed to the solver is `_NULLDEV_TOL_FACTOR * thresh * nulldev_normalized`.
  - `nulldev_normalized` is the binomial null deviance computed with weights normalised to sum to 1.
  - This is clean-room decision D7 in `docs/cleanroom/glmnet/` (`DECISIONS.md` and `PROVENANCE.md`).
- **`class GlmnetConvergenceWarning(RuntimeWarning)`**
  - Issued when the solver did not converge at one or more lambda values.
  - The message must contain the words `did not converge`.
  - Callers may turn this warning into an error.
- **`fit_glmnet_binomial(...)`**: see below.
- **`cv_glmnet_binomial(...)`**: see below.

The per-lambda solver already exists and must be used, not rewritten. It lives in `sctidy/_r/glmnet_irls.py`, a module produced by an earlier clean-room stage:

- `binomial_null_deviance(y, w, intercept, pmin)`
- `binomial_deviance(...)`
- `irls_wls_binomial(...)`

Read its docstrings and `docs/cleanroom/glmnet/SPEC.md` / `DECISIONS.md` for its exact arguments. Decision D5 there sets how `max_passes` is shared across lambdas.

## `fit_glmnet_binomial`

```python
fit_glmnet_binomial(x, y, w=None, alpha=1.0, nlam=100, lambda_user=None,
                    flmin=None, thresh=1e-10, intr=True, isd=True,
                    max_passes=100000, cl_lower=None, cl_upper=None,
                    penalty_factor=None) -> dict
```

The equivalent of `glmnet(x, y, family = "binomial", weights = w, alpha = alpha, nlambda = nlam, lambda = lambda_user, lambda.min.ratio = flmin, intercept = intr, standardize = isd, lower.limits = cl_lower, upper.limits = cl_upper, penalty.factor = penalty_factor)`.

The arguments:

- `x`: (n, p) dense float array.
- `y`: (n,) 0/1 float array.
- `w`: (n,) case weights; `None` means uniform.
- `flmin=None` means glmnet's default `lambda.min.ratio`.
- `lambda_user=None` means a data-derived lambda sequence.
- `thresh` is the convergence threshold in the scaled form described above. It is not glmnet's `thresh` argument, and the default of 1e-10 is deliberately tighter than glmnet's.
- `max_passes` is the total budget of coordinate-descent passes.
- `cl_lower`, `cl_upper` and `penalty_factor` take `None` or a (p,) array.

The returned dict has these keys, with arrays covering only the lambda values actually fitted (`nfit <= nlam`, as glmnet may return fewer):

- `beta`: (p, nfit) coefficients on the original scale of `x`.
- `intercept`: (nfit,), on the original scale.
- `lambda`: (nfit,), decreasing.
- `dev_ratio`: (nfit,), the fraction of null deviance explained, as glmnet's `dev.ratio`.
- `dev`: (nfit,) deviance on the raw (unnormalised) weight scale.
- `nulldev`: float, the null deviance on the raw weight scale, as glmnet's `nulldev`.
- `xmean`: (p,) column means used for centring.
- `xstd`: (p,) column scales used for standardisation.
- `converged`: (nfit,) bool, one value per lambda.
- `npasses`: (nfit,) int, coordinate-descent passes per lambda.

## `cv_glmnet_binomial`

```python
cv_glmnet_binomial(x, y, w=None, foldid=None, nfolds=10, seed=1,
                   prob_min=1e-5, **kwargs) -> dict
```

The equivalent of `cv.glmnet(x, y, family = "binomial", type.measure = "deviance", weights = w, foldid = foldid, ...)`.

- **`foldid`** holds 1-based fold labels. If it is `None`, random folds are drawn from NumPy with `seed`; these cannot reproduce R's random stream.
- **`prob_min`** is the bound at which predicted probabilities are clipped when out-of-fold deviance is computed. Its value must be justified from black-box runs.
- **`kwargs`** are passed to `fit_glmnet_binomial`.

The returned dict has these keys:

- `lambda`: the lambda path of the full-data fit.
- `cvm`, `cvsd`: as `cv.glmnet`'s `cvm` and `cvsd`.
- `cvraw`: the weighted per-fold deviance, with folds in sorted label order and one column per lambda.
- `nzero`: the number of nonzero coefficients per lambda in the full fit.
- `lambda_min`, `lambda_1se`: floats.
- `coef_lambda_min`, `coef_lambda_1se`: arrays with the intercept first and then the p coefficients, taken from the full-data fit, as `coef(cvfit, s = ...)` at those exact lambda values.
- `glmnet_fit`: the full-data `fit_glmnet_binomial` result.

## Constraints

- Python 3.12, NumPy and numba (the solver is `numba.njit`).
- Single-threaded.
- No scikit-learn, and no call to R at run time.
