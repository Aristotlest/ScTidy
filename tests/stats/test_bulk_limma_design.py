"""Explicit continuous-design contracts, independent algebra and pinned R oracle."""
from tests import _paths
import json
import os
from pathlib import Path
import subprocess
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

from sctidy.stats import bulk_limma as bl

RSCRIPT = _paths.RSCRIPT
R_LIMMA_VERSION = '4.0.0'
# Fixed before oracle execution; no relative-only comparisons near zero.
OLS_RTOL, OLS_ATOL = 1e-10, 1e-11
EB_RTOL, EB_ATOL = 2e-7, 2e-8


def fixture(kind='batch'):
    rng = np.random.default_rng(78402)
    n, g = 24, 160
    condition = np.tile([0., 1.], n//2)
    if kind == 'batch':
        x = np.column_stack([np.ones(n), condition, np.repeat([0., 1.], n//2),
                             rng.normal(size=n)])
        names = ['(Intercept)', 'treated - control', 'batch.2', 'age (centered)']
        c = np.array([[0, 0, 0], [1, -1, 1], [0, 0, -.5], [0, 0, .25]])
    elif kind == 'paired':
        patients = np.repeat(np.eye(n//2), 2, axis=0)
        x = np.column_stack([patients, condition])
        names = [f'patient {i}' for i in range(n//2)] + ['condition effect']
        c = np.zeros((len(names), 3)); c[-1] = [1, -1, 2]
    else:
        context = np.repeat([0., 1.], n//2)
        x = np.column_stack([np.ones(n), condition, context, condition*context])
        names = ['(Intercept)', 'condition[T.B]', 'context Y', 'condition:context']
        c = np.array([[0, 0, 0], [0, 0, 1], [0, 0, 0], [1, -1, 1]])
    beta = rng.normal(0, .6, (g, x.shape[1])); beta[:, 0] += 4
    # Heterogeneous variances and effects exercise finite prior df and B statistics.
    y = beta @ x.T + rng.normal(size=(g, n))*rng.lognormal(-.3, .6, (g, 1))
    samples = [f'sample {i}' for i in range(n)]
    return (pd.DataFrame(y, index=[f'g{i}' for i in range(g)], columns=samples),
            pd.DataFrame(x, index=samples, columns=names),
            pd.DataFrame(c, index=names, columns=['forward / effect', 'reverse', 'composite']))


def run(e, d, c, **kwargs):
    return bl.run_bulk_limma_design(e, d, c, **kwargs)


@pytest.mark.parametrize('kind', ['batch', 'paired', 'interaction'])
def test_numpy_and_shared_fit(kind):
    e, d, c = fixture(kind)
    originals = [f.copy(deep=True) for f in (e, d, c)]
    with patch.object(bl, 'lm_fit', wraps=bl.lm_fit) as lm, \
         patch.object(bl, 'contrasts_fit', wraps=bl.contrasts_fit) as con, \
         patch.object(bl, 'e_bayes', wraps=bl.e_bayes) as eb, \
         patch.object(bl, 'voom', side_effect=AssertionError('no voom')), \
         patch.object(bl, 'tmm_normalization', side_effect=AssertionError('no TMM')), \
         patch.object(bl, 'filter_by_expr', side_effect=AssertionError('no filtering')):
        out = run(e, d, c)
    assert (lm.call_count, con.call_count, eb.call_count) == (1, 1, 1)
    assert eb.call_args.kwargs == {'trend': False, 'robust': False}
    assert set(out) == {'df', 'plot', 'fit', 'coefficients', 'design', 'contrasts',
                        'df_residual', 'provenance'}
    x, y, w = d.to_numpy(), e.to_numpy(), c.to_numpy()
    beta = np.linalg.lstsq(x, y.T, rcond=None)[0].T
    cov = np.linalg.inv(x.T @ x)
    variance = ((y-beta@x.T)**2).sum(axis=1)/(x.shape[0]-x.shape[1])
    assert_allclose(out['coefficients'], beta, rtol=OLS_RTOL, atol=OLS_ATOL)
    assert_allclose(out['fit']['coefficients'], beta@w, rtol=OLS_RTOL, atol=OLS_ATOL)
    assert_allclose(out['fit']['sigma']**2, variance, rtol=OLS_RTOL, atol=OLS_ATOL)
    assert_allclose(out['fit']['cov_coefficients'], w.T@cov@w, rtol=OLS_RTOL, atol=OLS_ATOL)
    se = np.sqrt(np.diag(w.T@cov@w))
    assert_allclose(out['fit']['stdev_unscaled'], np.tile(se, (len(e), 1)),
                    rtol=OLS_RTOL, atol=OLS_ATOL)
    assert_allclose(out['df_residual'], len(d)-d.shape[1], rtol=0, atol=0)
    assert_allclose(out['fit']['coefficients'][:, 0], -out['fit']['coefficients'][:, 1], atol=OLS_ATOL)
    assert_allclose(out['fit']['t'][:, 0], -out['fit']['t'][:, 1], atol=OLS_ATOL)
    assert_allclose(out['fit']['p_value'][:, 0], out['fit']['p_value'][:, 1], atol=OLS_ATOL)
    if kind == 'paired':
        diff = y[:, 1::2]-y[:, ::2]
        assert_allclose(out['coefficients'].iloc[:, -1], diff.mean(axis=1), atol=OLS_ATOL)
        assert_allclose(variance, diff.var(axis=1, ddof=1)/2, atol=OLS_ATOL)
        assert_allclose(np.sqrt(variance)*se[0], diff.std(axis=1, ddof=1)/np.sqrt(diff.shape[1]), atol=OLS_ATOL)
    if kind == 'interaction':
        # Difference of differences is fitted, not parsed from a formula.
        means = [y[:, (x[:, 1] == a) & (x[:, 2] == b)].mean(axis=1)
                 for a, b in [(0, 0), (1, 0), (0, 1), (1, 1)]]
        assert_allclose(out['df'][c.columns[0]].log_fc, means[3]-means[2]-means[1]+means[0], atol=OLS_ATOL)
    for frame, original in zip((e, d, c), originals):
        pd.testing.assert_frame_equal(frame, original)
    pd.testing.assert_frame_equal(out['design'], d)
    pd.testing.assert_frame_equal(out['contrasts'], c)
    out['design'].iloc[0, 0] = 999
    out['contrasts'].iloc[0, 0] = 999
    out['coefficients'].iloc[0, 0] = 999
    for frame, original in zip((e, d, c), originals):
        pd.testing.assert_frame_equal(frame, original)


@pytest.mark.parametrize('kind', ['batch', 'paired', 'interaction'])
def test_pinned_installed_r_limma(kind, tmp_path):
    """R is a synthetic test oracle only; never a production code path."""
    e, d, c = fixture(kind)
    out = run(e, d, c)
    for name, frame in [('y', e), ('x', d), ('c', c)]:
        np.savetxt(tmp_path / f'{name}.csv', frame, delimiter=',', fmt='%.17g')
    script = tmp_path / 'oracle.R'
    script.write_text('''library(limma)
stopifnot(as.character(packageVersion("limma")) == "4.0.0")
y <- as.matrix(read.csv("y.csv", header=FALSE))
x <- as.matrix(read.csv("x.csv", header=FALSE))
c <- as.matrix(read.csv("c.csv", header=FALSE))
a <- lmFit(y, x)
f <- eBayes(contrasts.fit(a, c), trend=FALSE, robust=FALSE)
options(digits=17)
write.table(a$coefficients, "beta.csv", sep=",", row.names=FALSE, col.names=FALSE)
write.table(a$sigma^2, "variance.csv", sep=",", row.names=FALSE, col.names=FALSE)
slots <- list(coefficients=f$coefficients, stdev_unscaled=f$stdev.unscaled,
              t=f$t, p_value=f$p.value, lods=f$lods, df_residual=f$df.residual,
              df_total=f$df.total, df_prior=f$df.prior, s2_post=f$s2.post,
              cov_coefficients=f$cov.coefficients,
              contrast_se=f$stdev.unscaled*f$sigma,
              moderated_se=f$stdev.unscaled*sqrt(f$s2.post),
              adjP=apply(f$p.value, 2, p.adjust, method="BH"))
for (name in names(slots)) write.table(slots[[name]], paste0(name, ".csv"),
                                      sep=",", row.names=FALSE, col.names=FALSE)
cat("limma=", as.character(packageVersion("limma")), "\\n", sep="")
''')
    proc = subprocess.run([RSCRIPT, '--vanilla', str(script)], cwd=tmp_path,
                          text=True, capture_output=True, timeout=60)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert f'limma={R_LIMMA_VERSION}' in proc.stdout
    observed = dict(out['fit'])
    observed.update(beta=out['coefficients'].to_numpy(), variance=out['fit']['sigma']**2,
                    contrast_se=out['fit']['stdev_unscaled']*out['fit']['sigma'][:, None],
                    moderated_se=out['fit']['stdev_unscaled']*np.sqrt(out['fit']['s2_post'])[:, None],
                    adjP=np.column_stack([t['fdr'] for t in out['df'].values()]))
    errors = {}
    for name in ['beta', 'variance', 'coefficients', 'stdev_unscaled', 't', 'p_value',
                 'lods', 'df_residual', 'df_total', 'df_prior', 's2_post', 'cov_coefficients',
                 'contrast_se', 'moderated_se', 'adjP']:
        reference = np.loadtxt(tmp_path / f'{name}.csv', delimiter=',')
        actual = np.asarray(observed[name]).squeeze()
        assert actual.shape == reference.shape, name
        np.testing.assert_array_equal(np.isnan(actual), np.isnan(reference), err_msg=name)
        tol = (OLS_RTOL, OLS_ATOL) if name in ['beta', 'variance', 'coefficients', 'stdev_unscaled',
                                               'df_residual', 'cov_coefficients'] else (EB_RTOL, EB_ATOL)
        assert_allclose(actual, reference, rtol=tol[0], atol=tol[1], equal_nan=True, err_msg=name)
        errors[name] = float(np.nanmax(np.abs(actual-reference)))
    evidence = {'kind': kind, 'limma': R_LIMMA_VERSION, 'command': [RSCRIPT, '--vanilla', 'oracle.R'],
                'exit': proc.returncode, 'stdout': proc.stdout, 'stderr': proc.stderr,
                'tolerances': {'OLS': [OLS_RTOL, OLS_ATOL], 'EB': [EB_RTOL, EB_ATOL]},
                'max_absolute_errors': errors}
    if os.environ.get('SCTIDY_DESIGN_EVIDENCE'):
        dest = Path(os.environ['SCTIDY_DESIGN_EVIDENCE'])
        (dest / f'r-oracle-{kind}.json').write_text(json.dumps(evidence, indent=2)+'\n')
    print(json.dumps(evidence))


@pytest.mark.parametrize('kind', ['batch', 'paired', 'interaction'])
def test_label_alignment_and_permutations(kind):
    e, d, c = fixture(kind)
    base = run(e, d, c)
    perm = np.random.default_rng(7).permutation(len(d))
    out = run(e.iloc[:, perm], d.iloc[::-1, ::-1], c.iloc[::-1, ::-1])
    pd.testing.assert_frame_equal(out['design'], d.iloc[perm, ::-1])
    pd.testing.assert_frame_equal(out['contrasts'], c.iloc[::-1, ::-1])
    for name in c.columns:
        for col in ['log_fc', 't', 'p_value', 'fdr', 'log_odds']:
            assert_allclose(out['df'][name][col], base['df'][name][col], rtol=EB_RTOL, atol=EB_ATOL)
    assert list(out['df']) == list(c.columns[::-1])
    assert_allclose(out['coefficients'].loc[:, d.columns], base['coefficients'], atol=OLS_ATOL)


def test_existing_two_group_equivalence_and_log_scale():
    e, _, _ = fixture()
    labels = np.tile(['A', 'B'], e.shape[1]//2)
    d = pd.DataFrame({g: (labels == g).astype(float) for g in ['A', 'B']}, index=e.columns)
    c = pd.DataFrame([[-1., 1., -2.], [1., -1., 2.]], index=d.columns,
                     columns=['B-A', 'A-B', '2*(B-A)'])
    m = pd.DataFrame({'sample_id': e.columns, 'groups_': labels})
    base = bl.run_bulk_limma_expression(e, m, list(c.columns), log_transform=False)
    out = run(e, d, c)
    for name in c.columns:
        pd.testing.assert_frame_equal(base['df'][name], out['df'][name])
    logged = run(np.exp2(e+8)-1, d, c, log_transform=True)
    for name in c.columns:
        assert_allclose(logged['df'][name].log_fc, out['df'][name].log_fc, atol=OLS_ATOL)
    assert logged['provenance']['transform'] == 'log2(x+1)'
    assert out['provenance']['transform'] == 'none'


@pytest.mark.parametrize('which', [0, 1, 2])
@pytest.mark.parametrize('axis', ['index', 'columns'])
@pytest.mark.parametrize('bad', ['duplicate', '', ' ', None, 17])
def test_invalid_axes(which, axis, bad):
    args = list(fixture())
    frame = args[which].copy()
    ids = list(getattr(frame, axis)); ids[0] = ids[1] if bad == 'duplicate' else bad
    setattr(frame, axis, ids); args[which] = frame
    with pytest.raises(ValueError): run(*args)


@pytest.mark.parametrize('which', [0, 1, 2])
@pytest.mark.parametrize('bad', ['bool', 'complex', 'object', 'string', 'nan', 'inf', '-inf', 'empty_rows', 'empty_columns'])
def test_invalid_values(which, bad):
    args = list(fixture()); frame = args[which].copy()
    if bad in ['bool', 'complex', 'object', 'string']:
        frame = frame.astype({'string': str}.get(bad, bad))
    elif bad == 'empty_rows': frame = frame.iloc[:0]
    elif bad == 'empty_columns': frame = frame.iloc[:, :0]
    else: frame.iloc[0, 0] = float(bad)
    args[which] = frame
    with pytest.raises(ValueError): run(*args)


@pytest.mark.parametrize('which', [0, 1, 2])
def test_requires_dataframes(which):
    args = list(fixture()); args[which] = args[which].to_numpy()
    with pytest.raises(TypeError): run(*args)


def test_exact_id_sets_and_rank():
    e, d, c = fixture()
    for x in [d.iloc[:-1], d.rename(index={d.index[0]: 'unexpected'}),
              pd.concat([d, d.iloc[[0]].rename(index={d.index[0]: 'extra'})])]:
        with pytest.raises(ValueError, match='sample IDs'): run(e, x, c)
    for w in [c.iloc[:-1], c.rename(index={c.index[0]: 'unknown'}),
              pd.concat([c, c.iloc[[0]].rename(index={c.index[0]: 'extra'})])]:
        with pytest.raises(ValueError, match='coefficient IDs'): run(e, d, w)
    for x in [d.assign(**{d.columns[-1]: d.iloc[:, 1]}),
              d.assign(**{d.columns[-1]: np.zeros(len(d))}),
              d.assign(**{d.columns[-1]: d.iloc[:, 1]+np.arange(len(d))*1e-10})]:
        with pytest.raises(ValueError, match='rank deficient'): run(e, x, c)
    # A near dependence that NumPy's default regards as full rank is still rejected.
    near = d.copy(); near.iloc[:, -1] = near.iloc[:, 1]+np.arange(len(d))*1e-10
    assert np.linalg.matrix_rank(near) == near.shape[1]
    for n in [d.shape[1], d.shape[1]-1]:
        with pytest.raises(ValueError, match='residual df'): run(e.iloc[:, :n], d.iloc[:n], c)
    z = c.copy(); z.iloc[:, 0] = 0
    with pytest.raises(ValueError, match='nonzero'): run(e, d, z)
    # Redundant contrasts are legitimate, unlike redundant design columns.
    z = c.copy(); z.iloc[:, 2] = z.iloc[:, 0]
    out = run(e, d, z)
    assert_allclose(out['fit']['coefficients'][:, 0], out['fit']['coefficients'][:, 2])


@pytest.mark.parametrize('kw', [dict(log_transform=1), dict(log_transform=None),
    dict(log2_fc_cutoff=True), dict(log2_fc_cutoff=-1), dict(log2_fc_cutoff=np.inf),
    dict(p_value_cutoff=0), dict(p_value_cutoff=1.1), dict(p_value_cutoff=True),
    dict(p_value_cutoff=np.nan), dict(p_value_column='q')])
def test_invalid_options(kw):
    with pytest.raises(ValueError): run(*fixture(), **kw)


def test_signed_transform_no_formula_and_real_draw():
    e, d, c = fixture()
    e -= 8
    with pytest.raises(ValueError, match='nonnegative'): run(e, d, c, log_transform=True)
    # Formula-like and Unicode names are opaque labels, not expressions.
    names = ['__import__("os")', 'β coefficient', 'a/b + c', 'condition:time']
    d.columns = names; c.index = names
    out = run(e, d, c)
    assert list(out['design'].columns) == names
    import matplotlib.pyplot as plt
    for plot in out['plot'].values():
        figure = plot.draw()
        assert len(figure.axes[0].collections) > 0
        plt.close(figure)


def test_shared_na_bh_semantics():
    real = bl.e_bayes
    def inject(*args, **kwargs):
        fit = real(*args, **kwargs)
        fit['p_value'][0, 0] = np.nan
        fit['p_value'][:, 1] = np.nan
        return fit
    with patch.object(bl, 'e_bayes', side_effect=inject): out = run(*fixture())
    table = next(iter(out['df'].values()))
    p = table['p_value'].to_numpy(); filled = np.where(np.isnan(p), 1., p)
    order = np.argsort(filled)
    q = np.minimum.accumulate((filled[order]*len(p)/np.arange(1, len(p)+1))[::-1])[::-1].clip(0, 1)
    assert_allclose(table['fdr'].to_numpy()[order][:-1], q[:-1], atol=1e-15)
    assert np.isnan(table['fdr'].iloc[0])
    assert out['df']['reverse']['fdr'].isna().all()
