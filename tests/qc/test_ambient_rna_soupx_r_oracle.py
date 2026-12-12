"""Opt-in black-box oracle against unmodified R SoupX (CRAN 1.6.2).

The scTidy ambient-RNA module is a clean-room reimplementation; R is used only
as a black box.  Only exported SoupX functions are called (scripts in
tests/fixtures/soupx_oracle/) on seeded synthetic fixtures; no SoupX source is
read.  Comparisons O1-O7 follow docs/cleanroom/soupx/SPEC.md section 3.2.
Documented deviations (docs/AMBIENT_RNA.md) are asserted as deviations, and the
marker-filter and maxMarkers behaviour is probed directly.

The oracle runs in the reference R environment (``_paths.RSCRIPT``:
R 4.6.2, Seurat 6.0.1, Bioconductor 3.24), whose library contains SoupX 1.6.2.
Set ``SCTIDY_RUN_R_ORACLES=1`` to use the library configured as ``soupx_rlib`` in
tests/local_paths.toml (the R 4.6.2 reference library on the development machine), or
point ``SCTIDY_SOUPX_RLIB`` at another R library containing SoupX.  ``SOUPX_ORACLE_ROUNDS`` sets the number of rounding seeds (default
200).  Measured differences are written to ``report.json`` in the pytest
temporary directory and echoed with ``-s``.
"""
from tests import _paths
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import io as spio
from scipy import sparse

from tests import r_oracle_switch
from sctidy.qc import ambient_rna as m

FIXTURES = Path(__file__).resolve().parents[1] / 'fixtures' / 'soupx_oracle'
sys.path.insert(0, str(FIXTURES))
from soupx_fixtures import fixture_r1, fixture_r2  # noqa: E402

RSCRIPT = _paths.RSCRIPT
RLIB = r_oracle_switch.oracle_dir('SCTIDY_SOUPX_RLIB')
N_ROUND = int(os.environ.get('SOUPX_ORACLE_ROUNDS', '200'))
REPORT = {}
WORK = None

pytestmark = pytest.mark.skipif(
    RLIB is None or not (Path(RLIB) / 'SoupX').is_dir(),
    reason='opt-in SoupX R oracle: set SCTIDY_SOUPX_RLIB to an R library with SoupX '
           'or SCTIDY_RUN_R_ORACLES=1')


@pytest.fixture(scope='module')
def work(tmp_path_factory):
    global WORK
    WORK = tmp_path_factory.mktemp('soupx-oracle')
    yield WORK
    print('\nSoupX oracle report:', WORK / 'report.json')
    print(json.dumps(REPORT, indent=1, default=str))


def _r_env():
    return dict(os.environ, LC_ALL='C', SCTIDY_SOUPX_RLIB=str(RLIB))


def _record(key, **values):
    REPORT.setdefault(key, {}).update({k: (float(v) if isinstance(v, (np.floating, float))
                                           else v) for k, v in values.items()})
    (WORK / 'report.json').write_text(json.dumps(REPORT, indent=1, default=str))


def _rscript(script, *args, timeout=1800):
    res = subprocess.run([RSCRIPT, '--vanilla', str(FIXTURES / script), *map(str, args)],
                         capture_output=True, text=True, env=_r_env(), timeout=timeout)
    assert res.returncode == 0, res.stderr[-3000:]
    return res.stdout


def _write_capture(d, raw, cells, capture, profile_inject, rho_cells, mask=None, sets=None,
                   upper=100, auto=False):
    d.mkdir(parents=True, exist_ok=True)
    rmask = raw.obs.capture.to_numpy() == capture
    cmask = cells.obs.capture.to_numpy() == capture
    tod = sparse.csr_matrix(raw.X)[rmask].T.tocoo()
    spio.mmwrite(str(d / 'tod.mtx'), tod.astype(np.int64), field='integer')
    pd.DataFrame({'gene': raw.var_names}).to_csv(d / 'genes.tsv', sep='\t', index=False)
    pd.DataFrame({'barcode': raw.obs_names[rmask]}).to_csv(d / 'droplets.tsv', sep='\t',
                                                           index=False)
    pd.DataFrame({'barcode': cells.obs_names[cmask],
                  'cluster': cells.obs.cluster.to_numpy()[cmask],
                  'rho': np.asarray(rho_cells)[cmask]}).to_csv(d / 'cells.tsv', sep='\t',
                                                                 index=False)
    (d / 'soup_upper.txt').write_text(f'{upper}\n')
    b = profile_inject['profile'][capture]
    counts = b * profile_inject['counters'].loc[capture, 'total_counts']
    pd.DataFrame({'est': b.to_numpy(), 'counts': counts.to_numpy()},
                 index=b.index).to_csv(d / 'profile.tsv', sep='\t', float_format='%.17g')
    if mask is not None:
        mask[cmask].to_csv(d / 'mask.tsv', sep='\t')
        pd.DataFrame([(s, g) for s, gs in sets.items() for g in gs],
                     columns=['set', 'gene']).to_csv(d / 'sets.tsv', sep='\t', index=False)
    if auto:
        (d / 'auto.txt').write_text('1\n')


def _run_r(d, n_round):
    env = _r_env()
    res = subprocess.run([RSCRIPT, '--vanilla', str(FIXTURES / 'soupx_oracle.R'),
                          str(d), str(n_round)], capture_output=True, text=True, env=env,
                         timeout=3600)
    (d / 'r_stderr.txt').write_text(res.stderr)
    assert res.returncode == 0, res.stderr[-3000:]


def _read_mm(path):
    return sparse.csr_matrix(spio.mmread(str(path))).T.tocsr()  # -> cells x genes


def _build(name):
    if name == 'R1':
        raw, cells, truth = fixture_r1()
        rho_cells = pd.Series([.1, .4, .2, .3], index=cells.obs_names)
        inject = m.estimate_ambient_profile(raw, source='X', capture_column='capture',
                                            raw_unfiltered=True, counts_source=True,
                                            called_cells=list(cells.obs_names))
        mask = pd.DataFrame({'neg': [True, False, False, True]}, index=cells.obs_names)
        sets = {'neg': ['g1']}
        auto = False
    else:
        raw, cells, truth = fixture_r2()
        rng = np.random.default_rng(7)
        rho_cells = pd.Series(rng.uniform(0.02, 0.3, cells.n_obs), index=cells.obs_names)
        inject = m.estimate_ambient_profile(raw, source='X', capture_column='capture',
                                            raw_unfiltered=True, counts_source=True)
        cl = cells.obs.cluster.to_numpy()
        mask = pd.DataFrame({'k0': cl != 'k0', 'k1': cl != 'k1'}, index=cells.obs_names)
        sets = {'k0': [f'G{i:04d}' for i in range(20)],
                'k1': [f'G{i:04d}' for i in range(20, 40)]}
        auto = True
    profile_none = m.estimate_ambient_profile(raw, source='X', capture_column='capture',
                                              raw_unfiltered=True, counts_source=True,
                                              soup_range=(0, 100))
    out = dict(raw=raw, cells=cells, truth=truth, rho_cells=rho_cells, inject=inject,
               profile_none=profile_none, mask=mask, sets=sets, dirs={})
    for capture in sorted(truth):
        d = WORK / name / capture
        if d.exists():
            shutil.rmtree(d)
        _write_capture(d, raw, cells, capture, inject, rho_cells, mask, sets, 100, auto)
        n_round = N_ROUND if (name == 'R1' or capture == sorted(truth)[0]) else 0
        _run_r(d, n_round)
        out['dirs'][capture] = d
    return out


@pytest.fixture(scope='module', params=['R1', 'R2'])
def data(request, work):
    return request.param, _build(request.param)


def test_o1_profile(data):
    name, D = data
    worst = 0.0
    for capture, d in D['dirs'].items():
        r = pd.read_csv(d / 'r_profile.tsv', sep='\t', index_col=0)
        py = D['profile_none']['profile'][capture]
        diff = np.abs(r.loc[py.index, 'est'].to_numpy() - py.to_numpy()).max()
        worst = max(worst, diff)
    _record(f'{name}.O1', max_abs_diff=worst, criterion='<=1e-12 (blocking)')
    assert worst <= 1e-12


def test_o2_manual_rho(data):
    name, D = data
    est = m.estimate_ambient_contamination(D['cells'], profile=D['profile_none'],
                                           negative_gene_sets=D['sets'], cell_mask=D['mask'],
                                           source='X', capture_column='capture',
                                           counts_source=True)['estimates']
    worst, rows = 0.0, {}
    for capture, d in D['dirs'].items():
        r = float((d / 'r_manual_rho.txt').read_text().split()[0])
        py = est.loc[capture, 'rho']
        rel = abs(py - r) / abs(r)
        rows[capture] = {'python': py, 'R': r, 'truth': D['truth'][capture], 'rel_diff': rel}
        worst = max(worst, rel)
    _record(f'{name}.O2', max_rel_diff=worst, captures=rows, criterion='<=1e-6 (blocking)')
    assert worst <= 1e-6


def _correct(D, cluster_key):
    return m.correct_ambient_counts(D['cells'], profile=D['inject'],
                                    contamination=D['rho_cells'], source='X',
                                    capture_column='capture', counts_source=True,
                                    cluster_column=cluster_key)


def _compare_correction(name, D, cluster_key, rfile, key):
    out = _correct(D, cluster_key)
    py = out['corrected_counts']
    cap = D['cells'].obs.capture.to_numpy()
    original = sparse.csr_matrix(D['cells'].X)
    worst_entry = worst_total = 0.0
    edge_cells = []
    for capture, d in D['dirs'].items():
        rows = np.flatnonzero(cap == capture)
        r = _read_mm(d / rfile)
        p = py[rows]
        diff = abs(p - r)
        per_cell_entry = np.asarray(diff.max(axis=1).todense()).ravel()
        removed_py = np.asarray((original[rows] - p).sum(axis=1)).ravel()
        removed_r = np.asarray((original[rows] - r).sum(axis=1)).ravel()
        per_cell_total = np.abs(removed_py - removed_r)
        # Edge cases (SPEC O3): cells whose own target is not attainable on positive-weight
        # genes (an explicit remainder in Python).
        diag = out['diagnostics'].iloc[rows]
        edge = (diag.target_removed - diag.unrounded_removed).abs().to_numpy() > 1e-8 \
            if cluster_key is None else np.zeros(len(rows), bool)
        edge_cells += list(D['cells'].obs_names[rows][edge])
        keep = ~edge
        if keep.any():
            worst_entry = max(worst_entry, per_cell_entry[keep].max())
            worst_total = max(worst_total, per_cell_total[keep].max())
        assert np.isfinite(r.data).all()
    _record(f'{name}.{key}', max_abs_entry_diff=worst_entry, max_cell_removed_diff=worst_total,
            n_edge_cells_excluded=len(edge_cells), criterion='<=1e-3 (blocking)')
    assert worst_entry <= 1e-3 and worst_total <= 1e-3


def test_o3_cell_subtraction(data):
    name, D = data
    _compare_correction(name, D, None, 'r_cell.mtx', 'O3')


def test_o4_cluster_subtraction(data):
    name, D = data
    _compare_correction(name, D, 'cluster', 'r_cluster.mtx', 'O4')


def test_o5_markers(data):
    name, D = data
    if name == 'R1':
        pytest.skip('R1 has a single cluster per capture')
    auto = m.auto_estimate_ambient_contamination(D['cells'], profile=D['profile_none'],
                                                 source='X', capture_column='capture',
                                                 cluster_column='cluster', counts_source=True)
    mk = auto['markers']
    worst_t = worst_q = 0.0
    n_shared = 0
    for capture, d in D['dirs'].items():
        qm = pd.read_csv(d / 'r_quickmarkers.tsv', sep='\t', index_col=0)
        py = mk[mk.capture == capture].set_index(['gene_id', 'cluster'])
        rq = qm.set_index(['gene', 'cluster'])  # R output keeps `gene`
        shared = py.index.intersection(rq.index)
        n_shared += len(shared)
        worst_t = max(worst_t, np.abs(py.loc[shared, 'tfidf'] - rq.loc[shared, 'tfidf']).max())
        # scTidy fdr = SoupX qval (both BH); R side keeps its own column name.
        worst_q = max(worst_q, np.abs(py.loc[shared, 'fdr'] - rq.loc[shared, 'qval']).max())
    _record(f'{name}.O5', n_shared_pairs=n_shared, max_tfidf_diff=worst_t,
            max_qval_diff=worst_q, r_columns=list(qm.columns),
            criterion='<=1e-10 (informational)')
    assert n_shared > 0
    assert worst_t <= 1e-10 and worst_q <= 1e-10


def test_o6_auto_rho(data):
    name, D = data
    if name == 'R1':
        pytest.skip('R1 has a single cluster per capture')
    auto = m.auto_estimate_ambient_contamination(D['cells'], profile=D['profile_none'],
                                                 source='X', capture_column='capture',
                                                 cluster_column='cluster', counts_source=True)
    est = auto['estimates']
    rows = {}
    for capture, d in D['dirs'].items():
        r = float((d / 'r_auto_rho.txt').read_text().split()[0])
        py = est.loc[capture, 'rho']
        rows[capture] = {'python': py, 'R': r, 'truth': D['truth'][capture],
                         'py_minus_R': py - r, 'n_markers': int(est.loc[capture, 'n_markers']),
                         'n_evidence': int(est.loc[capture, 'n_evidence']),
                         'R_fit_fields': (d / 'r_auto_fit_names.txt').read_text().split()}
    _record(f'{name}.O6', captures=rows,
            criterion='both within 0.035 of truth; |py-R|<=0.02 (informational, no parity)')
    for capture, row in rows.items():
        assert est.loc[capture, 'supported']
        assert abs(row['python'] - row['truth']) <= 0.035
        assert abs(row['R'] - row['truth']) <= 0.035
        assert abs(row['py_minus_R']) <= 0.02


def test_o7_rounding(data):
    name, D = data
    if N_ROUND <= 0:
        pytest.skip('rounding repetitions disabled')
    cap = D['cells'].obs.capture.to_numpy()
    original = sparse.csr_matrix(D['cells'].X)
    base = _correct(D, None)['corrected_counts']
    acc = None
    for s in range(N_ROUND):
        o = m.correct_ambient_counts(D['cells'], profile=D['inject'],
                                     contamination=D['rho_cells'], source='X',
                                     capture_column='capture', counts_source=True,
                                     round_to_int=True, random_seed=s)['corrected_counts']
        assert (o.data == np.round(o.data)).all() and (o.data >= 0).all()
        assert ((original - o).data >= -1e-9).all()
        acc = o if acc is None else acc + o
    mean_py = acc / N_ROUND
    stats = {}
    for capture, d in D['dirs'].items():
        if not (d / 'r_round_mean.mtx').exists():
            continue
        rows = np.flatnonzero(cap == capture)
        checks = (d / 'r_round_checks.txt').read_text().split()
        assert checks == ['TRUE', 'TRUE']
        for label, mean, unr in [('python', mean_py[rows], base[rows]),
                                 ('R', _read_mm(d / 'r_round_mean.mtx'),
                                  _read_mm(d / 'r_cell.mtx'))]:
            u = unr.toarray().ravel(); mu = mean.toarray().ravel()
            frac = u - np.floor(u)
            se = np.sqrt(frac * (1 - frac) / N_ROUND)
            sel = se > 0
            z = np.abs(mu[sel] - u[sel]) / se[sel]
            total_z = abs(mu.sum() - u.sum()) / np.sqrt((se ** 2).sum()) if sel.any() else 0.0
            stats[f'{capture}.{label}'] = {'n_fractional_entries': int(sel.sum()),
                                           'frac_entries_z_gt_3': float((z > 3).mean())
                                           if sel.any() else 0.0,
                                           'max_z': float(z.max()) if sel.any() else 0.0,
                                           'total_z': float(total_z)}
            exact = ~sel
            assert np.allclose(mu[exact], u[exact], atol=1e-9)
            if sel.any():
                assert (z > 3).mean() <= 0.01 and total_z <= 3
    _record(f'{name}.O7', n_seeds=N_ROUND, stats=stats,
            criterion='integers, 0<=x<=n, entry means within 3 SE (<=1% exceed), total within 3 SE')


def test_versions(data):
    name, D = data
    d = next(iter(D['dirs'].values()))
    _record('versions', R=(d / 'r_versions.txt').read_text().splitlines())


def _probe(d, settings):
    st = pd.DataFrame(settings, columns=['id', 'tfidf_min', 'soup_quantile', 'max_markers'])
    st.to_csv(d / 'settings.tsv', sep='\t', index=False, float_format='%.17g')
    _rscript('probe_filters.R', d, d / 'settings.tsv', d / 'probe.tsv')
    return pd.read_csv(d / 'probe.tsv', sep='\t', keep_default_na=True).set_index('id')


def test_rho_grid_and_mode_floor(data):
    """DECISIONS 9: R reports rho on a 0.001 grid within contaminationRange=c(0.01, 0.8);
    scTidy searches [0, 0.8] continuously (deviation)."""
    name, D = data
    if name == 'R1':
        pytest.skip('R1 has a single cluster per capture')
    d = D['dirs']['cap0']
    r_rho = float((d / 'r_auto_rho.txt').read_text().split()[0])
    assert 0.01 <= r_rho <= 0.8 and abs(r_rho * 1000 - round(r_rho * 1000)) < 1e-9
    py0 = m._ambient_mixture([0, 0], [500, 800], 0, .1, .8, .95)[0]
    assert py0 == 0.0  # below R's 0.01 floor
    _record('deviations', R_rho_grid=r_rho, python_mode_below_R_floor=py0)


def test_tfidf_filter_strict_like_r(data):
    name, D = data
    if name == 'R1':
        pytest.skip('R1 has a single cluster per capture')
    d = D['dirs']['cap0']
    out = dict(ln.split(None, 1) for ln in _rscript('probe_tfidf_tie.R', d).splitlines()
               if ln.strip())
    gene = out['TFIDF'].split()[1]
    r_flags = tuple(out[k].strip() == 'TRUE' for k in ('at_t', 'above_t', 'below_t'))
    assert r_flags == (False, False, True)  # R: strict '>'
    cells = D['cells'][D['cells'].obs.capture.to_numpy() == 'cap0'].copy()
    kw = dict(profile=D['profile_none'], source='X', capture_column='capture',
              cluster_column='cluster', counts_source=True, max_markers=10000, soup_quantile=.5)
    base = m.auto_estimate_ambient_contamination(cells, tfidf_min=.5, **kw)
    t = float(base['markers'].set_index('gene_id').loc[gene, 'tfidf'])
    sel = {}
    for label, tm in [('at_t', t), ('below_t', np.nextafter(t, -np.inf))]:
        res = m.auto_estimate_ambient_contamination(cells, tfidf_min=tm, **kw)
        sel[label] = bool(res['markers'].set_index('gene_id').loc[gene, 'selected'])
    assert sel == {'at_t': False, 'below_t': True}
    _record('tfidf_tie', gene=gene, R=dict(zip(('at_t', 'above_t', 'below_t'), r_flags)),
            python=sel)


def test_soup_quantile_filter_strict_like_r(work):
    """A gene whose soup fraction equals the quantile is dropped by R (help text: "at or
    above").  Uses the four-marker fixture of tests/qc/test_ambient_rna_auto.py, where any
    quantile in [0.2, 0.8] equals the marker fraction 0.001 exactly."""
    from tests.qc.test_ambient_rna_auto import synthetic
    raw, cells, prof = synthetic()
    d = work / 'tie'
    _write_capture(d, raw, cells, '0', prof, np.zeros(cells.n_obs))
    settings = [('q019', .4, .19, 100), ('q020', .4, .2, 100), ('q050', .4, .5, 100),
                ('q080', .4, .8, 100), ('q081', .4, .81, 100)]
    r = _probe(d, settings)
    py = {}
    for sid, tmin, q, mm in settings:
        res = m.auto_estimate_ambient_contamination(
            cells, profile=prof, source='X', capture_column='capture', cluster_column='cluster',
            counts_source=True, tfidf_min=tmin, soup_quantile=q, max_markers=mm)
        py[sid] = res['estimates'].loc['0', 'status'] == 'estimated'
    r_ok = {sid: bool(r.loc[sid, 'ok']) for sid, *_ in settings}
    assert np.quantile(prof['profile']['0'].to_numpy(), .5) == .001
    assert r_ok == {'q019': True, 'q020': False, 'q050': False, 'q080': False, 'q081': False}
    assert py == r_ok
    _record('soup_quantile_tie', R_estimated=r_ok, python_estimated=py)


def test_max_markers_rule(data):
    """R's fit$markersUsed holds every gene with tf-idf > tfidfMin whatever maxMarkers or
    soupQuantile; the estimate itself responds to maxMarkers.  scTidy reports the same
    gene set (tfidf > tfidf_min) and caps the quantile-filtered selection by tf-idf rank."""
    name, D = data
    if name == 'R1':
        pytest.skip('R1 has a single cluster per capture')
    d = D['dirs']['cap0']
    settings = [(f'm{mm}_q{q}', 1.0, q, mm) for q in (0.0, 0.9) for mm in (5, 20, 100, 1000)]
    r = _probe(d, settings)
    cells = D['cells'][D['cells'].obs.capture.to_numpy() == 'cap0'].copy()
    rows = {}
    for sid, tmin, q, mm in settings:
        res = m.auto_estimate_ambient_contamination(
            cells, profile=D['profile_none'], source='X', capture_column='capture',
            cluster_column='cluster', counts_source=True, tfidf_min=tmin, soup_quantile=q,
            max_markers=mm)
        mk, est = res['markers'], res['estimates'].loc['cap0']
        r_genes = set(str(r.loc[sid, 'genes']).split(','))
        assert r_genes == set(mk.loc[mk.tfidf > tmin, 'gene_id'])
        candidates = int(((mk.tfidf > tmin) & (mk.ambient_prob > mk.ambient_threshold)).sum())
        assert int(est.n_markers) == int(mk.selected.sum()) == min(mm, candidates)
        rows[sid] = {'R_ok': bool(r.loc[sid, 'ok']), 'R_rho': float(r.loc[sid, 'rho']),
                     'R_markers_used': int(r.loc[sid, 'n_used']), 'python_rho': float(est.rho),
                     'python_selected': int(est.n_markers)}
        assert r.loc[sid, 'ok'] and est.supported
        assert abs(float(est.rho) - float(r.loc[sid, 'rho'])) <= 0.02
    assert len({v['R_markers_used'] for v in rows.values()}) == 1
    _record('max_markers', settings=rows,
            criterion='R markersUsed == python tfidf>tfidf_min genes; |py-R rho|<=0.02')
