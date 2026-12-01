"""Regenerate the frozen mgcv GAM references with the installed R/mgcv.

Every fitted number and every version string is produced by
``gam_cs_refit.R``; this driver only extracts the stored inputs, ships them to
R as raw float64 (bit-exact), checks that R read them unchanged, and assembles
the JSON in each fixture's existing schema.  Inputs (x, y, grid, k, ids and
the fixed limits/scope fields) are copied from the current fixture, never
recomputed, except for ``gam_contract_matrix.json``, which stores no inputs:
its x/y/grid are rebuilt with the exact recipe of
``tests/test_gam_contract_integration.py`` and, when the archived run is
present, checked bit for bit against ``run-20261111-contract/matrix``.

Original settings reproduced here:

* ``gam_cs_r_reference.json``: an unpublished research script (``expanded.R``) --
  ``gam(y ~ s(x, bs = "cs", k = 10), method = "REML",
  control = gam.control(epsilon = 1e-10))``, ``raw_lambda = sp / S.scale``.
* the other four: ``docs/validation/gam/run-20261111-contract/matrix/reference.R``
  (identical to ``run-20261112-k-range/oracle/reference.R``) --
  ``gam(y ~ s(x, bs = "cs", k = k), method = "REML")`` with default control,
  ``mp = ncol(totalPenaltySpace(...)$Z)``.
* ``raw_penalty`` (k20 fixed penalty):
  ``docs/validation/gam/run-20261111-k20-root/oracle.R`` --
  ``smoothCon(s(x, bs = "cs", k = 20), absorb.cons = FALSE,
  scale.penalty = FALSE)[[1]]$S[[1]]``.

Usage::

    python -B export_gam_references.py --rscript RSCRIPT --work DIR --out DIR
        [--only NAME ...]

``--out`` may be ``tests/data`` to write in place.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
DATA = ROOT / 'tests' / 'data'
R_SCRIPT = HERE / 'gam_cs_refit.R'
CONTRACT_RUN = ROOT / 'docs' / 'validation' / 'gam' / 'run-20261111-contract' / 'matrix'
KRANGE = ROOT / 'tests' / 'fixtures' / 'gam' / 'run-20261112-k-range' / 'oracle'
EXPORTER = 'tests/fixtures/gam/exporters/export_gam_references.py + gam_cs_refit.R'


def bits(a):
    return np.ascontiguousarray(np.asarray(a, dtype=np.float64)).view(np.uint64)


def same_bits(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return a.shape == b.shape and np.array_equal(bits(a), bits(b))


def run_r(cases, work: Path, rscript: str, *, full_convergence=False):
    """Fit ``cases`` (dicts with id, k, x, y, grid, epsilon, penalty) in R.

    Every fit must report ``converged``; ``full_convergence`` additionally
    requires the outer REML optimiser to report "full convergence" (the
    acceptance rule of the original expanded.R matrix).
    """
    work.mkdir(parents=True, exist_ok=True)
    with open(work / 'manifest.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['id', 'k', 'n', 'ngrid', 'epsilon', 'penalty'])
        for c in cases:
            eps = 'NA' if c['epsilon'] is None else repr(float(c['epsilon']))
            w.writerow([c['id'], int(c['k']), len(c['x']), len(c['grid']), eps, int(c['penalty'])])
    for name in ('x', 'y', 'grid'):
        np.concatenate([np.asarray(c[name], dtype='<f8') for c in cases]).tofile(work / f'{name}.bin')
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    with open(work / 'R.log', 'w') as log:
        subprocess.run([rscript, '--vanilla', str(R_SCRIPT), str(work)], check=True,
                       stdout=log, stderr=subprocess.STDOUT, env=env)
    read = lambda name: np.fromfile(work / name, dtype='<f8')
    # Inputs must have reached R bit for bit.
    for name in ('x', 'y', 'grid'):
        if not same_bits(read(f'echo-{name}.bin'), read(f'{name}.bin')):
            raise RuntimeError(f'R did not read {name} bit-identically')
    fit, se, scal, pen = read('fit.bin'), read('se.bin'), read('scalars.bin').reshape(-1, 6), read('penalty.bin')
    with open(work / 'status.csv', newline='') as fh:
        status = list(csv.DictReader(fh))
    versions = (work / 'versions.txt').read_text().splitlines()
    out, og, op = {}, 0, 0
    for i, c in enumerate(cases):
        st = status[i]
        if (st['id'] != c['id'] or st['converged'] != 'TRUE'
                or (full_convergence and st['outer_conv'] != 'full convergence')):
            raise RuntimeError(f"{c['id']}: R fit not converged: {st}")
        ng = len(c['grid'])
        edf, scale, sp, raw_lambda, nreml, mp = (float(v) for v in scal[i])
        r = dict(fit=fit[og:og + ng].tolist(), se=se[og:og + ng].tolist(), edf=edf, scale=scale,
                 sp=sp, raw_lambda=raw_lambda, negative_reml=nreml, mp=mp)
        og += ng
        if c['penalty']:
            k = int(c['k'])
            r['raw_penalty'] = pen[op:op + k * k].reshape(k, k, order='F').tolist()
            op += k * k
        out[c['id']] = r
    if og != len(fit) or op != len(pen):
        raise RuntimeError('R output length mismatch')
    return out, versions[:2], versions


def stored_cases(cases, *, epsilon=None, penalty=False):
    return [dict(id=c['id'], k=c.get('k', 10), x=c['x'], y=c['y'], grid=c['grid'],
                 epsilon=epsilon, penalty=penalty) for c in cases]


def contract_inputs(case):
    # Exact recipe of tests/test_gam_contract_integration.py.
    x = np.linspace(0, 1, 160)
    if case['kind'] == 'repeated':
        x = np.round(x * 30) / 30
    if case['kind'] == 'uneven':
        x = x ** 3
    y = np.sin(6 * x) + np.random.default_rng(case['seed']).normal(0, .1, 160)
    return x, y, np.linspace(-.1, 1.1, 81)


def check_archived_contract_inputs(cases):
    if not (CONTRACT_RUN / 'input.csv').exists():
        return 'archived run-20261111-contract/matrix not present; recipe inputs used unchecked'
    import pandas as pd
    inp = pd.read_csv(CONTRACT_RUN / 'input.csv', float_precision='round_trip')
    grid = pd.read_csv(CONTRACT_RUN / 'grid.csv', float_precision='round_trip')
    for c in cases:
        a, g = inp[inp.id == c['id']], grid[grid.id == c['id']]
        if not (same_bits(a.x, c['x']) and same_bits(a.y, c['y']) and same_bits(g.x, c['grid'])
                and (a.k == c['k']).all()):
            raise RuntimeError(f"{c['id']}: recipe inputs differ from archived contract input")
    return 'recipe inputs bit-identical to archived run-20261111-contract/matrix input.csv/grid.csv'


def check_krange_inputs(cases):
    import pandas as pd
    inp = pd.read_csv(KRANGE / 'input.csv', float_precision='round_trip')
    grid = pd.read_csv(KRANGE / 'grid.csv', float_precision='round_trip')
    for c in cases:
        a, g = inp[inp.id == c['id']], grid[grid.id == c['id']]
        if not (same_bits(a.x, c['x']) and same_bits(a.y, c['y']) and same_bits(g.x, c['grid'])
                and (a.k == c['k']).all()):
            raise RuntimeError(f"{c['id']}: high-k inputs differ from k-range oracle input")


def export_cs(work, rscript):
    old = json.loads((DATA / 'gam_cs_r_reference.json').read_text())
    res, ver, _ = run_r(stored_cases(old['cases'], epsilon=1e-10), work, rscript, full_convergence=True)
    cases = [dict(id=c['id'], x=c['x'], y=c['y'], grid=c['grid'],
                  fit=res[c['id']]['fit'], se=res[c['id']]['se'], edf=res[c['id']]['edf'],
                  scale=res[c['id']]['scale'], raw_lambda=res[c['id']]['raw_lambda'],
                  negative_reml=res[c['id']]['negative_reml']) for c in old['cases']]
    header = (f'{ver[0]}, {ver[1]}; inputs, ids and prediction grids of the synthetic expanded.R '
              f'matrix (seed 42) kept unchanged; s(x,bs=cs,k=10), Gaussian, REML, '
              f'gam.control(epsilon=1e-10); raw_lambda = sp/S.scale; refit by {EXPORTER}.')
    return dict(reference=header, cases=cases), dict(separators=(',', ':')), ''


def export_k25(work, rscript):
    old = json.loads((DATA / 'gam_cs_k25_r_reference.json').read_text())
    res, ver, _ = run_r(stored_cases(old['cases']), work, rscript)
    cases = [dict(id=c['id'], k=c['k'], x=c['x'], y=c['y'], grid=c['grid'],
                  **{n: res[c['id']][n] for n in ('fit', 'se', 'edf', 'scale', 'sp', 'negative_reml')},
                  mp=int(res[c['id']]['mp'])) for c in old['cases']]
    return dict(versions=ver, cases=cases), dict(indent=2), '\n'


def export_k20(work, rscript):
    old = json.loads((DATA / 'gam_cs_k20_fixed_penalty_r_reference.json').read_text())
    res, ver, _ = run_r(stored_cases(old['cases'], penalty=True), work, rscript)
    cases = [dict(id=c['id'], k=c['k'], x=c['x'], y=c['y'], grid=c['grid'],
                  **{n: res[c['id']][n] for n in ('fit', 'se', 'edf', 'scale', 'sp', 'negative_reml')},
                  mp=int(res[c['id']]['mp']), raw_penalty=res[c['id']]['raw_penalty'])
             for c in old['cases']]
    return dict(scope=old['scope'], versions=ver, cases=cases), dict(indent=2), '\n'


def export_contract(work, rscript):
    old = json.loads((DATA / 'gam_contract_matrix.json').read_text())
    inputs = []
    for c in old['cases']:
        x, y, grid = contract_inputs(c)
        inputs.append(dict(id=c['id'], k=c['k'], x=x, y=y, grid=grid, epsilon=None, penalty=False))
    note = check_archived_contract_inputs(inputs)
    res, ver, _ = run_r(inputs, work, rscript)
    cases = [dict(id=c['id'], seed=c['seed'], k=c['k'], kind=c['kind'],
                  **{n: res[c['id']][n] for n in ('fit', 'se', 'edf', 'scale', 'sp', 'negative_reml')},
                  mp=float(res[c['id']]['mp'])) for c in old['cases']]
    sha = hashlib.sha256((work / 'reference.csv').read_bytes()).hexdigest()
    prov = (f'mgcv full-fit references, {ver[0]} / {ver[1]}, refit by {EXPORTER} on the '
            f'synthetic inputs of tests/test_gam_contract_integration.py (seeds 7/42/101, '
            f'k 3..30, regular/repeated/uneven); reference_sha256 is the SHA-256 of the '
            f'R-written reference.csv of that run; synthetic data only; no penalties.')
    doc = dict(provenance=prov, reference_sha256=sha, limits=old['limits'], cases=cases)
    return doc, dict(separators=(',', ':')), '\n', note


def export_high_k(work, rscript):
    old = json.loads((DATA / 'gam_high_k_r_reference.json').read_text())
    check_krange_inputs(old['cases'])
    res, ver, _ = run_r(stored_cases(old['cases']), work, rscript)
    cases = [dict(id=c['id'], k=c['k'], x=c['x'], y=c['y'], grid=c['grid'],
                  **{n: res[c['id']][n] for n in ('fit', 'se', 'edf', 'scale', 'sp', 'negative_reml')},
                  mp=int(res[c['id']]['mp']), converged=True) for c in old['cases']]
    prov = (f'{ver[0]} / {ver[1]}; refit by {EXPORTER} on the unchanged inputs of '
            f'tests/fixtures/gam/run-20261112-k-range/oracle (input.csv/grid.csv)')
    return dict(provenance=prov, cases=cases), dict(indent=2), '\n'


EXPORTS = dict(gam_cs_r_reference=export_cs, gam_cs_k25_r_reference=export_k25,
               gam_cs_k20_fixed_penalty_r_reference=export_k20,
               gam_contract_matrix=export_contract, gam_high_k_r_reference=export_high_k)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--rscript', required=True)
    ap.add_argument('--work', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--only', nargs='*', choices=sorted(EXPORTS))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for name in a.only or EXPORTS:
        result = EXPORTS[name](a.work / name, a.rscript)
        doc, fmt, tail = result[:3]
        text = json.dumps(doc, **fmt) + tail
        (a.out / f'{name}.json').write_text(text)
        extra = f' ({result[3]})' if len(result) > 3 else ''
        print(f'{name}: {len(doc["cases"])} cases written{extra}', flush=True)
    print((a.work / next(iter(a.only or EXPORTS)) / 'versions.txt').read_text().strip())


if __name__ == '__main__':
    main()
