"""Oracle: scTidy's native CellPhoneDB statistical analysis vs installed CellPhoneDB 5.0.1.

CellPhoneDB is only a test oracle. It runs in a fresh subprocess with
NUMBA_NUM_THREADS=1 (numpy_groupies' single-thread float32 group mean) and
threads=1, on synthetic log1p expression over genes of the real CellPhoneDB
v5.0.0 database, including complexes and a complex with a missing subunit.
The permutation RNG is matched (np.random.seed(debug_seed) + global shuffles),
so means, p-values, significant means and deconvoluted tables must be equal
exactly. Skipped when cellphonedb or the database zip is unavailable.
"""
from tests import _paths
import importlib.util
import os
import pickle
import subprocess
import sys
import textwrap
import zipfile
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest

DB = Path(_paths.setting('SCTIDY_CELLPHONEDB_ZIP') or _paths.MISSING_DIR)
pytestmark = [
    pytest.mark.skipif(importlib.util.find_spec('cellphonedb') is None, reason='cellphonedb oracle not installed'),
    pytest.mark.skipif(not DB.is_file(), reason='CellPhoneDB v5.0.0 database zip not available'),
]
TABLES = ('means', 'pvalues', 'significant_means', 'deconvoluted', 'deconvoluted_percents')
CASES = {
    'symbols_4groups': dict(counts_data='hgnc_symbol', groups={'B cell': 9, 'T-cell': 21, 'mono': 26, 'NK': 34},
                            iterations=120, threshold=0.1, pvalue=0.05, seed=42, data_seed=3),
    'ensembl_3groups': dict(counts_data='ensembl', groups={'c2': 30, 'c10': 15, 'c1': 22},
                            iterations=77, threshold=0.25, pvalue=0.2, seed=2026, data_seed=8),
}

ORACLE = textwrap.dedent('''
    import os, pickle, sys
    import anndata as ad, pandas as pd
    from cellphonedb.src.core.methods import cpdb_statistical_analysis_method
    data = pickle.load(open(sys.argv[1], 'rb'))
    out = {}
    for key, case in data['cases'].items():
        work = os.path.join(sys.argv[3], key)
        os.makedirs(work)
        meta = os.path.join(work, 'meta.tsv')
        pd.DataFrame({'Cell': case['cells'], 'cell_type': case['labels']}).to_csv(meta, sep='\\t', index=False)
        counts = ad.AnnData(X=case['x'].copy(), obs=pd.DataFrame(index=case['cells']),
                            var=pd.DataFrame(index=case['genes']))
        res = cpdb_statistical_analysis_method.call(
            cpdb_file_path=data['db'], meta_file_path=meta, counts_file_path=counts,
            counts_data=case['counts_data'], output_path=work, iterations=case['iterations'],
            threshold=case['threshold'], pvalue=case['pvalue'], threads=1, debug_seed=case['seed'],
            subsampling=False, score_interactions=False, debug=False, separator='|', output_suffix='oracle')
        out[key] = {k: (v if isinstance(v, pd.DataFrame) else ('class', v.__name__)) for k, v in res.items()}
    pickle.dump(out, open(sys.argv[2], 'wb'))
''')


def _case_data(case):
    """Genes of ~45 real interactions (simple + complex partners) plus decoys; sparse log1p data."""
    with zipfile.ZipFile(DB) as z:
        genes = pd.read_csv(z.open('gene_table.csv')).dropna(subset=['hgnc_symbol'])
        proteins = pd.read_csv(z.open('protein_table.csv'))
        comp = pd.read_csv(z.open('complex_composition_table.csv'))
        edges = pd.read_csv(z.open('interaction_table.csv'))
    gp = genes.merge(proteins, left_on='protein_id', right_on='id_protein')
    gene_of = gp.drop_duplicates('protein_multidata_id').set_index('protein_multidata_id')[case['counts_data']]
    members = comp.groupby('complex_multidata_id')['protein_multidata_id'].apply(list).to_dict()
    chosen, n_complex, used = [], 0, {}
    for row in edges.itertuples():
        pair = (row.multidata_1_id, row.multidata_2_id)
        parts = [members.get(m, [m]) for m in pair]
        complexes = [m for m in pair if m in members]
        if not all(p in gene_of.index for part in parts for p in part):
            continue
        if complexes and (n_complex >= 15 or any(used.get(m, 0) >= 2 for m in complexes)):
            continue
        if not complexes and len(chosen) - n_complex >= 30:
            continue
        chosen.append(parts)
        n_complex += bool(complexes)
        for m in complexes:
            used[m] = used.get(m, 0) + 1
        if len(chosen) == 45:
            break
    assert n_complex >= 10
    ids = list(dict.fromkeys(p for parts in chosen for part in parts for p in part))
    # The last multi-subunit complex loses one subunit (exercises complex filtering).
    dropped = [m[0] for parts in chosen for m in parts if len(m) > 1][-1]
    names = [str(gene_of[p]) for p in ids if p != dropped] + ['DECOY_1', 'DECOY_2']
    rng = np.random.default_rng(case['data_seed'])
    labels = [g for g, n in case['groups'].items() for _ in range(n)]
    cells = [f'cell_{i:03d}' for i in rng.permutation(len(labels))]
    x = rng.gamma(1.2, 1.0, (len(labels), len(names)))
    for k, g in enumerate(case['groups']):  # group-specific up-regulation of a gene subset
        rows = np.array(labels) == g
        x[np.ix_(rows, rng.choice(len(names), len(names) // 3, replace=False))] *= 4
    x[rng.random(x.shape) < .45] = 0.
    x[:, 3] = 0.  # an all-zero gene
    x = np.log1p(x / np.maximum(x.sum(axis=1, keepdims=True), 1e-9) * 1e4).astype(np.float32)
    return dict(case, cells=cells, labels=labels, genes=names, x=x)


@pytest.fixture(scope='module')
def oracle(tmp_path_factory):
    directory = tmp_path_factory.mktemp('cpdb_oracle')
    data = dict(db=str(DB), cases={key: _case_data(case) for key, case in CASES.items()})
    inp, outp, script = directory / 'input.pkl', directory / 'output.pkl', directory / 'oracle.py'
    script.write_text(ORACLE)
    with open(inp, 'wb') as fh:
        pickle.dump(data, fh)
    (directory / 'work').mkdir()
    env = dict(os.environ, NUMBA_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    done = subprocess.run([sys.executable, '-B', str(script), str(inp), str(outp), str(directory / 'work')],
                          cwd=str(directory), env=env, capture_output=True, text=True, timeout=1800)
    assert done.returncode == 0, done.stderr[-4000:]
    with open(outp, 'rb') as fh:
        return data, pickle.load(fh)


def _max_numeric_diff(left, right):
    columns = [c for c in left.columns if pd.api.types.is_float_dtype(left[c])]
    a, b = left[columns].to_numpy(float), right[columns].to_numpy(float)
    assert np.array_equal(np.isnan(a), np.isnan(b))
    return float(np.nanmax(np.abs(a - b))) if np.isfinite(a).any() else 0.0, len(columns)


def _anndata(case):
    a = ad.AnnData(X=case['x'].copy(), obs=pd.DataFrame({'group': case['labels']}, index=case['cells']),
                   var=pd.DataFrame(index=case['genes']))
    a.uns['sctidy'] = {'sources': {'X': {'kind': 'log1p_normalized'}}}
    return a


@pytest.mark.parametrize('n_jobs', [1, 2])
@pytest.mark.parametrize('key', sorted(CASES))
def test_native_statistical_analysis_matches_cellphonedb(oracle, key, n_jobs):
    from sctidy.communication.cellphonedb import run_cellphonedb_statistical
    data, out = oracle
    case, expected = data['cases'][key], out[key]
    if n_jobs > 1:  # only n_jobs=1 is supported in this release
        with pytest.raises(ValueError, match='n_jobs=2: multi-threaded'):
            run_cellphonedb_statistical(_anndata(case), source='X', groupby='group', species='human',
                                        counts_data=case['counts_data'], database_zip=DB,
                                        n_permutations=case['iterations'], n_jobs=n_jobs)
        return
    result = run_cellphonedb_statistical(
        _anndata(case), source='X', groupby='group', species='human', counts_data=case['counts_data'],
        database_zip=DB, n_permutations=case['iterations'], threshold=case['threshold'], p_value_cutoff=case['pvalue'],
        n_jobs=n_jobs, random_seed=case['seed'])
    assert expected['CellSign_active_interactions'] == ('class', 'DataFrame')
    assert result['CellSign_active_interactions'] is pd.DataFrame
    assert result['CellSign_active_interactions_deconvoluted'] is pd.DataFrame
    pvalues = expected['pvalues'].select_dtypes(float).to_numpy()
    assert ((pvalues > 0) & (pvalues < 1)).any()  # the permutation null is exercised
    assert expected['means'][['partner_a', 'partner_b']].apply(lambda s: s.str.startswith('complex:')).any(axis=None)
    report = []
    for table in TABLES:
        diff, n = _max_numeric_diff(result[table], expected[table])
        report.append(f'{table}={diff:.3e} ({len(expected[table])}x{n})')
        pd.testing.assert_frame_equal(result[table], expected[table], check_exact=True)
    print(f'{key} n_jobs={n_jobs}: max |diff| ' + ', '.join(report))
