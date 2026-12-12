"""Oracle: scTidy's native arboreto/pySCENIC/ctxcore ports vs the original packages.

The originals are only test oracles. They run in a fresh subprocess with the
legacy Dask dataframe selected (DASK_DATAFRAME__QUERY_PLANNING=False), on
synthetic expression, synthetic Feather ranking databases and a synthetic motif
annotation table. The native side runs in this process without that variable.
Skipped when any original package is not importable.
"""
import importlib.util
import os
import pickle
import subprocess
import sys
import textwrap

import numpy as np
import pandas as pd
import pytest

ORIGINALS = ('arboreto', 'pyscenic', 'ctxcore', 'dask', 'distributed', 'pyarrow')
MISSING = [name for name in ORIGINALS if importlib.util.find_spec(name) is None]
pytestmark = pytest.mark.skipif(bool(MISSING), reason=f'oracle packages unavailable: {MISSING}')

SEED = 11
TOL = 1e-12  # floating-point summation-order tolerance for AUC/NES (edge sets/ranks must match exactly)
ORACLE = textwrap.dedent('''
    import pickle, sys, tempfile
    import dask
    import numpy as np, pandas as pd
    from threadpoolctl import threadpool_limits
    from distributed import Client, LocalCluster
    from arboreto.algo import grnboost2, genie3
    from ctxcore.genesig import Regulon
    from ctxcore.rnkdb import FeatherRankingDatabase
    from pyscenic.aucell import aucell
    from pyscenic.utils import modules_from_adjacencies
    from pyscenic.prune import prune2df
    from pyscenic.transform import df2regulons

    data = pickle.load(open(sys.argv[1], 'rb'))
    out = {}

    def run(fn, *args, **kwargs):
        # A fresh single-thread in-process scheduler per call (as scTidy's former wrapper did).
        with tempfile.TemporaryDirectory() as tmp:
            with LocalCluster(n_workers=1, threads_per_worker=1, processes=False, dashboard_address=None,
                              memory_limit=0, host='127.0.0.1', protocol='tcp', local_directory=tmp,
                              scheduler_kwargs={'dashboard': False, 'dashboard_address': '127.0.0.1:0'}) as cluster:
                with Client(cluster, set_as_default=False) as client:
                    return fn(*args, client_or_address=client, **kwargs)

    with threadpool_limits(limits=1):
        grn = data['grn']
        for name, algo in (('grnboost2', grnboost2), ('genie3', genie3)):
            out[name] = run(algo, grn['x'], tf_names=grn['tfs'], seed=grn['seed'], verbose=False)
        sigs = [Regulon(name=n, transcription_factor=tf, gene2weight=g2w, gene2occurrence=[],
                        context=frozenset(), score=0.) for n, tf, g2w in data['aucell']['signatures']]
        out['aucell'] = {}
        for noweights in (False, True):
            for normalize in (False, True):
                out['aucell'][noweights, normalize] = aucell(
                    data['aucell']['x'], sigs, auc_threshold=data['aucell']['auc_threshold'],
                    noweights=noweights, normalize=normalize, seed=data['aucell']['seed'], num_workers=1)
        ctx = data['ctx']
        out['ctx'] = {}
        for key, kw in ctx['cases'].items():
            modules = modules_from_adjacencies(
                ctx['adj'], ctx['x'], thresholds=kw['thresholds'], top_n_targets=kw['top_n_targets'],
                top_n_regulators=kw['top_n_regulators'], min_genes=kw['min_genes'],
                absolute_thresholds=False, rho_dichotomize=True,
                keep_only_activating=kw['keep_only_activating'], rho_threshold=kw['rho_threshold'],
                rho_mask_dropouts=kw['mask_dropouts'])
            dbs = [FeatherRankingDatabase(p, f'ranking_{i}') for i, p in enumerate(ctx['paths'])]
            with dask.config.set({'dataframe.convert-string': False}):
                table = run(prune2df, dbs, modules, ctx['annotations'], rank_threshold=kw['rank_threshold'],
                            auc_threshold=kw['auc_threshold'], nes_threshold=kw['nes_threshold'],
                            motif_similarity_fdr=kw['motif_similarity_fdr'],
                            orthologuous_identity_threshold=kw['orthologous_identity_threshold'],
                            weighted_recovery=kw['weighted_recovery'], num_workers=1, module_chunksize=1,
                            filter_for_annotation=True)
                regulons = df2regulons(table) if len(table) else []
            out['ctx'][key] = dict(
                modules=[(m.name, m.transcription_factor, sorted(m.context), list(m.gene2weight.items()))
                         for m in modules],
                table=pd.DataFrame(table),
                regulons=[(r.name, r.transcription_factor, sorted(r.context), list(r.gene2weight.items()))
                          for r in regulons])
    pickle.dump(out, open(sys.argv[2], 'wb'))
''')


def _grn_data():
    rng = np.random.default_rng(SEED)
    cells, genes = 70, [f'G{i:02d}' for i in range(14)]
    tfs = ['G00', 'G01', 'G02', 'G03', 'G04']
    x = rng.gamma(2.0, 1.0, (cells, len(genes)))
    x[:, 5] = 2 * x[:, 0] + rng.normal(0, .2, cells)
    x[:, 6] = x[:, 1] * x[:, 2] + rng.normal(0, .2, cells)
    x[:, 7] = np.maximum(x[:, 3] - x[:, 0], 0) + rng.normal(0, .1, cells)
    x[rng.random(x.shape) < .15] = 0.
    x = np.clip(x, 0., None)
    return pd.DataFrame(x, columns=genes, index=[f'c{i}' for i in range(cells)]), tfs


def _ctx_resources(directory):
    import pyarrow as pa
    import pyarrow.feather as feather
    rng = np.random.default_rng(SEED + 1)
    tfs = ['TF_A', 'TF_B', 'TF_C']
    genes = tfs + [f'T{i:03d}' for i in range(117)]
    targets = {'TF_A': genes[3:28], 'TF_B': genes[28:53], 'TF_C': genes[53:73]}
    cells = 40
    driver = np.linspace(1., 5., cells)
    x = pd.DataFrame(rng.uniform(.5, 5, (cells, len(genes))), columns=genes,
                     index=[f'cell_{i}' for i in range(cells)])
    x['TF_A'], x['TF_B'], x['TF_C'] = driver, driver, rng.permutation(driver)
    for g in targets['TF_A']:
        x[g] = driver + rng.normal(0, .3, cells)
    for g in targets['TF_B']:
        x[g] = 6 - driver + rng.normal(0, .3, cells)
    for g in targets['TF_C']:
        x[g] = x['TF_C'] + rng.normal(0, .5, cells)
    x[rng.random(x.shape) < .05] = 0.
    x = x.clip(lower=0.)
    rows = []
    for tf, gg in targets.items():
        for i, g in enumerate(gg):
            rows.append((tf, g, float(rng.gamma(2., 1.)) + (3. if i < 10 else 0.)))
        for g in rng.choice(genes[73:], 8, replace=False):
            rows.append((tf, str(g), float(rng.gamma(1., .5))))
    adj = pd.DataFrame(rows, columns=['TF', 'target', 'importance'])
    adj = adj.sort_values('importance', ascending=False, kind='stable').reset_index(drop=True)
    paths = []
    for d, n_motifs in enumerate((24, 18)):
        db_genes = genes if d == 0 else genes[:-6]  # second database misses a few genes
        motif_ids = [f'db{d}_motif_{i:02d}' for i in range(n_motifs)]
        ranks = []
        for i in range(n_motifs):
            if i < 9:
                tf = tfs[i % 3]
                head = list(rng.permutation(targets[tf]))[:15 + i]
                order = head + list(rng.permutation([g for g in db_genes if g not in head]))
            else:
                order = list(rng.permutation(db_genes))
            ranks.append({g: j for j, g in enumerate(order) if g in db_genes})
        dtype = pa.int16() if d == 0 else pa.int32()
        table = pa.table({**{g: pa.array([r[g] for r in ranks], type=dtype) for g in db_genes},
                          'motifs': pa.array(motif_ids)})
        path = os.path.join(directory, f'synthetic_{d}.genes_vs_motifs.rankings.feather')
        feather.write_feather(table, path)
        paths.append(path)
    headers = ['#motif_id', 'motif_name', 'motif_description', 'source_name', 'source_version',
               'gene_name', 'motif_similarity_qvalue', 'similar_motif_id', 'similar_motif_description',
               'orthologous_identity', 'orthologous_gene_name', 'orthologous_species', 'description']
    lines = []
    for d, n_motifs in enumerate((24, 18)):
        for i in range(n_motifs):
            if i % 5 == 4:
                continue  # unannotated motif
            for tf in tfs:
                q = 0.0 if (i % 3) == tfs.index(tf) else float(rng.choice([0.0, 0.0005, 0.002]))
                ident = float(rng.choice([1.0, 0.6, 0.3]))
                desc = 'gene is directly annotated' if q == 0 else f'motif similar to db{d}_{i} (q={q})'
                lines.append([f'db{d}_motif_{i:02d}', 'm', 'synthetic', 'synthetic', '1', tf, repr(q), '', '',
                              repr(ident), tf, 'synthetic', desc])
                if i % 4 == 0:  # duplicated (TF, motif) annotation with a different q-value
                    lines.append([f'db{d}_motif_{i:02d}', 'm', 'synthetic', 'synthetic', '1', tf, '0.0001',
                                  '', '', '0.9', tf, 'synthetic', f'duplicate evidence db{d}_{i}'])
    annotations = os.path.join(directory, 'synthetic_motif_annotations.tbl')
    with open(annotations, 'w') as fh:
        fh.write('\t'.join(headers) + '\n' + '\n'.join('\t'.join(r) for r in lines) + '\n')
    return x, adj, paths, annotations


CTX_CASES = {
    'default_like': dict(thresholds=(0.75, 0.9), top_n_targets=(50,), top_n_regulators=(5, 10, 50), min_genes=5,
                         keep_only_activating=True, rho_threshold=0.03, mask_dropouts=True, rank_threshold=60,
                         auc_threshold=0.1, nes_threshold=2.0, motif_similarity_fdr=0.001,
                         orthologous_identity_threshold=0.0, weighted_recovery=False),
    'both_signs_weighted': dict(thresholds=(0.5,), top_n_targets=(20,), top_n_regulators=(2,), min_genes=5,
                                keep_only_activating=False, rho_threshold=0.05, mask_dropouts=False,
                                rank_threshold=80, auc_threshold=0.05, nes_threshold=1.5,
                                motif_similarity_fdr=0.003, orthologous_identity_threshold=0.5,
                                weighted_recovery=True),
}


@pytest.fixture(scope='module')
def oracle(tmp_path_factory):
    directory = tmp_path_factory.mktemp('regulon_oracle')
    grn_x, tfs = _grn_data()
    ctx_x, adj, paths, annotations = _ctx_resources(str(directory))
    aucell_x = ctx_x.copy()
    signatures = [('TF_A(+)', 'TF_A', {g: float(w) for g, w in zip(['TF_A'] + [f'T{i:03d}' for i in range(25)],
                                                                    np.linspace(3., .5, 26))}),
                  ('TF_B(+)', 'TF_B', {g: 1.0 for g in ['TF_B'] + [f'T{i:03d}' for i in range(25, 50)]}),
                  ('partial', 'TF_C', {g: 2.0 for g in ['TF_C', 'T060', 'absent1', 'absent2']}),
                  ('mostly_present', 'TF_C', {**{f'T{i:03d}': 1.5 for i in range(50, 70)}, 'absent3': 1.0})]
    data = dict(grn=dict(x=grn_x, tfs=tfs, seed=SEED),
                aucell=dict(x=aucell_x, signatures=signatures, auc_threshold=0.08, seed=SEED),
                ctx=dict(x=ctx_x, adj=adj, paths=paths, annotations=annotations, cases=CTX_CASES))
    inp, outp = directory / 'input.pkl', directory / 'output.pkl'
    script = directory / 'oracle.py'
    script.write_text(ORACLE)
    with open(inp, 'wb') as fh:
        pickle.dump(data, fh)
    env = dict(os.environ, DASK_DATAFRAME__QUERY_PLANNING='False', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    done = subprocess.run([sys.executable, '-B', str(script), str(inp), str(outp)], cwd=str(directory),
                          env=env, capture_output=True, text=True, timeout=1800)
    assert done.returncode == 0, done.stderr[-4000:]
    with open(outp, 'rb') as fh:
        return data, pickle.load(fh)


def _edges(frame):
    frame = frame[['TF', 'target', 'importance']].copy()
    return frame.sort_values(['target', 'TF'], kind='stable').reset_index(drop=True)


@pytest.mark.parametrize('method', ['grnboost2', 'genie3'])
def test_grn_importances_match_arboreto(oracle, method):
    from sctidy.regulon._grn_native import infer_network
    from sctidy.regulon.inference import run_pyscenic_grn
    data, out = oracle
    x, tfs = data['grn']['x'], data['grn']['tfs']
    tf, target, importance = infer_network(x.to_numpy(), list(x.columns), tfs, method=method, seed=SEED)
    native = _edges(pd.DataFrame({'TF': tf, 'target': target, 'importance': importance}))
    expected = _edges(out[method])
    assert len(native) == len(expected) > 0
    assert list(zip(native.TF, native.target)) == list(zip(expected.TF.astype(str), expected.target.astype(str)))
    diff = np.abs(native.importance.to_numpy() - expected.importance.to_numpy().astype(float)).max()
    print(f'{method} max |importance diff| = {diff:.3e}')
    assert diff == 0.0
    # Worker count must not change any regression (seed is per target).
    tf2, target2, importance2 = infer_network(x.to_numpy(), list(x.columns), tfs, method=method, seed=SEED,
                                              n_jobs=2)
    parallel = _edges(pd.DataFrame({'TF': tf2, 'target': target2, 'importance': importance2}))
    pd.testing.assert_frame_equal(parallel, native, check_exact=True)
    # Public wrapper: same edge set and values as the original arboreto run.
    wrapped = run_pyscenic_grn(x, tf_names=tfs, expression_scale='normalized', method=method, random_seed=SEED)
    pd.testing.assert_frame_equal(_edges(wrapped), native, check_exact=True)


def test_aucell_matches_pyscenic(oracle):
    from sctidy.regulon._ctxcore_native import Regulon
    from sctidy.regulon._pyscenic_native import aucell
    data, out = oracle
    sigs = [Regulon(name=n, transcription_factor=tf, gene2weight=g2w) for n, tf, g2w in data['aucell']['signatures']]
    worst = 0.0
    for (noweights, normalize), expected in out['aucell'].items():
        native = aucell(data['aucell']['x'], sigs, auc_threshold=data['aucell']['auc_threshold'],
                        noweights=noweights, normalize=normalize, seed=SEED)
        # pySCENIC's unstack('Regulon') returns cells/regulons lexically sorted; the native port keeps
        # input order (scTidy's wrapper reindexes by name either way), so align labels before comparing.
        assert sorted(native.index) == list(expected.index) and sorted(native.columns) == list(expected.columns)
        expected = expected.loc[native.index, native.columns]
        a, b = native.to_numpy(), expected.to_numpy()
        assert np.array_equal(np.isnan(a), np.isnan(b))
        worst = max(worst, float(np.nanmax(np.abs(a - b))) if a.size else 0.0)
    print(f'AUCell max |AUC diff| = {worst:.3e}')
    # Exact in isolation; ~1 ulp (5.6e-17) was observed inside the full serial suite.
    assert worst <= TOL
    assert (out['aucell'][False, False]['partial'] == 0).all()


@pytest.mark.parametrize('case', sorted(CTX_CASES))
def test_modules_motif_enrichment_and_regulons_match_pyscenic(oracle, case):
    from sctidy.regulon._ctxcore_native import FeatherRankingDatabase
    from sctidy.regulon._pyscenic_native import (
        df2regulons,
        load_motif_annotations,
        modules_from_adjacencies,
        prune2df,
    )
    data, out = oracle
    ctx, kw, expected = data['ctx'], CTX_CASES[case], out['ctx'][case]
    modules = modules_from_adjacencies(
        ctx['adj'], ctx['x'], thresholds=kw['thresholds'], top_n_targets=kw['top_n_targets'],
        top_n_regulators=kw['top_n_regulators'], min_genes=kw['min_genes'],
        keep_only_activating=kw['keep_only_activating'], rho_threshold=kw['rho_threshold'],
        rho_mask_dropouts=kw['mask_dropouts'])
    got = [(m.name, m.transcription_factor, sorted(m.context), list(m.gene2weight.items())) for m in modules]
    assert got == expected['modules'] and len(got) > 0
    dbs = [FeatherRankingDatabase(p, f'ranking_{i}') for i, p in enumerate(ctx['paths'])]
    annotations = load_motif_annotations(ctx['annotations'], motif_similarity_fdr=kw['motif_similarity_fdr'],
                                         orthologous_identity_threshold=kw['orthologous_identity_threshold'])
    table = prune2df(dbs, modules, annotations, rank_threshold=kw['rank_threshold'],
                     auc_threshold=kw['auc_threshold'], nes_threshold=kw['nes_threshold'],
                     weighted_recovery=kw['weighted_recovery'], filter_for_annotation=True)
    ref = expected['table']
    assert len(table) == len(ref) > 0
    assert [tuple(i) for i in table.index] == [tuple(i) for i in ref.index]
    assert list(table.columns) == list(ref.columns)
    numeric = [('Enrichment', c) for c in ('AUC', 'NES', 'MotifSimilarityQvalue', 'OrthologousIdentity')]
    diff = float(np.nanmax(np.abs(table[numeric].to_numpy(float) - ref[numeric].to_numpy(float))))
    print(f'{case}: {len(table)} enriched motifs; max |AUC/NES/q/identity diff| = {diff:.3e}')
    # Exact in isolation; ~2 ulp (4.4e-16) was observed inside the full serial suite.
    assert diff <= TOL
    assert np.array_equal(table[numeric].isna().to_numpy(), ref[numeric].isna().to_numpy())
    for column in ('Annotation', 'Context', 'RankAtMax'):
        assert list(table[('Enrichment', column)]) == list(ref[('Enrichment', column)]), column
    for left, right in zip(table[('Enrichment', 'TargetGenes')], ref[('Enrichment', 'TargetGenes')]):
        assert [g for g, _ in left] == [g for g, _ in right]
        assert np.array_equal(np.array([w for _, w in left], float), np.array([w for _, w in right], float))
    regulons = [(r.name, r.transcription_factor, sorted(r.context), list(r.gene2weight.items()))
                for r in df2regulons(table)]
    assert len(regulons) == len(expected['regulons'])
    for mine, theirs in zip(regulons, expected['regulons']):
        assert mine[:3] == theirs[:3]
        assert [g for g, _ in mine[3]] == [g for g, _ in theirs[3]]
        assert np.array_equal(np.array([w for _, w in mine[3]], float), np.array([w for _, w in theirs[3]], float))


def test_public_cistarget_wrappers_match_pyscenic(oracle):
    from sctidy.regulon.cistarget import finalize_pyscenic_regulons, run_pyscenic_cistarget
    data, out = oracle
    ctx, kw = data['ctx'], CTX_CASES['default_like']
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        table = run_pyscenic_cistarget(
            ctx['x'], ctx['adj'], ranking_paths=ctx['paths'], motif_annotations_path=ctx['annotations'],
            expression_scale='normalized', rank_threshold=kw['rank_threshold'], auc_threshold=kw['auc_threshold'],
            nes_threshold=kw['nes_threshold'], min_genes=kw['min_genes'], thresholds=kw['thresholds'],
            top_n_targets=kw['top_n_targets'], top_n_regulators=kw['top_n_regulators'],
            rho_threshold=kw['rho_threshold'], mask_dropouts=kw['mask_dropouts'],
            keep_only_activating=kw['keep_only_activating'], motif_similarity_fdr_cutoff=kw['motif_similarity_fdr'],
            orthologous_identity_threshold=kw['orthologous_identity_threshold'],
            weighted_recovery=kw['weighted_recovery'])
    ref = out['ctx']['default_like']['table']
    assert [tuple(i) for i in table.index] == [tuple(i) for i in ref.index]
    numeric = [('Enrichment', c) for c in ('AUC', 'NES')]
    assert np.abs(table[numeric].to_numpy(float) - ref[numeric].to_numpy(float)).max() <= TOL
    membership = finalize_pyscenic_regulons(table)
    expected = pd.DataFrame([(name, tf, g, float(w)) for name, tf, _, items in out['ctx']['default_like']['regulons']
                             for g, w in items], columns=['regulon', 'tf', 'target', 'weight'])
    key = ['regulon', 'target']
    pd.testing.assert_frame_equal(membership.sort_values(key).reset_index(drop=True),
                                  expected.sort_values(key).reset_index(drop=True), check_exact=True)
