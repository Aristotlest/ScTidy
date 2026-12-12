"""Species convention: 'human'/'mouse' only, default 'human', mouse-like guard.

The guard warns only when species was omitted; it never switches species, and
an explicit species (either value) skips it."""
import pickle
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from sctidy.core._species import (
    DEFAULT_SPECIES,
    check_species,
    kegg_code,
    mouse_like,
    resolve_species,
    species_info,
)

MOUSE = ['Actb', 'Gapdh', 'Cd3e', 'Lyz2', 'Ptprc', 'Malat1', 'Rps3', 'Rpl5', 'Hba-a1', 'Hbb-bs',
         'mt-Co1', 'mt-Nd1', 'Cd19', 'Ms4a1', 'Nkg7']
HUMAN = ['ACTB', 'GAPDH', 'CD3E', 'LYZ', 'PTPRC', 'MALAT1', 'RPS3', 'RPL5', 'HBA1', 'HBB',
         'MT-CO1', 'MT-ND1', 'CD19', 'MS4A1', 'NKG7']


def adata(genes, seed=0):
    rng = np.random.default_rng(seed)
    a = ad.AnnData(rng.poisson(3, (20, len(genes))).astype(float),
                   obs=pd.DataFrame(index=[f'c{i}' for i in range(20)]),
                   var=pd.DataFrame(index=genes))
    return a


def guard_warnings(caught):
    return [w for w in caught if 'look mouse-like' in str(w.message)]


def test_values_suggestions_and_mapping():
    assert check_species('human') == 'human' and check_species('mouse') == 'mouse'
    for bad, hint in [('hsa', 'human'), ('mmu', 'mouse'), ('mm', 'mouse'), ('Homo sapiens', 'human'),
                      ('mm10', 'mouse')]:
        with pytest.raises(ValueError, match=f"got {bad!r}; use species={hint!r}"):
            check_species(bad)
    with pytest.raises(ValueError, match="must be 'human' or 'mouse'; got 'rat'$"):
        check_species('rat')
    with pytest.raises(ValueError, match="got None"):
        check_species(None)
    assert species_info('mouse') == {'kegg': 'mmu', 'taxon_id': 10090, 'genome_build': 'GRCm38',
                                     'ucsc_build': 'mm10', 'scientific_name': 'Mus musculus'}
    assert (kegg_code('human'), species_info('human')['taxon_id']) == ('hsa', 9606)
    # the sentinel is 'human' in every observable way except identity
    assert DEFAULT_SPECIES == 'human' and repr(DEFAULT_SPECIES) == "'human'"
    assert pickle.loads(pickle.dumps(DEFAULT_SPECIES)) is not None
    assert type(resolve_species(DEFAULT_SPECIES, HUMAN, caller='x')) is str


def test_mouse_like_heuristic():
    assert mouse_like(HUMAN) is None
    assert 'Title-case' in mouse_like(MOUSE) and "'mt-' genes" in mouse_like(MOUSE)
    # mt- rule alone (few symbols), and its MT- veto
    assert mouse_like(['mt-Co1', 'GENE1']) == "'mt-' genes without 'MT-' genes"
    assert mouse_like(['mt-Co1', 'MT-CO1']) is None
    # Title-case rule needs >= 10 alphabetic symbols and a strict majority
    assert mouse_like(MOUSE[:9]) is None
    title = [g for g in MOUSE if not g.startswith('mt-')][:10]
    assert mouse_like(title[:5] + HUMAN[:5]) is None
    assert mouse_like(title[:6] + HUMAN[:5]) == '6/11 alphabetic symbols are Title-case'
    # Ensembl IDs and numeric IDs are not symbols
    assert mouse_like([f'ENSMUSG{i:011d}' for i in range(30)] + [str(i) for i in range(30)]) is None


def test_seurat_qc_metrics_guard_both_directions():
    from sctidy.qc.metrics import add_qc_metrics
    mouse, human = adata(MOUSE), adata(HUMAN)
    with pytest.warns(UserWarning, match=r"add_qc_metrics: species was not given.*species='mouse'") as caught:
        default = add_qc_metrics(mouse, source='X')
    assert all(w.filename == __file__ for w in guard_warnings(caught))
    # never switched: the default still uses the human patterns (no MT- genes here)
    assert (default.obs['pct_mt'] == 0).all()
    with warnings.catch_warnings():
        warnings.filterwarnings('error', message='.*look mouse-like')
        explicit = add_qc_metrics(mouse, source='X', species='mouse')
        human_explicit = add_qc_metrics(mouse, source='X', species='human')
        human_default = add_qc_metrics(human, source='X')
    assert (explicit.obs['pct_mt'] > 0).all()
    pd.testing.assert_frame_equal(human_explicit.obs, default.obs)
    assert (human_default.obs['pct_mt'] > 0).all()
    with pytest.raises(ValueError, match="use species='human'"):
        add_qc_metrics(human, source='X', species='hsa')


def test_qc_metrics_on_ensembl_ids_use_gene_symbols():
    from sctidy.qc.metrics import add_qc_metrics
    symbols = adata(HUMAN)
    ids = symbols.copy()
    ids.var['gene_name'] = ids.var_names.to_numpy()
    ids.var_names = [f'ENSG{i:011d}' for i in range(ids.n_vars)]
    with pytest.warns(UserWarning, match=r"gene symbols in var\['gene_name'\]"):
        out = add_qc_metrics(ids, source='X', species='human')
    expected = add_qc_metrics(symbols, source='X', species='human')
    np.testing.assert_array_equal(out.obs[['pct_mt', 'pct_hb', 'pct_rb']].to_numpy(),
                                  expected.obs[['pct_mt', 'pct_hb', 'pct_rb']].to_numpy())
    assert (out.obs['pct_mt'] > 0).all()
    del ids.var['gene_name']
    with pytest.warns(UserWarning, match='mitochondrial percentage is 0'):
        zero = add_qc_metrics(ids, source='X', species='human')
    assert (zero.obs['pct_mt'] == 0).all()


def test_split_by_ident_guard():
    from sctidy.qc.sample_split import split_by_ident
    import itertools
    a = adata(MOUSE)
    a.obs_names = [f'x_{"".join(b)}-1' for b in itertools.islice(itertools.product('ACGT', repeat=4), 20)]
    a.obs['sample_id'] = ['s1'] * 10 + ['s2'] * 10
    a.obs['orig_ident'] = a.obs['sample_id']
    a.obs['nCount_RNA'] = a.X.sum(1)
    a.obs['nFeature_RNA'] = (a.X > 0).sum(1)
    with pytest.warns(UserWarning, match='split_by_ident: species was not given'):
        split_by_ident(a, source='X')
    with warnings.catch_warnings():
        warnings.filterwarnings('error', message='.*look mouse-like')
        out = split_by_ident(a, source='X', species='mouse')
    assert (out['s1'].obs['pct_mt'] > 0).all()
    with pytest.raises(ValueError, match="use species='mouse'"):
        split_by_ident(a, source='X', species='mm')


def test_cell_cycle_species():
    from sctidy.pp.cell_cycle import CC_GENES_2019, score_cell_cycle
    genes = list(CC_GENES_2019['s_genes'][:12]) + list(CC_GENES_2019['g2m_genes'][:12]) + HUMAN
    human = adata(genes)
    with warnings.catch_warnings():
        warnings.filterwarnings('error', message='.*look mouse-like')
        default = score_cell_cycle(human, source='X', n_bins=4, n_ctrl=3)
    pd.testing.assert_frame_equal(default.obs, score_cell_cycle(human, source='X', n_bins=4, n_ctrl=3, species='human').obs)
    mouse = adata([g.capitalize() for g in genes[:24]] + MOUSE)
    with pytest.warns(UserWarning) as caught:      # human lists, not switched: nothing matches
        with pytest.raises(ValueError, match='no features present'):
            score_cell_cycle(mouse, source='X', n_bins=4, n_ctrl=3)
    assert [str(w.message).split(':')[0] for w in guard_warnings(caught)] == ['score_cell_cycle']
    with pytest.raises(ValueError, match="human symbols; for species='mouse' pass both"):
        score_cell_cycle(mouse, source='X', n_bins=4, n_ctrl=3, species='mouse')
    s_genes = [g.capitalize() for g in genes[:12]]
    g2m = [g.capitalize() for g in genes[12:24]]
    with warnings.catch_warnings():
        warnings.filterwarnings('error', message='.*look mouse-like')
        out = score_cell_cycle(mouse, source='X', n_bins=4, n_ctrl=3, species='mouse', s_genes=s_genes, g2m_genes=g2m)
        # explicit gene lists make species irrelevant, so no guard runs either
        score_cell_cycle(mouse, source='X', n_bins=4, n_ctrl=3, s_genes=s_genes, g2m_genes=g2m)
    assert {'S_Score', 'G2M_Score', 'Phase'} <= set(out.obs)


def test_gene_id_conversion_guard(tmp_path):
    from sctidy.core.gene_annotation_db import convert_gene_ids, convert_gene_ids_to_symbol
    from sctidy.pp.features import annotate_sc_features
    missing = tmp_path / 'absent.sqlite'
    # the guard runs before the database is opened
    with pytest.warns(UserWarning, match='convert_gene_ids: species was not given'):
        with pytest.raises(FileNotFoundError):
            convert_gene_ids(MOUSE, db_path=missing)
    with pytest.warns(UserWarning, match='convert_gene_ids_to_symbol: species was not given'):
        with pytest.raises(FileNotFoundError):
            convert_gene_ids_to_symbol(pd.DataFrame(index=MOUSE), db_path=missing)
    with pytest.warns(UserWarning, match='convert_gene_ids_to_symbol: species was not given'):
        with pytest.raises(FileNotFoundError):
            convert_gene_ids_to_symbol(adata(MOUSE), db_path=missing)
    with warnings.catch_warnings():
        warnings.filterwarnings('error', message='.*look mouse-like')
        for species in ('human', 'mouse'):
            with pytest.raises(FileNotFoundError):
                convert_gene_ids(MOUSE, db_path=missing, species=species)
        with pytest.raises(FileNotFoundError):
            convert_gene_ids(HUMAN, db_path=missing)
    with pytest.warns(UserWarning, match='annotate_sc_features: species was not given'):
        try:
            annotate_sc_features(adata(MOUSE))
        except (FileNotFoundError, ValueError):
            pass                                    # shipped snapshot may be absent
    with pytest.raises(ValueError, match="use species='mouse'"):
        convert_gene_ids(MOUSE, db_path=missing, species='mmu')
    with pytest.raises(ValueError, match="use target_species='mouse'"):
        convert_gene_ids(HUMAN, db_path=missing, species='human', target_species='mmu')


def markers(genes):
    return pd.DataFrame({'cluster': '0', 'gene_id': genes, 'adjusted_p_value': 1e-5, 'avg_log2_fc': 2.0})


def test_ora_and_gsea_guard(monkeypatch):
    from sctidy.stats import _ora_data
    from sctidy.stats.overrepresentation import run_overrepresentation_analysis
    monkeypatch.setattr(_ora_data, '_map_symbols', lambda symbols, code: [])
    with pytest.warns(UserWarning, match='run_overrepresentation_analysis: species was not given'):
        assert run_overrepresentation_analysis(markers(MOUSE)).empty
    with warnings.catch_warnings():
        warnings.filterwarnings('error', message='.*look mouse-like')
        run_overrepresentation_analysis(markers(MOUSE), species='mouse')
        run_overrepresentation_analysis(markers(HUMAN))
    with pytest.raises(ValueError, match="use species='human'"):
        run_overrepresentation_analysis(markers(HUMAN), species='hsa')
    from sctidy.stats.overrepresentation import add_enrichment_gene_symbols
    with pytest.raises(ValueError, match="use species='mouse'"):
        add_enrichment_gene_symbols(pd.DataFrame({'genes': ['1/2']}), species='mmu')


def test_regulon_annotation_guard(monkeypatch):
    from sctidy.regulon import annotation as ra
    regulons = {'Tf(+)': MOUSE}
    with pytest.warns(UserWarning) as caught:
        ra.annotate_pyscenic_regulons_go_kegg(regulons, enrichment_type='GO_BP',
                                                      min_target_genes=100)
    assert len(guard_warnings(caught)) == 1
    with pytest.raises(ValueError, match="use species='mouse'"):
        ra.annotate_pyscenic_regulons_go_kegg(regulons, species='mmu')


def test_cell_communication_guard():
    from sctidy.communication.cellchat import infer_cellchat_communication
    from sctidy.communication.cellphonedb import run_cellphonedb_statistical
    mouse = adata(MOUSE)
    mouse.obs['group'] = ['a', 'b'] * 10
    with pytest.warns(UserWarning, match='infer_cellchat_communication: species was not given'):
        with pytest.raises(Exception):
            infer_cellchat_communication(mouse, source='X', groupby='group', resource=None)
    with warnings.catch_warnings():
        warnings.filterwarnings('error', message='.*look mouse-like')
        with pytest.raises(Exception) as info:
            infer_cellchat_communication(mouse, source='X', groupby='group', species='mouse',
                                         resource=None)
        assert 'species' not in str(info.value)
    with pytest.warns(UserWarning, match='run_cellphonedb_statistical: species was not given'):
        with pytest.raises(Exception):
            run_cellphonedb_statistical(mouse, source='X', groupby='group', counts_data='gene_name',
                                        database_zip='absent.zip')
    with pytest.raises(ValueError, match="species='human' only"):
        run_cellphonedb_statistical(mouse, source='X', groupby='group', species='mouse',
                                    counts_data='gene_name', database_zip='absent.zip')
    with pytest.raises(ValueError, match="use species='human'"):
        infer_cellchat_communication(mouse, source='X', groupby='group', species='hsa', resource=None)
