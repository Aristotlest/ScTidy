"""Native CellPhoneDB statistical (permutation) analysis.

Ported from CellPhoneDB 5.0.1 (Copyright (c) 2023 Wellcome Sanger Institute;
MIT licence, see licenses/cellphonedb/). Ported:
utils/db_utils.py (get_interactions_genes_complex, extract_dataframes_from_db,
unzip), core/preprocessors (meta_preprocessor cell/cell_type path,
counts_preprocessor), core/methods/cpdb_statistical_analysis_method.py (call),
cpdb_statistical_analysis_complex_method.py (call, build_results,
deconvoluted_complex_result_build, deconvolute_interaction_component,
deconvolute_complex_interaction_component),
cpdb_statistical_analysis_helper.py (get_significant_means, shuffle_meta,
build_clusters, filter_counts_by_interactions, filter_empty_cluster_counts,
get_cluster_combinations, build_result_matrix, mean_analysis,
percent_analysis, shuffled_analysis, _statistical_analysis,
shuffled_greater_than_real, build_percent_result, interacting_pair_build,
build_significant_means, filter_interactions_by_counts, prefilters,
get_involved_complex_from_counts, add_multidata_and_means_to_counts),
core/models/complex/complex_helper.py and core/utils/cellsign.py (the
no-active-TF branch).

Modifications: inputs are an in-memory AnnData and a cell -> cell_type table
(no metadata file round trip, no result files); subsampling, interaction
scoring, microenvironments, DEGs, active-TF files, debug pickles and progress
output are not ported. numpy_groupies' per-group mean is replaced by an
explicit float32 accumulation kernel in cell order (numpy_groupies 0.16.3 with
one Numba thread; its multithreaded path sums float32 chunks per thread, so
results can differ in the last float32 bits on large inputs). All permutations
are drawn serially from the NumPy global RNG seeded with ``debug_seed`` exactly
as the single-thread upstream path; ``threads > 1`` only evaluates those same
permutations in worker processes, so results do not depend on ``threads``
(upstream forked workers re-used the parent RNG state). An analysis with no
usable interaction raises ValueError instead of upstream's KeyError.
"""
import io
import logging
import warnings
import zipfile
import numpy as np
import pandas as pd
from numba import njit

LOGGER = logging.getLogger(__name__)

CELLPHONEDB_VERSION = '5.0.1'
BACKEND = 'sctidy.communication._cellphonedb_native (CellPhoneDB 5.0.1 statistical_analysis port)'

MULTIDATA_TABLE_BOOLEAN_COLS = ['receptor', 'other', 'secreted_highlight',
                                'transmembrane', 'secreted', 'peripheral', 'integrin', 'is_complex']
COMPLEX_ID = 'complex_multidata_id'
PROTEIN_ID = 'protein_multidata_id'


# --- database -------------------------------------------------------------------

def _unzip(zip_file_path):
    with open(zip_file_path, 'br') as file:
        content = file.read()
        with zipfile.ZipFile(io.BytesIO(content)) as thezip:
            for zipinfo in thezip.infolist():
                with thezip.open(zipinfo) as thefile:
                    yield zipinfo.filename, thefile


def extract_dataframes_from_db(cpdb_file_path):
    return {name.replace('.csv', ''): pd.read_csv(handle) for name, handle in _unzip(cpdb_file_path)}


def get_interactions_genes_complex(cpdb_file_path):
    """Return (interactions, genes, complex_composition, complex_expanded, gene_synonym2gene_name, receptor2tfs)."""
    db = extract_dataframes_from_db(cpdb_file_path)
    gene_synonym2gene_name = {}
    if 'gene_synonym_to_gene_name' in db:
        gs2gn = db['gene_synonym_to_gene_name']
        gene_synonym2gene_name = dict(zip(gs2gn['Gene Synonym'], gs2gn['Gene Name']))
    mt_table = db['multidata_table']
    for col in MULTIDATA_TABLE_BOOLEAN_COLS:
        mt_table[col] = mt_table[col].astype(bool)
    if 'protein_name' in db['gene_table'].columns:
        db['gene_table'] = db['gene_table'].drop('protein_name', axis=1)
    db['gene_table'] = db['gene_table'][~db['gene_table']['hgnc_symbol'].isnull()]
    genes = pd.merge(db['gene_table'], db['protein_table'], left_on='protein_id', right_on='id_protein')
    genes = pd.merge(genes, mt_table, left_on='protein_multidata_id', right_on='id_multidata')
    complex_composition = db['complex_composition_table']
    suffixes = ('_1', '_2')
    multidata_simple = pd.merge(db['protein_table'], mt_table, left_on='protein_multidata_id', right_on='id_multidata')
    multidata_complex = pd.merge(mt_table, db['complex_table'], left_on='id_multidata', right_on='complex_multidata_id')
    if multidata_complex.empty:
        multidata_expanded = multidata_simple
    else:
        multidata_expanded = pd.concat([multidata_simple, multidata_complex], ignore_index=True, sort=True)
    multidata_expanded = multidata_expanded.astype({'id_multidata': 'int64'})
    interactions = pd.merge(db['interaction_table'], multidata_expanded, how='left',
                            left_on=['multidata_1_id'], right_on=['id_multidata'])
    interactions = pd.merge(interactions, multidata_expanded, how='left',
                            left_on=['multidata_2_id'], right_on=['id_multidata'], suffixes=suffixes)
    complex_expanded = pd.merge(db['complex_table'], mt_table, left_on='complex_multidata_id', right_on='id_multidata')
    interactions.set_index('id_interaction', drop=True, inplace=True)
    complex_composition.set_index('id_complex_composition', inplace=True, drop=True)
    receptor2tfs = {}
    if 'receptor_to_transcription_factor' in db:
        for receptor, tf in db['receptor_to_transcription_factor'][['Receptor', 'TF']].values:
            receptor2tfs.update({receptor: receptor2tfs.get(receptor, []) + [tf]})
    return interactions, genes, complex_composition, complex_expanded, gene_synonym2gene_name, receptor2tfs


# --- user inputs ----------------------------------------------------------------

def counts_preprocessor(counts, meta):
    if not len(counts.columns):
        raise ValueError('Counts values are not decimal values: incorrect format')
    if np.any(counts.dtypes.values != np.dtype('float32')):
        counts = counts.astype(np.float32)
    meta.index = meta.index.astype(str)
    if np.any(~meta.index.isin(counts.columns)):
        raise ValueError('Some cells in meta did not exist in counts')
    if np.any(~counts.columns.isin(meta.index)):
        counts = counts.loc[:, counts.columns.isin(meta.index)]
    return counts


# --- complex helpers ------------------------------------------------------------

def get_involved_complex_composition_from_protein(proteins, complex_compositions):
    multidata_protein = list(proteins.index)
    complex_counts_filtered = complex_compositions[
        complex_compositions['protein_multidata_id'].apply(lambda p: p in multidata_protein)]
    if complex_counts_filtered.empty:
        return pd.DataFrame(columns=complex_compositions.columns)

    def all_protein_involved(complex_row):
        number_proteins_in_counts = len(
            complex_counts_filtered[complex_counts_filtered['complex_multidata_id'] == complex_row['complex_multidata_id']])
        return not number_proteins_in_counts < complex_row['total_protein']

    return complex_counts_filtered[complex_counts_filtered.apply(all_protein_involved, axis=1)]


def map_complex_to_protein_row_ids(complex_composition, counts):
    complex_to_protein_row_ids = {}
    if not complex_composition.empty:
        # == groupby(COMPLEX_ID).apply(lambda x: x[PROTEIN_ID].values).to_dict()
        complex_to_protein_row_ids = {key: group[PROTEIN_ID].values
                                      for key, group in complex_composition.groupby(COMPLEX_ID)}
        for complex_id in list(complex_to_protein_row_ids):
            complex_to_protein_row_ids[complex_id] = [counts.index.get_loc(x)
                                                      for x in complex_to_protein_row_ids[complex_id]]
    return complex_to_protein_row_ids


# --- analysis helpers -----------------------------------------------------------

@njit(cache=True)
def _group_sum_f32(values, codes, n_groups):
    n_rows, n_cols = values.shape
    sums = np.zeros((n_rows, n_groups), dtype=np.float32)
    for i in range(n_rows):
        for j in range(n_cols):
            sums[i, codes[j]] += values[i, j]
    return sums


def _group_mean(codes, values):
    """numpy_groupies.aggregate(codes, values, func='mean', axis=1) (single-thread semantics)."""
    codes = np.asarray(codes, dtype=np.int64)
    n_groups = int(codes.max()) + 1
    sizes = np.bincount(codes, minlength=n_groups)
    if values.dtype == np.float32:
        sums = _group_sum_f32(np.ascontiguousarray(values), codes, n_groups)
        return (sums / sizes).astype(np.float32)
    sums = np.zeros((values.shape[0], n_groups), dtype=np.int64)
    for k in range(n_groups):
        sums[:, k] = values[:, codes == k].sum(axis=1)
    return sums / sizes


def get_significant_means(real_mean_analysis, result_percent, min_significant_mean=None):
    significant_means = real_mean_analysis.values.copy()
    if min_significant_mean:
        mask = result_percent > min_significant_mean
    else:
        mask = result_percent == 0
    significant_means[mask] = np.nan
    return pd.DataFrame(significant_means, index=real_mean_analysis.index, columns=real_mean_analysis.columns)


def shuffle_meta(meta):
    meta_copy = meta.copy()
    np.random.shuffle(meta_copy['cell_type'].values)
    return meta_copy


def build_clusters(meta, counts, complex_to_protein_row_ids, skip_percent):
    CELL_TYPE = 'cell_type'
    meta[CELL_TYPE] = meta[CELL_TYPE].astype('category')
    cluster_names = meta[CELL_TYPE].cat.categories
    codes = meta[CELL_TYPE].cat.codes
    cluster_means = pd.DataFrame(_group_mean(codes.values, counts.values),
                                 index=counts.index, columns=cluster_names.to_list())
    if not skip_percent:
        cluster_pcts = pd.DataFrame(_group_mean(meta[CELL_TYPE].cat.codes.values, (counts > 0).astype(int).values),
                                    index=counts.index, columns=cluster_names.to_list())
    else:
        cluster_pcts = pd.DataFrame(index=counts.index, columns=cluster_names.to_list())
    if complex_to_protein_row_ids:
        cluster_means_x = cluster_means.values
        complex_cluster_means = pd.DataFrame(
            {complex_id: cluster_means_x[protein_row_ids].min(axis=0)
             for complex_id, protein_row_ids in complex_to_protein_row_ids.items()},
            index=cluster_means.columns).T
        cluster_means = pd.concat([cluster_means, complex_cluster_means])
        cluster_pcts_x = cluster_pcts.values
        if not skip_percent:
            complex_cluster_pcts = pd.DataFrame(
                {complex_id: cluster_pcts_x[protein_row_ids].min(axis=0)
                 for complex_id, protein_row_ids in complex_to_protein_row_ids.items()},
                index=cluster_pcts.columns).T
            cluster_pcts = pd.concat([cluster_pcts, complex_cluster_pcts])
    return {'names': cluster_names, 'means': cluster_means, 'percents': cluster_pcts}


def filter_counts_by_interactions(counts, interactions):
    multidata_genes_ids = pd.concat([interactions['multidata_1_id'],
                                     interactions['multidata_2_id']]).drop_duplicates().tolist()
    return counts.filter(multidata_genes_ids, axis=0)


def filter_empty_cluster_counts(counts):
    if counts.empty:
        return counts
    return counts[counts.apply(lambda row: row.sum() > 0, axis=1)]


def get_cluster_combinations(cluster_names):
    return np.array(np.meshgrid(cluster_names.values, cluster_names.values)).T.reshape(-1, 2)


def build_result_matrix(interactions, cluster_combinations, separator):
    columns = ['{}{}{}'.format(c[0], separator, c[1]) for c in cluster_combinations]
    return pd.DataFrame(index=interactions.index, columns=columns, dtype=float)


def mean_analysis(interactions, clusters, cluster_combinations, separator):
    cluster1_names = cluster_combinations[:, 0]
    cluster2_names = cluster_combinations[:, 1]
    gene1_ids = interactions['multidata_1_id'].values
    gene2_ids = interactions['multidata_2_id'].values
    x = clusters['means'].loc[gene1_ids, cluster1_names].values
    y = clusters['means'].loc[gene2_ids, cluster2_names].values
    return pd.DataFrame((x > 0) * (y > 0) * (x + y) / 2, index=interactions.index,
                        columns=(pd.Series(cluster1_names) + separator + pd.Series(cluster2_names)).values)


def percent_analysis(clusters, threshold, interactions, cluster_combinations, separator):
    cluster1_names = cluster_combinations[:, 0]
    cluster2_names = cluster_combinations[:, 1]
    gene1_ids = interactions['multidata_1_id'].values
    gene2_ids = interactions['multidata_2_id'].values
    x = clusters['percents'].loc[gene1_ids, cluster1_names].values
    y = clusters['percents'].loc[gene2_ids, cluster2_names].values
    return pd.DataFrame(((x > threshold) * (y > threshold)).astype(int), index=interactions.index,
                        columns=(pd.Series(cluster1_names) + separator + pd.Series(cluster2_names)).values)


def shuffled_greater_than_real(shuffled_mean_analysis, real_mean_analysis):
    return np.packbits(shuffled_mean_analysis.values > real_mean_analysis.values, axis=None)


def _statistical_analysis(cluster_combinations, counts, interactions, complex_to_protein_ids, separator,
                          real_mean_analysis, shuffled_meta):
    shuffled_clusters = build_clusters(shuffled_meta, counts, complex_to_protein_ids, skip_percent=True)
    shuffled_mean = mean_analysis(interactions, shuffled_clusters, cluster_combinations, separator)
    return shuffled_greater_than_real(shuffled_mean, real_mean_analysis)


def _statistical_chunk(cluster_combinations, counts, interactions, complex_to_protein_ids, separator,
                       real_mean_analysis, meta, rng_state, n_iterations):
    from threadpoolctl import threadpool_limits
    rng = np.random.RandomState()
    rng.set_state(rng_state)
    results = []
    with threadpool_limits(limits=1), warnings.catch_warnings():
        # Worker processes do not inherit the parent's warning filters; the
        # upstream Categorical-shuffle UserWarning is already raised in the parent.
        warnings.filterwarnings('ignore', message="you are shuffling a 'Categorical'", category=UserWarning)
        for _ in range(n_iterations):
            meta_copy = meta.copy()
            rng.shuffle(meta_copy['cell_type'].values)  # same draws as shuffle_meta on the global RNG
            results.append(_statistical_analysis(cluster_combinations, counts, interactions, complex_to_protein_ids,
                                                 separator, real_mean_analysis, meta_copy))
    return results


def shuffled_analysis(iterations, meta, counts, interactions, cluster_combinations, complex_to_protein_ids,
                      real_mean_analysis, threads, separator):
    """Permutation null; permutations follow the global NumPy RNG stream serially for any ``threads``."""
    if threads == 1:
        return [_statistical_analysis(cluster_combinations, counts, interactions, complex_to_protein_ids,
                                      separator, real_mean_analysis, shuffle_meta(meta))
                for _ in range(iterations)]
    from joblib import Parallel, delayed
    size = -(-iterations // threads)
    scratch = np.arange(len(meta))
    tasks = []
    for start in range(0, iterations, size):
        n_iterations = min(size, iterations - start)
        tasks.append((np.random.get_state(), n_iterations))
        for _ in range(n_iterations):
            # Advance the global stream exactly as n_iterations shuffles of len(meta) items would.
            np.random.shuffle(scratch)
    parts = Parallel(n_jobs=threads)(
        delayed(_statistical_chunk)(cluster_combinations, counts, interactions, complex_to_protein_ids,
                                    separator, real_mean_analysis, meta, state, n_iterations)
        for state, n_iterations in tasks)
    return [item for part in parts for item in part]


def build_percent_result(real_mean_analysis, real_percents_analysis, statistical_mean_analysis,
                         interactions, cluster_combinations, base_result, separator):
    percent_result = np.zeros(real_mean_analysis.shape)
    result_size = percent_result.size
    result_shape = percent_result.shape
    for statistical_mean in statistical_mean_analysis:
        percent_result += np.unpackbits(statistical_mean, axis=None)[:result_size].reshape(result_shape)
    percent_result /= len(statistical_mean_analysis)
    mask = (real_mean_analysis.values == 0) | (real_percents_analysis == 0)
    percent_result[mask] = 1
    return pd.DataFrame(percent_result, index=base_result.index, columns=base_result.columns)


def interacting_pair_build(interactions):
    def get_interactor_name(interaction, suffix):
        if interaction['is_complex{}'.format(suffix)]:
            return interaction['name{}'.format(suffix)]
        return interaction['gene_name{}'.format(suffix)]

    interacting_pair = interactions.apply(
        lambda interaction: '{}_{}'.format(get_interactor_name(interaction, '_1'),
                                           get_interactor_name(interaction, '_2')), axis=1)
    interacting_pair.rename('interacting_pair', inplace=True)
    return interacting_pair


def build_significant_means(real_mean_analysis, result_percent, min_significant_mean=None):
    significant_means = get_significant_means(real_mean_analysis, result_percent, min_significant_mean)
    significant_mean_rank = significant_means.count(axis=1)
    number_of_clusters = len(significant_means.columns)
    significant_mean_rank = significant_mean_rank.apply(lambda rank: rank / number_of_clusters)
    significant_mean_rank = significant_mean_rank.round(3)
    significant_mean_rank.name = 'rank'
    return significant_mean_rank, significant_means


def filter_interactions_by_counts(interactions, counts, complex_composition):
    multidatas = list(counts.index)
    if not complex_composition.empty:
        multidatas += complex_composition['complex_multidata_id'].to_list() + complex_composition[
            'protein_multidata_id'].to_list()
    multidatas = list(set(multidatas))

    def filter_interactions(interaction):
        return interaction['multidata_1_id'] in multidatas and interaction['multidata_2_id'] in multidatas

    return interactions[interactions.apply(filter_interactions, axis=1)]


def get_involved_complex_from_counts(counts, complex_composition):
    proteins_in_complexes = complex_composition['protein_multidata_id'].drop_duplicates().tolist()
    counts_filtered = counts[counts.apply(lambda count: count.name in proteins_in_complexes, axis=1)]
    complex_composition_filtered = get_involved_complex_composition_from_protein(counts_filtered, complex_composition)
    if complex_composition_filtered.empty:
        return complex_composition_filtered, pd.DataFrame(columns=counts.columns)
    available_complex_proteins = complex_composition_filtered['protein_multidata_id'].drop_duplicates().to_list()
    counts_filtered = counts_filtered[counts_filtered.apply(lambda count: count.name in available_complex_proteins,
                                                            axis=1)]
    return complex_composition_filtered, counts_filtered


def prefilters(interactions, counts, complexes, complex_compositions):
    counts_filtered = filter_empty_cluster_counts(counts)
    complex_composition_filtered, counts_complex = get_involved_complex_from_counts(counts_filtered,
                                                                                    complex_compositions)
    interactions_filtered = filter_interactions_by_counts(interactions, counts_filtered, complex_composition_filtered)
    counts_simple = filter_counts_by_interactions(counts_filtered, interactions_filtered)
    counts_filtered = pd.concat([counts_simple, counts_complex], sort=False)
    counts_filtered = counts_filtered[~counts_filtered.index.duplicated()]
    return interactions_filtered, counts_filtered, complex_composition_filtered


def add_multidata_and_means_to_counts(counts, genes, counts_data):
    cells_names = sorted(counts.columns)
    counts = counts.merge(genes[['id_multidata', 'ensembl', 'gene_name', 'hgnc_symbol']],
                          left_index=True, right_on=counts_data)
    counts_relations = counts[['id_multidata', 'ensembl', 'gene_name', 'hgnc_symbol']].copy()
    counts.set_index('id_multidata', inplace=True, drop=True)
    counts = counts[cells_names]
    if np.any(counts.dtypes.values != np.dtype('float32')):
        counts = counts.astype(np.float32)
    counts = counts.groupby(counts.index).mean()
    return counts, counts_relations


# --- results ----------------------------------------------------------------------

def _simple_complex_indicator(interaction, suffix):
    if interaction['is_complex{}'.format(suffix)]:
        return 'complex:{}'.format(interaction['name{}'.format(suffix)])
    return 'simple:{}'.format(interaction['name{}'.format(suffix)])


def deconvolute_interaction_component(interactions, suffix, counts_data):
    interactions = interactions[~interactions['is_complex{}'.format(suffix)]]
    deconvoluted_result = pd.DataFrame()
    deconvoluted_result['gene'] = interactions['{}{}'.format(counts_data, suffix)]
    deconvoluted_result[['multidata_id', 'protein_name', 'gene_name', 'name', 'is_complex', 'id_cp_interaction',
                         'receptor']] = interactions[
        ['multidata{}_id'.format(suffix), 'protein_name{}'.format(suffix), 'gene_name{}'.format(suffix),
         'name{}'.format(suffix), 'is_complex{}'.format(suffix), 'id_cp_interaction', 'receptor{}'.format(suffix)]]
    deconvoluted_result['complex_name'] = np.nan
    return deconvoluted_result


def deconvolute_complex_interaction_component(complex_compositions, genes_filtered, interactions, suffix,
                                              counts_data):
    return_properties = [counts_data, 'protein_name', 'gene_name', 'name', 'is_complex', 'id_cp_interaction',
                         'receptor', 'complex_name']
    if complex_compositions.empty:
        return pd.DataFrame(columns=return_properties)
    deconvoluted_result = pd.DataFrame()
    component = pd.DataFrame()
    component[counts_data] = interactions['{}{}'.format(counts_data, suffix)]
    component_columns = list(dict.fromkeys([counts_data, 'protein_name', 'gene_name', 'name', 'is_complex',
                                            'id_cp_interaction', 'id_multidata', 'receptor']))
    interactions_columns = list(dict.fromkeys(['{}{}'.format(counts_data, suffix), 'protein_name{}'.format(suffix),
                                               'gene_name{}'.format(suffix), 'name{}'.format(suffix),
                                               'is_complex{}'.format(suffix), 'id_cp_interaction',
                                               'multidata{}_id'.format(suffix), 'receptor{}'.format(suffix)]))
    component[component_columns] = interactions[interactions_columns]
    deconvolution_complex = pd.merge(complex_compositions, component, left_on='complex_multidata_id',
                                     right_on='id_multidata')
    deconvolution_complex = pd.merge(deconvolution_complex, genes_filtered, left_on='protein_multidata_id',
                                     right_on='protein_multidata_id', suffixes=['_complex', '_simple'])
    deconvoluted_result['gene'] = deconvolution_complex['{}_simple'.format(counts_data)]
    deconvoluted_result[['multidata_id', 'protein_name', 'gene_name', 'name', 'is_complex', 'id_cp_interaction',
                         'receptor', 'complex_name']] = deconvolution_complex[
        ['complex_multidata_id', 'protein_name_simple', 'gene_name_simple', 'name_simple', 'is_complex_complex',
         'id_cp_interaction', 'receptor_simple', 'name_complex']]
    return deconvoluted_result


def deconvoluted_complex_result_build(clusters_means, clusters_percents, interactions, complex_compositions,
                                      counts, genes, counts_data):
    genes_counts = list(counts.index)
    genes_filtered = genes[genes['id_multidata'].apply(lambda gene: gene in genes_counts)]
    parts = [deconvolute_complex_interaction_component(complex_compositions, genes_filtered, interactions, '_1',
                                                       counts_data),
             deconvolute_interaction_component(interactions, '_1', counts_data),
             deconvolute_complex_interaction_component(complex_compositions, genes_filtered, interactions, '_2',
                                                       counts_data),
             deconvolute_interaction_component(interactions, '_2', counts_data)]
    deconvoluted_result = pd.concat(parts, sort=False)
    deconvoluted_result.set_index('multidata_id', inplace=True, drop=True)
    deconvoluted_columns = ['gene_name', 'name', 'is_complex', 'protein_name', 'complex_name', 'id_cp_interaction',
                            'gene']
    deconvoluted_result = deconvoluted_result[deconvoluted_columns]
    deconvoluted_result.rename({'name': 'uniprot'}, axis=1, inplace=True)
    deconvoluted_result4pcts = deconvoluted_result.copy(deep=True)
    deconvoluted_result = pd.concat([deconvoluted_result, clusters_means.reindex(deconvoluted_result.index)],
                                    axis=1, join='inner', sort=False)
    deconvoluted_percents = pd.concat([deconvoluted_result4pcts,
                                       clusters_percents.reindex(deconvoluted_result4pcts.index)],
                                      axis=1, join='inner', sort=False)
    deconvoluted_result.drop_duplicates(inplace=True)
    deconvoluted_percents.drop_duplicates(inplace=True)
    return deconvoluted_result, deconvoluted_percents


def build_results(interactions, interactions_original, counts_relations, real_mean_analysis, result_percent,
                  clusters_means, clusters_percents, complex_compositions, counts, genes, result_precision,
                  pvalue, counts_data, separator):
    interactions = interactions_original.loc[interactions.index]
    interactions['interaction_index'] = interactions.index
    interactions = interactions.merge(counts_relations, how='left', left_on='multidata_1_id',
                                      right_on='id_multidata')
    interactions = interactions.drop('id_multidata', axis=1)
    interactions = interactions.merge(counts_relations, how='left', left_on='multidata_2_id',
                                      right_on='id_multidata', suffixes=('_1', '_2'))
    interactions.set_index('interaction_index', inplace=True, drop=True)
    interacting_pair = interacting_pair_build(interactions)
    interactions['partner_a'] = interactions.apply(lambda i: _simple_complex_indicator(i, '_1'), axis=1)
    interactions['partner_b'] = interactions.apply(lambda i: _simple_complex_indicator(i, '_2'), axis=1)
    significant_mean_rank, significant_means = build_significant_means(real_mean_analysis, result_percent, pvalue)
    significant_means = significant_means.round(result_precision)
    gene_columns = ['{}_{}'.format('gene_name', suffix) for suffix in ('1', '2')]
    gene_renames = {column: 'gene_{}'.format(suffix) for column, suffix in zip(gene_columns, ['a', 'b'])}
    interaction_columns = []
    if 'directionality' in interactions.columns:
        interaction_columns = ['directionality', 'classification']
    interactions_data_result = pd.DataFrame(
        interactions[['id_cp_interaction', 'partner_a', 'partner_b', 'receptor_1', 'receptor_2', *gene_columns,
                      'annotation_strategy'] + interaction_columns].copy())
    interactions_data_result = pd.concat([interacting_pair, interactions_data_result], axis=1, sort=False)
    interactions_data_result['secreted'] = (interactions['secreted_1'] | interactions['secreted_2'])
    interactions_data_result['is_integrin'] = (interactions['integrin_1'] | interactions['integrin_2'])
    interactions_data_result.rename(columns={**gene_renames, 'receptor_1': 'receptor_a', 'receptor_2': 'receptor_b'},
                                    inplace=True)
    interactions_data_result.drop_duplicates(inplace=True)
    means_columns = ['id_cp_interaction', 'interacting_pair', 'partner_a', 'partner_b', 'gene_a', 'gene_b',
                     'secreted', 'receptor_a', 'receptor_b', 'annotation_strategy', 'is_integrin'] + interaction_columns
    interactions_data_result = interactions_data_result[means_columns]
    real_mean_analysis = real_mean_analysis.round(result_precision)
    significant_means = significant_means.round(result_precision)
    for key, cluster_means in clusters_means.items():
        clusters_means[key] = cluster_means.round(result_precision)
    for key, cluster_percents in clusters_percents.items():
        clusters_percents[key] = cluster_percents.round(result_precision)
    pvalues_result = pd.concat([interactions_data_result, result_percent], axis=1, join='inner', sort=False)
    means_result = pd.concat([interactions_data_result, real_mean_analysis], axis=1, join='inner', sort=False)
    significant_means_result = pd.concat([interactions_data_result, significant_mean_rank, significant_means],
                                         axis=1, join='inner', sort=False)
    deconvoluted_result, deconvoluted_percents = deconvoluted_complex_result_build(
        clusters_means, clusters_percents, interactions, complex_compositions, counts, genes, counts_data)
    # CellSign without an active-TF table: upstream returns the DataFrame class as sentinel.
    return {'deconvoluted': deconvoluted_result,
            'deconvoluted_percents': deconvoluted_percents,
            'means': means_result,
            'pvalues': pvalues_result,
            'significant_means': significant_means_result,
            'CellSign_active_interactions': pd.DataFrame,
            'CellSign_active_interactions_deconvoluted': pd.DataFrame}


# --- entry point ------------------------------------------------------------------

def call(*, cpdb_file_path, meta, counts, counts_data, iterations=1000, threshold=0.1, threads=1,
         debug_seed=-1, result_precision=3, pvalue=0.05, separator='|'):
    """CellPhoneDB statistical_analysis on in-memory inputs (no subsampling/scoring/files).

    ``meta`` is a DataFrame indexed by cell with a ``cell_type`` column;
    ``counts`` is an AnnData (cells x genes). Returns the upstream result dict.
    """
    interactions, genes, complex_composition, complex_expanded, _, _ = get_interactions_genes_complex(cpdb_file_path)
    meta = meta[['cell_type']].copy()
    meta.index.name = 'cell'
    counts = counts_preprocessor(counts.to_df().T, meta)
    counts, counts_relations = add_multidata_and_means_to_counts(counts, genes, counts_data)
    if counts.empty:
        raise ValueError('All counts were filtered: no gene matched the CellPhoneDB database. Are you using human data?')
    LOGGER.info('[Cluster Statistical Analysis] Threshold:%s Iterations:%s Debug-seed:%s Threads:%s Precision:%s',
                threshold, iterations, debug_seed, threads, result_precision)
    if debug_seed >= 0:
        np.random.seed(debug_seed)
    meta = meta.copy()
    interactions_reduced = interactions[['multidata_1_id', 'multidata_2_id']].drop_duplicates()
    interactions_filtered, counts_filtered, complex_composition_filtered = prefilters(
        interactions_reduced, counts, complex_expanded, complex_composition)
    if interactions_filtered.empty:
        raise ValueError('No CellphoneDB interactions found in this input.')
    meta = meta.loc[counts.columns]
    meta['cell_type'] = meta['cell_type'].apply(str)
    complex_to_protein_row_ids = map_complex_to_protein_row_ids(complex_composition_filtered, counts_filtered)
    clusters = build_clusters(meta, counts_filtered, complex_to_protein_row_ids, skip_percent=False)
    cluster_combinations = get_cluster_combinations(clusters['names'])
    base_result = build_result_matrix(interactions_filtered, cluster_combinations, separator)
    real_mean_analysis = mean_analysis(interactions_filtered, clusters, cluster_combinations, separator)
    real_percents_analysis = percent_analysis(clusters, threshold, interactions_filtered, cluster_combinations,
                                              separator)
    statistical_mean_analysis = shuffled_analysis(iterations, meta, counts_filtered, interactions_filtered,
                                                  cluster_combinations, complex_to_protein_row_ids,
                                                  real_mean_analysis, threads, separator)
    result_percent = build_percent_result(real_mean_analysis, real_percents_analysis, statistical_mean_analysis,
                                          interactions_filtered, cluster_combinations, base_result, separator)
    analysis_result = build_results(interactions_filtered, interactions, counts_relations, real_mean_analysis,
                                    result_percent, clusters['means'], clusters['percents'],
                                    complex_composition_filtered, counts, genes, result_precision, pvalue,
                                    counts_data, separator)
    significant_means = analysis_result['significant_means']
    max_rank = significant_means['rank'].max()
    significant_means['rank'] = significant_means['rank'].apply(lambda rank: rank if rank != 0 else (1 + max_rank))
    significant_means.sort_values('rank', inplace=True)
    return analysis_result
