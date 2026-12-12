"""Import direction between the five scTidy layers (static AST check, no imports executed).

Layers, lowest first: ``core`` (types, tables, IO, shared R numerics) -> ``analysis`` and
``plotting`` (platform-independent statistics and figures; plotting may use analysis) ->
``sc`` (single cell) -> ``spatial``. A module may import only from its own or a lower layer.
Modules not listed below are ``sc``. Function-level (lazy) imports follow the same rule except
for the entries of ``ALLOWED_UPWARD``: methods of the shared ``sctidy_object``/``sctidy_dict``
object and the unified read/FASTQ entry points, which dispatch to higher layers on demand.
Imports under ``if TYPE_CHECKING:`` never run and are not counted.
See docs/MODULE_LAYERS.md.
"""
import ast
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / 'sctidy'

CORE = set('''
    __init__ _api_utils _boundary _h5ad_io _species _threads _numba_sum _pandas_methods _tidy_frame
    tidy_table verbs sc_tidy_object sc_tidy_dict single_cell object_display session_io history
    _methods_registry column_names pipeline pipeline_interactive _icu_han_order _vendor_env
    fastq_resources _r_stats _r_random _r_hclust _r_kmeans _r_nlminb _smooth_spline _mt19937_64
    _qvalue _rds_reader r_object_bridge object_io gene_annotation_db gene_positions _sex_genes_data
    _mgi_homology feature_statistics _checks _adata_utils _facets plot_data records _workflow function_params
    _native _typing
'''.split())
ANALYSIS = set('''
    bulk_deseq2 bulk_limma _deseq2_dispersion _deseq2_size_factors differential_expression
    pseudobulk_design fgsea_gsea _fgsea_core preranked_gsea gsva_analysis overrepresentation
    _ora_data _ora_go _ora_stats _glmnet_binomial _glmnet_irls _kernel_pls timecourse_analysis
    emt_scoring sample_analysis _glmgampoi_overdisp _glmgampoi_122 _sct_glmgampoi_design
    _sct_glmgampoi_model _sct_glmgampoi_pipeline _sct_glmgampoi_shrinkage _sct_kernels
    _sct_sampling
'''.split())
PLOTTING = set('''
    visualization _rplot_scales _plotnine_compat gsea_plotting timecourse_plotting
    gene_score_correlation_plotting expression_violin
'''.split())
SPATIAL = set('''
    spatial_analysis spatial_banksy spatial_deconvolution spatial_fastq spatial_io
    spatial_neighborhood_statistics spatial_niche spatial_sct spatial_variable_features
    sc_spatial_plotting
'''.split())

RANK = {'core': 0, 'analysis': 1, 'plotting': 1, 'sc': 2, 'spatial': 3}

# (importer, imported-or-'*') pairs allowed to point upward, lazily only.
ALLOWED_UPWARD = {
    ('sc_tidy_object', '*'),        # methods of the object shared by single cell and spatial
    ('sc_tidy_dict', '*'),          # methods of the {sample_id: object} dict
    ('object_io', 'sc_qc'),         # load_samples(add_qc_metrics=True)
    ('object_io', 'spatial_io'),    # read_sc_object dispatch to the spatial readers
    ('fastq_workflow', 'spatial_fastq'),   # unified FASTQ entry point
    ('fastq_workflow', 'spatial_io'),
}


def layer(module):
    for name, members in (('core', CORE), ('analysis', ANALYSIS), ('plotting', PLOTTING),
                          ('spatial', SPATIAL)):
        if module in members:
            return name
    return 'sc'


def _imports(path, modules):
    """{(imported module, lazy)} of one file; lazy = inside a function body."""
    found = set()

    def walk(node, lazy):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.If) and getattr(child.test, 'id', None) == 'TYPE_CHECKING':
                continue                     # read by type checkers only, never executed
            inner = lazy or isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))
            if isinstance(child, ast.ImportFrom) and child.level == 0 and child.module:
                parts = child.module.split('.')
                if parts[0] == 'sctidy':
                    if len(parts) > 1:
                        found.add((parts[1], lazy))
                    else:
                        found.update((a.name, lazy) for a in child.names if a.name in modules)
            elif isinstance(child, ast.Import):
                for a in child.names:
                    parts = a.name.split('.')
                    if parts[0] == 'sctidy' and len(parts) > 1:
                        found.add((parts[1], lazy))
            walk(child, inner)

    walk(ast.parse(path.read_text()), False)
    return found


def _edges():
    modules = {p.stem for p in PACKAGE.glob('*.py')}
    for path in sorted(PACKAGE.glob('*.py')):
        for target, lazy in _imports(path, modules):
            if target in modules and target != path.stem:
                yield path.stem, target, lazy


def _upward(a, b):
    la, lb = layer(a), layer(b)
    if RANK[lb] > RANK[la]:
        return True
    # analysis and plotting share a rank: plotting may use analysis, not the reverse.
    return la == 'analysis' and lb == 'plotting'


def test_layer_lists_name_existing_modules_once():
    modules = {p.stem for p in PACKAGE.glob('*.py')}
    lists = [CORE, ANALYSIS, PLOTTING, SPATIAL]
    assert not set().union(*lists) - modules, set().union(*lists) - modules
    assert sum(map(len, lists)) == len(set().union(*lists))


def test_no_top_level_import_points_to_a_higher_layer():
    bad = sorted(f'{a} ({layer(a)}) -> {b} ({layer(b)})'
                 for a, b, lazy in _edges() if not lazy and _upward(a, b))
    assert not bad, 'top-level imports into a higher layer:\n' + '\n'.join(bad)


def test_lazy_upward_imports_are_only_the_registered_dispatchers():
    bad = sorted(f'{a} ({layer(a)}) -> {b} ({layer(b)})'
                 for a, b, lazy in _edges()
                 if lazy and _upward(a, b)
                 and (a, b) not in ALLOWED_UPWARD and (a, '*') not in ALLOWED_UPWARD)
    assert not bad, ('function-level imports into a higher layer (move the helper down, or '
                     'register a dispatcher in ALLOWED_UPWARD):\n' + '\n'.join(bad))


def test_allowed_upward_entries_are_still_needed():
    used = {(a, b) for a, b, lazy in _edges() if lazy and _upward(a, b)}
    stale = sorted(e for e in ALLOWED_UPWARD
                   if e[1] != '*' and e not in used)
    assert not stale, f'remove stale ALLOWED_UPWARD entries: {stale}'


def test_no_top_level_import_cycles():
    graph = {}
    for a, b, lazy in _edges():
        if not lazy:
            graph.setdefault(a, set()).add(b)
    state, cycles = {}, []

    def visit(node, stack):
        state[node] = 1
        stack.append(node)
        for nxt in sorted(graph.get(node, ())):
            if state.get(nxt) == 1:
                cycles.append(stack[stack.index(nxt):] + [nxt])
            elif nxt not in state:
                visit(nxt, stack)
        stack.pop()
        state[node] = 2

    for node in sorted(graph):
        if node not in state:
            visit(node, [])
    assert not cycles, cycles[:5]
