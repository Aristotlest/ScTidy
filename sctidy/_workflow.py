"""Workflow profiles: route defaults chosen once per object (private).

A profile is stored in ``uns['sctidy']['defaults']['workflow']`` by
``sc_workflow.set_workflow``; routed functions resolve their route arguments that
were left ``None`` from it. An argument passed explicitly always wins; an object
without a profile uses ``'sctidy'``.

* ``'sctidy'``: Seurat route; ``find_clusters`` runs Seurat Leiden on the weighted
  SNN graph (``cluster_method='leiden'``, ``leiden_method='igraph'``).
* ``'seurat_default'``: Seurat route with Seurat's own defaults (Louvain,
  algorithm 1; Leiden, if requested, with ``leiden_method='leidenbase'``).
* ``'scanpy_default'``: Scanpy route (``flavor='scanpy'``, ``method='scanpy'``;
  clustering with igraph Leiden).

The resolved values and the profile name are written to the call's history
``defaults`` (``history._record`` calls :func:`recorded`), so Methods text
states what ran.
"""
from collections.abc import Mapping

WORKFLOWS = {
    'sctidy': dict(route='seurat', cluster_method='leiden', leiden_method='igraph'),
    'seurat_default': dict(route='seurat', cluster_method='louvain', leiden_method='leidenbase'),
    'scanpy_default': dict(route='scanpy', cluster_method='leiden', leiden_method=None),
}
DEFAULT_WORKFLOW = 'sctidy'

#: Routed function -> its route parameter ('flavor' for preprocessing, 'method' otherwise).
ROUTE_PARAMETER = {
    'normalize_log1p': 'flavor', 'select_highly_variable': 'flavor', 'scale_data': 'flavor',
    'build_neighbors': 'method', 'find_clusters': 'method', 'find_all_markers': 'method',
    'run_samples_clustering': 'method',
}
#: Functions whose Seurat-route clustering defaults come from the profile.
CLUSTERING = ('find_clusters', 'run_samples_clustering')


def _adata(data):
    adata = getattr(data, 'adata', data)
    return adata if hasattr(adata, 'uns') else None


def check_workflow(workflow):
    if not isinstance(workflow, str) or workflow not in WORKFLOWS:
        raise ValueError(f'workflow must be one of {list(WORKFLOWS)}, not {workflow!r}')
    return workflow


def stored_workflow(data):
    """Profile stored on ``data`` (AnnData or sctidy_object), or None."""
    adata = _adata(data)
    if adata is None:
        return None
    root = adata.uns.get('sctidy')
    defaults = root.get('defaults') if isinstance(root, Mapping) else None
    value = defaults.get('workflow') if isinstance(defaults, Mapping) else None
    return None if value is None else check_workflow(value)


def workflow_of(data):
    """Active profile of ``data``: the stored one, else ``'sctidy'``."""
    stored = stored_workflow(data)
    return DEFAULT_WORKFLOW if stored is None else stored


def route(data, value):
    """Route argument: ``value`` if given (the caller validates it), else the profile's route."""
    return WORKFLOWS[workflow_of(data)]['route'] if value is None else value


def seurat_clustering(data, cluster_method, leiden_method):
    """(cluster_method, leiden_method) of the Seurat route for ``data``'s profile.

    A Scanpy profile running the Seurat route (route passed explicitly) uses the
    ``'sctidy'`` profile's choice. ``leiden_method`` stays None unless the method
    is Leiden.
    """
    profile = WORKFLOWS[workflow_of(data)]
    if profile['route'] != 'seurat':
        profile = WORKFLOWS[DEFAULT_WORKFLOW]
    cluster_method = profile['cluster_method'] if cluster_method is None else cluster_method
    if cluster_method == 'leiden' and leiden_method is None:
        leiden_method = profile['leiden_method']
    return cluster_method, leiden_method


def recorded(function, data, arguments):
    """History defaults filled by the profile for a call of ``function`` (name without facade).

    ``arguments`` are the bound call arguments. Returns ``{}`` when the call
    passed every route argument itself, else the resolved values plus
    ``workflow``.
    """
    function = function.removeprefix('sctidy_object.')
    parameter = ROUTE_PARAMETER.get(function)
    if parameter is None:
        return {}
    try:
        workflow = workflow_of(data)
    except ValueError:
        return {}
    filled = {}
    value = arguments.get(parameter)
    resolved = WORKFLOWS[workflow]['route'] if value is None else value
    if value is None:
        filled[parameter] = resolved
    if function in CLUSTERING and resolved == 'seurat':
        given_method, given_leiden = arguments.get('cluster_method'), arguments.get('leiden_method')
        cluster_method, leiden_method = seurat_clustering(data, given_method, given_leiden)
        if given_method is None:
            filled['cluster_method'] = cluster_method
        if given_leiden is None and leiden_method is not None:
            filled['leiden_method'] = leiden_method
    if function == 'select_highly_variable' and arguments.get('batch_combine') is None \
            and arguments.get('batch_column') is not None:
        filled['batch_combine'] = resolved
    return {**filled, 'workflow': workflow} if filled else {}
