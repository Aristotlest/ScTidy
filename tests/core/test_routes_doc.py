"""docs/ROUTES.md names real calls, and the route parameters default to the Seurat route."""
import inspect
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TEXT = (ROOT / 'docs/ROUTES.md').read_text()
PUBLIC = {name for module in json.loads((ROOT / 'docs/api_manifest.json').read_text()).values()
          for name in module.get('public', {})}


def test_every_named_call_exists():
    names = set(re.findall(r'`([a-z][a-z0-9]*(?:_[a-z0-9]+)+)`', TEXT))
    calls = {n for n in names if n.split('_')[0] in {'load', 'remove', 'run', 'normalize', 'select',
                                                    'scale', 'build', 'find', 'methods', 'spatial',
                                                    'summarize', 'prepare', 'plot', 'read'}}
    assert len(calls) > 30
    assert sorted(calls - PUBLIC) == []


def test_route_only_calls_carry_the_route_name_and_are_listed():
    route_only = {n for n in PUBLIC if re.match(r'run_(seurat|scanpy)_', n)}
    assert route_only and all(f'`{n}`' in TEXT for n in route_only)
    section = TEXT.split('## Calls on one route only')[1].split('##')[0]
    for route in ('seurat', 'scanpy'):
        row = next(line for line in section.splitlines() if line.lower().startswith(f'| {route} |'))
        assert all(f'run_{route}_' in n for n in re.findall(r'`([a-z_]+)`', row))


@pytest.mark.parametrize('module, function', [
    ('pp.scanpy_workflow', 'normalize_log1p'),
    ('pp.scanpy_workflow', 'select_highly_variable'),
    ('pp.scanpy_workflow', 'scale_data'),
    ('workflows.samples_workflow', 'run_samples_integration'),
    ('pp.dimensionality', 'build_neighbors'),
    ('clustering.graph_clusters', 'find_clusters'),
    ('annotation.markers', 'find_all_markers'),
    ('workflows.samples_workflow', 'run_samples_clustering'),
    ('clustering.subcluster', 'find_subclusters'),
    ('pp.dimensionality', 'run_pca'),
])
def test_route_parameters_follow_the_workflow(module, function):
    # route=None resolves from the object's workflow (sctidy.core._workflow); 'sctidy' takes the Seurat route.
    import importlib
    from sctidy.core import _workflow
    from sctidy.core.tidy_dict import sctidy_dict
    from sctidy.core.tidy_object import sctidy_object
    assert function in _workflow.ROUTED
    assert _workflow.WORKFLOWS[_workflow.DEFAULT_WORKFLOW]['route'] == 'seurat'
    for target in (getattr(importlib.import_module(f'sctidy.{module}'), function),
                   getattr(sctidy_object, function, None), getattr(sctidy_dict, function, None)):
        if target is None:
            continue
        parameters = inspect.signature(target).parameters
        assert parameters['route'].default is None, target
        assert 'flavor' not in parameters and 'method' not in parameters, target
