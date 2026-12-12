"""The flat module paths of scTidy <= 0.5.3 keep working after the move into subpackages.

``import sctidy.verbs`` / ``from sctidy import verbs`` give an alias module (FutureWarning) whose
attributes are the objects of the subpackage modules (``sctidy._utils.former_paths``); dotted
``params`` names and session files resolve through the same tables.
"""
import importlib
import sys
import warnings

import pytest

import sctidy
from sctidy._utils.former_paths import MODULES, NAMES


def _forget(name):
    # A fresh import, so that the FutureWarning is raised in this test.
    sys.modules.pop(name, None)
    vars(sctidy).pop(name.rpartition('.')[2], None)


def test_former_module_import_warns_and_gives_the_moved_objects():
    from sctidy.core import verbs, history
    _forget('sctidy.verbs')
    with pytest.warns(FutureWarning, match='sctidy.verbs is the scTidy 0.5.3 module path; '
                                           'import sctidy.core.verbs'):
        import sctidy.verbs as former
    assert former.filter is verbs.filter
    _forget('sctidy.history')
    with pytest.warns(FutureWarning, match='sctidy.core.history'):
        from sctidy import history as former_history
    assert former_history.methods_text is history.methods_text
    _forget('sctidy.pipeline_interactive')
    with pytest.warns(FutureWarning):
        from sctidy.pipeline_interactive import enable_pipeline      # 0.5.3 README
    from sctidy.core.pipeline_interactive import enable_pipeline as current
    assert enable_pipeline is current


def test_names_that_moved_to_another_module_resolve_through_the_former_module():
    from sctidy.clustering.snn_clusters import _resolutions, _find_snn_clusters
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', FutureWarning)
        former = importlib.import_module('sctidy.sc_snn_clustering')
    assert former._resolutions is _resolutions
    assert former._find_snn_clusters is _find_snn_clusters


def test_unknown_former_attributes_and_modules_still_fail():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', FutureWarning)
        former = importlib.import_module('sctidy.verbs')
    with pytest.raises(AttributeError, match="module 'sctidy.verbs' has no attribute 'no_such'"):
        former.no_such
    assert not hasattr(former, '__path__')            # not a package: no submodules below it
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module('sctidy.no_such_module')


def test_every_former_module_and_moved_name_resolves():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', FutureWarning)
        for former in MODULES:
            assert importlib.import_module(former).__name__ == former
        unresolved = [key for key in NAMES
                      if not hasattr(importlib.import_module(key.split(':')[0]), key.split(':')[1])]
    assert unresolved == []


def test_params_accepts_former_dotted_names():
    from sctidy.pp.dimensionality import run_pca
    table = sctidy.params('dimensionality.run_pca')
    assert table.equals(sctidy.params(run_pca))
    assert list(sctidy.params('sc_snn_clustering._find_snn_clusters')['parameter'])
