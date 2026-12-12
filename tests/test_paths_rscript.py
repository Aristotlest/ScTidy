"""The reference Rscript has no fallback: unconfigured oracles skip."""
import subprocess

import pytest

from tests import _paths


@pytest.fixture
def unconfigured(monkeypatch):
    monkeypatch.delenv('SCTIDY_RSCRIPT', raising=False)
    monkeypatch.delenv('SCTIDY_SKIP_R_ORACLES', raising=False)
    monkeypatch.setattr(_paths, '_LOCAL', {})


def test_unconfigured_rscript_resolves_to_named_missing_path(unconfigured):
    resolved = _paths._rscript()
    assert resolved == _paths.MISSING_RSCRIPT
    assert 'SCTIDY_RSCRIPT-not-configured' in resolved


def test_unconfigured_rscript_is_skipped_by_the_conftest_guard(unconfigured):
    with pytest.raises(pytest.skip.Exception, match='SCTIDY_RSCRIPT-not-configured'):
        subprocess.run([_paths._rscript(), '--vanilla', '-e', '1'], capture_output=True)


def test_configured_rscript_is_used_as_given(unconfigured, monkeypatch, tmp_path):
    missing = str(tmp_path / 'r46' / 'bin' / 'Rscript')
    monkeypatch.setattr(_paths, '_LOCAL', {'rscript': missing})
    assert _paths._rscript() == missing
    with pytest.raises(pytest.skip.Exception, match='not found'):
        subprocess.run([missing, '--vanilla', '-e', '1'], capture_output=True)
    monkeypatch.setenv('SCTIDY_RSCRIPT', '/opt/r46/bin/Rscript')
    assert _paths._rscript() == '/opt/r46/bin/Rscript'
