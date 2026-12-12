"""Every test file is either run in CI or excluded with a stated reason (tests/ci_selection.py)."""
from pathlib import Path

from tests.ci_selection import CI_EXCLUDED, CI_TEST_FILES, NETWORK, OPTIONAL_BACKEND, R_ONLY, SLOW

ROOT = Path(__file__).resolve().parents[1]


def test_every_test_file_is_selected_or_excluded_with_reason():
    files = {p.relative_to(ROOT).as_posix() for p in (ROOT / 'tests').rglob('test_*.py')}
    selected, excluded = set(CI_TEST_FILES), set(CI_EXCLUDED)
    assert len(selected) == len(CI_TEST_FILES), 'duplicate entries in CI_TEST_FILES'
    assert not selected & excluded, sorted(selected & excluded)
    assert not files - selected - excluded, ('add to CI_TEST_FILES or CI_EXCLUDED', sorted(files - selected - excluded))
    assert not (selected | excluded) - files, ('listed but missing', sorted((selected | excluded) - files))
    assert set(CI_EXCLUDED.values()) <= {R_ONLY, NETWORK, SLOW, OPTIONAL_BACKEND}
