"""separate / unite on DataFrames and objects: tidyr oracles plus dtype,
placement, missing-value and error rules."""
import json
import subprocess

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from tests import _paths
from sctidy.core import verbs as tv
from sctidy.core.tidy_object import sctidy_object


def labels():
    return pd.DataFrame({'id': ['s1_ctrl_r1', 's2_stim_r2', None, 's3_ctrl', 's4_stim_r1_x'],
                         'n': [1, 2, 3, 4, 5]}, index=[f'c{i}' for i in range(5)])


def parts():
    return pd.DataFrame({'sample': ['s1', 's2', None, 's4'], 'ct': ['T', None, 'B', 'NK'],
                         'n': [1, 2, 3, 4]})


R_CODE = r'''
suppressMessages({library(tidyr)})
d <- data.frame(id = c("s1_ctrl_r1", "s2_stim_r2", NA, "s3_ctrl", "s4_stim_r1_x"), n = 1:5,
                stringsAsFactors = FALSE)
p <- data.frame(sample = c("s1", "s2", NA, "s4"), ct = c("T", NA, "B", "NK"), n = 1:4,
                stringsAsFactors = FALSE)
out <- list(
  drop = as.data.frame(separate_wider_delim(d, id, "_", names = c("sample", "cond", "rep"),
                                            too_few = "align_start", too_many = "drop")),
  merge = as.data.frame(separate_wider_delim(d, id, "_", names = c("sample", "rest"),
                                             too_many = "merge", too_few = "align_start")),
  skip = as.data.frame(separate_wider_delim(d, id, "_", names = c("sample", NA, "rep"),
                                            too_few = "align_start", too_many = "drop")),
  keep = as.data.frame(separate_wider_delim(d, id, "_", names = c("sample", "rest"),
                                            too_many = "merge", too_few = "align_start",
                                            cols_remove = FALSE)),
  unite_skip = as.data.frame(unite(p, "key", sample, ct, sep = "-", na.rm = TRUE)),
  unite_keep = as.data.frame(unite(p[c(1, 4), ], "key", ct, sample, remove = FALSE)))
cat(jsonlite::toJSON(out, dataframe = "columns", na = "null", digits = NA))
'''


@pytest.fixture(scope='module')
def r_oracle():
    # Reference R environment (R 4.6.2: tidyr 1.3.2, jsonlite 2.0.0).
    proc = subprocess.run([_paths.RSCRIPT, '--vanilla', '-e', R_CODE],
                          capture_output=True, text=True, timeout=300, env=_paths.r_env())
    if proc.returncode:
        pytest.skip(f'tidyr/jsonlite unavailable: {proc.stderr.strip()[-300:]}')
    return json.loads(proc.stdout)


def _values(series):
    values = series.astype(object).where(series.notna(), None).tolist()
    return [int(v) if isinstance(v, np.integer) else v for v in values]


def _assert_frame(result, expected):
    assert list(result.columns) == list(expected)
    for column in result.columns:
        assert _values(result[column]) == expected[column], column


# --------------------------------------------------------------------------- #
# tidyr oracles
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize('key,into,kwargs', [
    ('drop', ['sample', 'cond', 'rep'], dict(too_few='align_start', too_many='drop')),
    ('merge', ['sample', 'rest'], dict(too_few='align_start', too_many='merge')),
    ('skip', ['sample', None, 'rep'], dict(too_few='align_start', too_many='drop')),
    ('keep', ['sample', 'rest'], dict(too_few='align_start', too_many='merge', remove=False)),
])
def test_separate_matches_tidyr(r_oracle, key, into, kwargs):
    result = tv.separate(labels(), 'id', into, **kwargs)
    expected = dict(r_oracle[key])
    if key == 'keep':     # tidyr appends the kept column after the new ones; scTidy keeps it first
        expected = {'id': expected.pop('id'), **expected}
    _assert_frame(result, expected)
    assert result.index.equals(labels().index)


def test_unite_matches_tidyr(r_oracle):
    _assert_frame(tv.unite(parts(), 'key', 'sample', 'ct', sep='-', skip_na=True), r_oracle['unite_skip'])
    complete = parts().iloc[[0, 3]]
    _assert_frame(tv.unite(complete, 'key', 'ct', 'sample', remove=False), r_oracle['unite_keep'])


# --------------------------------------------------------------------------- #
# separate rules
# --------------------------------------------------------------------------- #
def test_separate_errors_by_default():
    with pytest.raises(ValueError, match="more than 3 pieces.*too_many='drop'"):
        tv.separate(labels(), 'id', ['sample', 'cond', 'rep'])
    with pytest.raises(ValueError, match="fewer than 3 pieces.*too_few='align_start'"):
        tv.separate(labels().iloc[:4], 'id', ['sample', 'cond', 'rep'])
    ok = tv.separate(labels().iloc[:3], 'id', ['sample', 'cond', 'rep'])
    assert _values(ok['rep']) == ['r1', 'r2', None]


def test_separate_categorical_levels_follow_original_order():
    d = labels().iloc[:3].assign(id=pd.Categorical(labels().id.iloc[:3],
                                                   categories=['s2_stim_r2', 's1_ctrl_r1', 'bad']))
    result = tv.separate(d, 'id', ['sample', 'cond', 'rep'])     # unused level 'bad' is not split
    assert list(result['sample'].cat.categories) == ['s2', 's1']
    assert list(result['cond'].cat.categories) == ['stim', 'ctrl']
    assert _values(result['sample']) == ['s1', 's2', None]
    assert result['sample'].dtype != object and result['n'].dtype == np.int64


def test_separate_placement_names_and_input_checks():
    d = labels().iloc[:3][['n', 'id']]
    assert list(tv.separate(d, 'id', ['a', 'b', 'c']).columns) == ['n', 'a', 'b', 'c']
    assert list(tv.separate(d, 'id', ['a', 'b', 'c'], remove=False).columns) == ['n', 'id', 'a', 'b', 'c']
    assert list(tv.separate(d, 'id', ['id', 'b', 'c']).columns) == ['n', 'id', 'b', 'c']
    with pytest.raises(ValueError, match='already columns'):
        tv.separate(d, 'id', ['n', 'b', 'c'])
    with pytest.raises(ValueError, match='distinct'):
        tv.separate(d, 'id', ['a', 'a', 'c'])
    with pytest.raises(TypeError, match='text column'):
        tv.separate(d, 'n', ['a', 'b'])
    with pytest.raises(TypeError, match='list of new column names'):
        tv.separate(d, 'id', 'a')
    with pytest.raises(TypeError, match='literally'):
        tv.separate(d, 'id', ['a', 'b', 'c'], sep='')
    with pytest.raises(ValueError, match='too_many must be'):
        tv.separate(d, 'id', ['a', 'b', 'c'], too_many='extra')
    with pytest.raises(KeyError, match="did you mean 'id'"):
        tv.separate(d, 'ID', ['a', 'b', 'c'])
    # the separator is literal, not a regular expression
    dotted = pd.DataFrame({'gene': ['ENSG1.5', 'ENSG2.1']})
    assert _values(tv.separate(dotted, 'gene', ['id', 'version'], sep='.')['version']) == ['5', '1']


# --------------------------------------------------------------------------- #
# unite rules
# --------------------------------------------------------------------------- #
def test_unite_missing_values_text_and_placement():
    p = parts()
    result = tv.unite(p, 'key', 'ct', 'sample')
    assert list(result.columns) == ['key', 'n']                 # at the leftmost joined column
    assert _values(result['key']) == ['T_s1', None, None, 'NK_s4']   # NA stays NA (tidyr: "NA")
    assert _values(tv.unite(p, 'key', 'sample', 'n', sep='')['key']) == ['s11', 's22', None, 's44']
    assert list(tv.unite(p, 'sample', 'sample', 'ct').columns) == ['sample', 'n']
    selected = tv.unite(p, 'key', tv.col_starts_with('s'), 'ct', remove=False)
    assert list(selected.columns) == ['key', 'sample', 'ct', 'n']
    with pytest.raises(ValueError, match='already exists'):
        tv.unite(p, 'n', 'sample', 'ct')
    with pytest.raises(ValueError, match='already exists'):
        tv.unite(p, 'sample', 'sample', 'ct', remove=False)
    with pytest.raises(TypeError, match='at least one column'):
        tv.unite(p, 'key')
    with pytest.raises(TypeError, match='skip_na must be bool'):
        tv.unite(p, 'key', 'sample', skip_na='yes')


# --------------------------------------------------------------------------- #
# objects
# --------------------------------------------------------------------------- #
@pytest.fixture
def obj():
    obs = pd.DataFrame({'sample': ['s1', 's2', 's1'], 'cond': ['ctrl', 'stim', 'ctrl'],
                        'celltype': pd.Categorical(['T', 'B', 'T'])}, index=['c1', 'c2', 'c3'])
    return sctidy_object(ad.AnnData(np.ones((3, 2)), obs=obs)).set_idents('celltype')


def test_object_unite_then_separate(obj):
    united = obj.unite('group', 'sample', 'cond')
    assert list(united.meta.columns) == ['group', 'celltype']
    assert united.meta['group'].tolist() == ['s1_ctrl', 's2_stim', 's1_ctrl']
    assert np.shares_memory(united._adata.X, obj._adata.X) and list(obj.meta.columns) == ['sample', 'cond', 'celltype']
    back = tv.separate(united, 'group', ['sample', 'cond'])
    assert back.meta[['sample', 'cond']].equals(obj.meta[['sample', 'cond']])
    same = obj.unite('group', 'sample', 'cond', remove=False, inplace=True)
    assert same is obj and 'group' in obj.meta


def test_object_refuses_dropping_idents(obj):
    with pytest.raises(ValueError, match='idents'):
        obj.unite('group', 'sample', 'celltype')
    kept = obj.unite('group', 'sample', 'celltype', remove=False)
    assert kept.meta['group'].tolist() == ['s1_T', 's2_B', 's1_T']
