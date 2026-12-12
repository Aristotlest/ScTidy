"""vst loess: R's warning-class dloess messages warn (fit kept); real errors still raise."""
import warnings

import numpy as np
import pytest

skmisc_loess = pytest.importorskip('skmisc.loess')

from sctidy.pp import scanpy_workflow as sw


class _FakeLoess:
    message = b''

    def __init__(self, x, y, **kwargs):
        self.fitted = None

    def fit(self):
        self.fitted = 'done'  # dloess finishes the fit before reporting the message
        raise ValueError(self.message)


@pytest.mark.parametrize('message', [b'There are other near singularities as well. 0.090619',
                                     b'reciprocal condition number  2.2523e-15',
                                     b'pseudoinverse used at -1.3',
                                     b'neighborhood radius 0.2'])
def test_r_warning_messages_warn_and_keep_the_fit(monkeypatch, message):
    monkeypatch.setattr(skmisc_loess, 'loess', type('Fake', (_FakeLoess,), {'message': message}))
    original = skmisc_loess.loess
    with sw._loess_warns_like_r():
        model = skmisc_loess.loess([0.0], [0.0])
        with pytest.warns(UserWarning, match=message.decode()[:20]):
            model.fit()
    assert model.fitted == 'done'
    assert skmisc_loess.loess is original


def test_other_loess_errors_still_raise():
    # Two distinct x values cannot carry a degree-2 local fit: a real dloess error.
    rng = np.random.default_rng(0)
    x = np.r_[np.repeat([0.0, 1.0], 50), rng.random(10)]
    y = x ** 2 + rng.normal(size=x.size)
    original = skmisc_loess.loess
    with sw._loess_warns_like_r(), warnings.catch_warnings():
        warnings.simplefilter('error')
        with pytest.raises(ValueError, match='svddc'):
            skmisc_loess.loess(x, y, span=0.3, degree=2).fit()
    assert skmisc_loess.loess is original
