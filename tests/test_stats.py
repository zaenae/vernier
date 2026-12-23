import numpy as np
from sklearn.metrics import roc_auc_score

from experiments.rq3 import auroc_draws, caught
from experiments.stats import holm, ratio_ci, resample


def test_weighted_auroc_matches_repeating_rows():
    rng = np.random.default_rng(0)
    doc = np.sort(rng.integers(0, 30, 200))
    y = rng.random(200) < 0.3
    s = np.round(rng.random(200) + 0.3 * y, 1)  # rounding makes ties
    w = resample(30, 20)
    got = auroc_draws(s, y, doc, w)
    for row, x in zip(w, got):
        idx = np.repeat(np.arange(200), row[doc].astype(int))
        assert abs(roc_auc_score(y[idx], s[idx]) - x) < 1e-5


def test_small_helpers():
    assert holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]
    assert caught(np.array([3, 2, 1, 0]), np.array([1, 0, 1, 0]), 0.25) == 0.5
    mid, lo, hi, _ = ratio_ci([1] * 50, [2] * 50, resample(50, 100))
    assert mid == 0.5 and abs(lo - 0.5) < 1e-6 and abs(hi - 0.5) < 1e-6
