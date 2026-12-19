"""Replay fixed bootstrap weights and seeds for the 200-tree RF (scikit-learn 1.8.0)."""

import numpy as np
from functools import lru_cache
from sklearn.tree import _criterion, _splitter, _tree
from sklearn.ensemble._forest import _generate_sample_indices


class Replay:
    def __init__(self, seed):
        self.v = np.random.RandomState(seed).randint(0, 2147483647)

    def randint(self, *args, **kw):
        assert args in ((0, 2147483647), (2147483647,)), (args, kw)
        return self.v


@lru_cache(maxsize=20)
def plans(n):
    seeds = np.random.RandomState(42).randint(2147483647, size=200)
    return [
        (
            Replay(s),
            np.bincount(_generate_sample_indices(s, n, n), minlength=n).astype(
                np.float64
            ),
        )
        for s in seeds
    ]


cls = np.ones(1, dtype=np.intp)


def fast_rf(train, y, test):
    X = np.asarray(train, dtype=np.float32, order="C")
    U = np.asarray(test, dtype=np.float32, order="C")
    Y = np.ascontiguousarray(y, dtype=np.float64).reshape(-1, 1)
    n, d = X.shape
    out = np.zeros(len(U), dtype=np.float64)
    for replay, weights in plans(n):
        splitter = _splitter.BestSplitter(_criterion.MSE(1, n), d, 1, 0.0, replay, None)
        tree = _tree.Tree(d, cls, 1)
        _tree.DepthFirstTreeBuilder(splitter, 2, 1, 0.0, 5, 0.0).build(
            tree, X, Y, weights, None
        )
        out += tree.predict(U)[:, 0]
    return out / 200.0
