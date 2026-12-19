"""One shuffled five-fold partition per seed. Use the first n_train entries
of the cyclic training complement after each test fold. Preserve row order for
resampling. At 80% this is exactly sklearn KFold's training set; smaller
training sets are nested for each seed and fold. No use of labels in splitting.
"""

import numpy as np

FRACTIONS = (5, 10, 20, 50, 80)


def plan(n, seed):
    order = np.random.RandomState(seed).permutation(n)
    pos = 0
    for i, held in enumerate(np.array_split(order, 5)):
        pos += len(held)
        candidates = np.r_[order[pos:], order[: pos - len(held)]]
        for pct in FRACTIONS:
            m = (n * pct + 50) // 100 if pct != 80 else len(candidates)
            tr = np.sort(candidates[:m])
            te = np.sort(np.r_[held, candidates[m:]])
            yield i, pct, tr, te


def select(y, t, u):
    labels, count = np.unique(y[t], return_counts=True)
    mask = (count > 5) & np.array([np.count_nonzero(y[u] == k) > 3 for k in labels])
    labels = labels[mask]
    test = u[np.isin(y[u], labels)]
    if len(labels) < 2:
        return t[:0], test, len(labels)
    target = int(5 * np.ceil(np.mean(count[mask])))
    rng = np.random.RandomState(1)
    idx = np.sort(
        np.concatenate([rng.choice(np.where(y[t] == k)[0], target) for k in labels])
    )
    return t[idx], test, len(labels)
