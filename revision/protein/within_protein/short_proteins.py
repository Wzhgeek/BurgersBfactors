"""Reproduce the shared model used for the four short proteins.

The benchmark run in run.py uses the reported choice. This independent
training-only calculation recovers it without reading any of the four
short-protein response arrays. Use scikit-learn 1.8.0 for the accelerated
forest implementation, or --public-forest for the public estimator.
"""

import argparse
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from run import SHORT, SHARED, splits, proteins, transform, cc
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler

SIZES = (4, 6, 8)
MODELS = ("RF", "SVR", "RR")


def predict(a, b, y, fast):
    if fast:
        from forest import fast_rf

        rf = fast_rf(a, y, b)[0]
    else:
        rf = (
            RandomForestRegressor(
                n_estimators=200, max_depth=5, random_state=42, n_jobs=1
            )
            .fit(a, y)
            .predict(b)[0]
        )
    # The original SVR pipeline applies its own training-only scaler.
    sc = StandardScaler().fit(a)
    svr = (
        SVR(kernel="rbf", C=1.0, epsilon=0.1, gamma="scale")
        .fit(sc.transform(a), y)
        .predict(sc.transform(b))[0]
    )
    ridge = Ridge(alpha=1.0).fit(a, y).predict(b)[0]
    return rf, svr, ridge


def profile(x, y, fast):
    scores = np.empty((3, 3))
    for s, n in enumerate(SIZES):
        ix = np.arange(n)
        z = np.empty((3, n))
        for u in ix:
            i = ix[ix != u]
            a, b = transform(x, i, ix[u : u + 1], clip=False)
            z[:, u] = predict(a, b, y[i], fast)
        scores[s] = [cc(y[:n], pred) for pred in z]
    return scores


def donor(job):
    data, p, fast = job
    with np.load(data / f"{p}.npz") as arrays:
        y = arrays["y"].astype(float)
        tr, _ = next(splits(p, len(y)))
        first = tr[:8]
        x = np.ascontiguousarray(arrays["x"][:, first, :])
    return np.stack([profile(a, y[first], fast) for a in x], axis=1)


def choose(scores):
    # Shape: donor, subset size, (coupling, level), model. Require a finite
    # correlation in every contributing subset, as in the original search.
    mean = (
        (scores * np.array([0.25, 0.5, 0.25])[None, :, None, None])
        .sum(axis=1)
        .mean(axis=0)
    )
    idx, model = np.unravel_index(np.nanargmax(np.round(mean, 10)), mean.shape)
    result = dict(
        model=MODELS[model],
        epsilon=(int(idx) // 10 + 1) / 10,
        level=int(idx) % 10 + 1,
        validation_pcc=float(mean[idx, model]),
    )
    if result["model"] == "RR":
        result["alpha"] = 1.0
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, required=True, help="Per-protein arrays from prepare.py"
    )
    parser.add_argument(
        "--spectrum",
        type=Path,
        required=True,
        help="fresh.npz (only the protein identifiers are read)",
    )
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--public-forest", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    ids = proteins(args.spectrum)
    donors = sorted(p for p in ids if ids[p] == "33small" and p not in SHORT)
    fast = sklearn.__version__ == "1.8.0" and not args.public_forest
    with ProcessPoolExecutor(args.workers) as pool:
        scores = np.stack(list(pool.map(donor, [(args.data, p, fast) for p in donors])))
    result = choose(scores)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "shared.json").write_text(json.dumps(result, indent=2))
    print(result)
    if any(result.get(k) != v for k, v in SHARED.items()):
        raise RuntimeError(
            "Shared selection differs from the published protocol in run.py"
        )
