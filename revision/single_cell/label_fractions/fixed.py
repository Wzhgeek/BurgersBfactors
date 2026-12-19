"""Tables S28-S30. Fixed classifiers and paired-split comparison.

MGCBRL uses the unique resampled cells. PCA uses their multiplicities.
The two PCA scaling rules use the training scaler or scale the test block
separately. Eligibility uses class counts in both partitions.
"""

import argparse
from settings import CONFIG, DATASETS
from pathlib import Path
import os
import time

for k in [
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
]:
    os.environ[k] = "1"
from splitplan import plan, select, FRACTIONS
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

DIMS = list(range(50, 301, 50))


def configure(args):
    global ROOT, INPUTS, FEATURES, PCA_DIR
    ROOT, INPUTS, FEATURES, PCA_DIR = args.output, args.inputs, args.features, args.pca


@lru_cache(maxsize=1)
def inputs(name):
    data = np.load(INPUTS / f"{name}.npz")
    y = data["y"].astype(int)
    p = np.load(PCA_DIR / name / "labels.npz")
    np.testing.assert_array_equal(p["y"][p["keep"]], y)
    z = np.load(FEATURES / f"{name}.npz")
    assert int(z["epsilon"]) == CONFIG[name][0]
    block = np.concatenate(
        [a.reshape(len(y), 10, 6) for a in (z["dyn"], data["topo"])], axis=2
    )
    mg = np.hstack((block.reshape(len(y), 120), data["pc"]))
    mg = np.clip(np.nan_to_num(mg, nan=0.0, posinf=0.0, neginf=0.0), -1e6, 1e6)
    return y, mg


def predict_mg(x, tr, te, y, kind):
    model = {
        "LR": LogisticRegression(max_iter=2000, random_state=1),
        "RF": RandomForestClassifier(random_state=1, n_jobs=1),
        "KNN": KNeighborsClassifier(n_jobs=1),
    }[kind]
    scaler = StandardScaler().fit(x[tr])
    return model.fit(scaler.transform(x[tr]), y[tr]).predict(scaler.transform(x[te]))


def get_pca(ds, seed, full=False):
    z = np.load(PCA_DIR / ds / "labels.npz")
    x = np.load(PCA_DIR / ds / f"s{seed:02}.npy", mmap_mode="r")
    if full:
        return x, z["y"]
    return x[z["keep"]], z["y"][z["keep"]]


def scores(y, p):
    hit = p == y[None, :]
    return np.array(
        [hit.mean(1), np.mean([hit[:, y == l].mean(1) for l in np.unique(y)], 0)]
    ).T


def predict_pca(x, y, dup, test, kinds):
    v = StandardScaler().fit(x[dup])
    nt, weights = np.unique(dup, return_counts=True)
    tr = v.transform(x[nt])
    b = v.transform(x[test])
    te = np.vstack(
        [b if k == "train" else StandardScaler().fit_transform(x[test]) for k in kinds]
    )
    out = []
    L = tr.shape[0]
    xcat = np.vstack([tr, te])
    dist = np.zeros((len(xcat), L))
    for d in DIMS:
        a = np.ascontiguousarray(xcat[:, d - 50 : d])
        diag = np.sum(a**2, axis=1)
        dist += diag[:, None] + diag[:L][None, :] - 2 * (a @ a[:L].T)
        ker = np.exp(dist * (-1.0 / d))
        svm = SVC(random_state=1, kernel="precomputed")
        svm.fit(ker[:L], y[nt], sample_weight=weights)
        out.append(svm.predict(ker[L:]))
    return np.stack(out).reshape(len(DIMS), len(kinds), len(test)).transpose(1, 0, 2)


KIND = ["train", "test"]


@lru_cache(3)
def design(ds, seed, full):
    data = np.load(PCA_DIR / ds / "labels.npz")
    y = data["y"] if full else data["y"][data["keep"]]
    cv = list(KFold(5, shuffle=True, random_state=seed).split(y))
    result = []
    for i, p, t, u in plan(len(y), seed):
        if p == 80:
            assert all(np.array_equal(a, b) for a, b in zip([t, u], cv[i]))
        a, b, k = select(y, t, u)
        result.append((i, p, t, u, a, b, k))
    return result


def evaluate_pca(task):
    ds, seed, state, full = task
    x, y = get_pca(ds, state, full)
    values = np.full((5, 5, 2, 6, 2), np.nan)
    for i, p, t, u, a, b, k in design(ds, seed, full):
        if k < 2:
            continue
        pred = predict_pca(x, y, a, b, KIND)
        values[FRACTIONS.index(p), i] = np.array([scores(y[b], r) for r in pred])
    return values


def evaluate_mgcbrl(task):
    ds, seed = task
    y, mg = inputs(ds)
    model = CONFIG[ds][1]
    vals = np.full((5, 5, 2), np.nan)
    preds = {}
    for i, p, t, u, a, b, k in design(ds, seed, False):
        if k < 2:
            continue
        tr = np.unique(a)
        pred = predict_mg(mg, tr, b, y, model)
        vals[FRACTIONS.index(p), i] = scores(y[b], pred[None])[0]
        preds[f"p{p}_f{i}"] = pred.astype(np.int8)
    return vals, preds


def plans(ds, out):
    z = np.load(PCA_DIR / ds / "labels.npz")
    raw = z["y"]
    mask = z["keep"]
    info = {"original_y": raw, "keep": mask}
    if ds != "GSE94820":
        assert np.array_equal(raw, raw[mask])
    for tag, full, seedrange in [
        ("cells", False, range(11)),
        ("raw", True, range(1, 11)),
    ]:
        if tag == "raw" and ds != "GSE94820":
            continue
        for seed in seedrange:
            for i, p, t, u, a, b, k in design(ds, seed, full):
                prefix = f"{tag}_{seed}_{i}_{p}_"
                for key, value in [
                    ("train", t),
                    ("test", u),
                    ("draw", a),
                    ("evaluate", b),
                ]:
                    info[prefix + key] = value.astype(np.int16)
    np.savez_compressed(out / "splits.npz", **info)


def run(args):
    configure(args)
    out = ROOT / "runs"
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(
        args.workers, initializer=configure, initargs=(args,)
    ) as pool:
        for ds in DATASETS:
            folder = out / ds
            folder.mkdir(exist_ok=True)
            start = time.monotonic()
            plans(ds, folder)
            z = list(pool.map(evaluate_mgcbrl, [(ds, r) for r in range(11)]))
            vals = np.stack([row[0] for row in z])
            pred = {
                f"s{seed}_" + k: v
                for seed, row in enumerate(z)
                for k, v in row[1].items()
            }
            np.savez_compressed(folder / "mg.npz", metrics=vals, **pred)
            print(ds, "MG done", round(time.monotonic() - start, 1), flush=True)
        for ds in DATASETS:
            folder = out / ds
            for full in [True, False] if ds == "GSE94820" else [True]:
                file = folder / ("pca_full.npz" if full else "pca_qc.npz")
                start = time.monotonic()
                states = range(1, 21) if ds != "GSE45719" else [1]
                jobs = [(ds, r, state, full) for state in states for r in range(1, 11)]
                z = np.stack(list(pool.map(evaluate_pca, jobs))).reshape(
                    len(states), 10, 5, 5, 2, 6, 2
                )
                if full:
                    assert np.isfinite(z[:, :, 4]).all()
                np.savez_compressed(
                    file,
                    metrics=z,
                    states=list(states),
                    seeds=np.arange(1, 11),
                    kinds=KIND,
                    dims=DIMS,
                    fractions=FRACTIONS,
                )
                print(
                    ds,
                    file.name,
                    "shape",
                    z.shape,
                    "seconds",
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
    print("COMPLETE")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs",
        type=Path,
        required=True,
        help="Dataset NPZ files with pc, topo, y in post-QC order",
    )
    parser.add_argument(
        "--features",
        type=Path,
        required=True,
        help="Dynamics files from simulate.py --mode fixed",
    )
    parser.add_argument(
        "--pca", type=Path, required=True, help="Directory from prepare_pca.py"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args)
    from aggregate import aggregate

    aggregate(args.output / "runs", args.output)
