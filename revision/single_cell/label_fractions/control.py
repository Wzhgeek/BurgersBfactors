"""Table S31. Compare MGCBRL at unit coupling with its 30-PC input.
Use the same cells and five training folds for both methods. Select
a classifier from pooled training predictions, then score all test cells.
"""

import csv
import os
import argparse
from statistics import mean, stdev
from settings import DATASETS
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

for key in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

METHODS = ("MGCBRL", "PCA")
MODELS = ("LR", "RF", "KNN", "SVM")  # final tie order


def configure(args):
    global INPUTS, FEATURES, OUTPUT
    INPUTS, FEATURES, OUTPUT = args.inputs, args.features, args.output


@lru_cache(maxsize=1)
def load(dataset):
    with np.load(INPUTS / f"{dataset}.npz") as data:
        pc, topo, y = data["pc"], data["topo"], data["y"]
    with np.load(FEATURES / f"{dataset}.npz") as data:
        if int(data["epsilon"]) != 1:
            raise ValueError("The 30-PC control requires unit coupling")
        dyn = data["dyn"]
    if dyn.shape != (len(y), 60):
        raise ValueError(f"{dataset} dynamics shape {dyn.shape}")
    # Same elementwise sanitation as the archived ML4 code.
    blocks = np.concatenate(
        [dyn.reshape(len(y), 10, 6), topo.reshape(len(y), 10, 6)], axis=2
    )
    x = np.hstack([blocks.reshape(len(y), 120), pc]).astype(np.float64)
    x = np.clip(np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0), -1e6, 1e6)
    return (x, x[:, -30:]), y


def predict(x_train, y_train, x_eval, winner=None):
    if np.unique(y_train).size == 1:
        return np.full(
            (len(MODELS) if winner is None else 1, len(x_eval)),
            y_train[0],
            dtype=y_train.dtype,
        )
    scaler = StandardScaler()
    a = scaler.fit_transform(x_train)
    b = scaler.transform(x_eval)
    models = (
        LogisticRegression(max_iter=2000, random_state=1),
        RandomForestClassifier(random_state=1, n_jobs=1),
        KNeighborsClassifier(n_jobs=1),
        SVC(random_state=1),
    )
    if winner is not None:
        models = (models[winner],)
    return np.stack([clf.fit(a, y_train).predict(b) for clf in models])


def metrics(y, predictions):
    """Exact macro recall over labels in y, then accuracy, for stable ties."""
    masks = [y == label for label in np.unique(y)]
    scores = []
    for pred in predictions:
        ok = pred == y
        recalls = [Fraction(int(ok[m].sum()), int(m.sum())) for m in masks]
        scores.append((sum(recalls) / len(masks), Fraction(int(ok.sum()), len(y))))
    return scores


def evaluate(task):
    dataset, pct, repeat = task
    seed = 20261218 + DATASETS.index(dataset) * 10000 + pct * 100 + repeat
    matrices, y = load(dataset)
    n = (len(y) * pct + 50) // 100
    order = np.random.default_rng(seed).permutation(len(y))
    train, test = order[:n], order[n:]
    folds = list(KFold(5, shuffle=True, random_state=seed).split(train))
    fold_id = np.empty(n, dtype=int)
    for k, (_, val) in enumerate(folds):
        fold_id[val] = k

    oof = np.empty((len(METHODS), len(MODELS), n), dtype=y.dtype)
    pred = np.empty((len(METHODS), len(test)), dtype=y.dtype)
    selected, rows = [], []
    for i, (method, x) in enumerate(zip(METHODS, matrices)):
        for fit, val in folds:
            oof[i][:, val] = predict(x[train[fit]], y[train[fit]], x[train[val]])
        cv = metrics(y[train], oof[i])
        winner = max(range(len(MODELS)), key=lambda j: cv[j])
        selected.append(MODELS[winner])
        pred[i] = predict(x[train], y[train], x[test], winner)[0]
        ba, acc = metrics(y[test], pred[i : i + 1])[0]
        rows.append(
            dict(
                dataset=dataset,
                train_pct=pct,
                repeat=repeat,
                seed=seed,
                n_train=n,
                n_test=len(test),
                method=method,
                model="ML4",
                selected=MODELS[winner],
                cv_ba=float(cv[winner][0]),
                cv_acc=float(cv[winner][1]),
                ba=float(ba),
                acc=float(acc),
            )
        )
    path = OUTPUT / dataset / f"split_{pct:02d}_{repeat:02d}.npz"
    np.savez_compressed(
        path,
        seed=seed,
        train=train,
        test=test,
        fold=fold_id,
        y_train=y[train],
        y_test=y[test],
        methods=METHODS,
        models=MODELS,
        oof=oof,
        pred=pred,
        selected=selected,
    )
    return rows


def counts(xs):
    tol = 1.0e-12
    return dict(
        wins=sum(x > tol for x in xs),
        ties=sum(abs(x) <= tol for x in xs),
        losses=sum(x < -tol for x in xs),
    )


def stats(m, p):
    delta = [x - y for x, y in zip(m, p)]
    return dict(
        mgcbrl_ba=mean(m),
        mgcbrl_sd=stdev(m),
        pca_ba=mean(p),
        pca_sd=stdev(p),
        difference_pp=100 * mean(delta),
        difference_sd_pp=100 * stdev(delta),
    )


def summarize(results, output):
    ba = {}
    for dataset in DATASETS:
        with (results / dataset / "scores.csv").open() as stream:
            for row in csv.DictReader(stream):
                if row["model"] == "ML4":
                    ba[
                        dataset,
                        int(row["train_pct"]),
                        int(row["repeat"]),
                        row["method"],
                    ] = float(row["ba"])
    rows = []
    for p in (5, 10, 20, 50, 80):
        m, pca = (
            [mean(ba[d, p, i, method] for d in DATASETS) for i in range(1, 11)]
            for method in METHODS
        )
        diff = [
            mean(ba[d, p, i, "MGCBRL"] - ba[d, p, i, "PCA"] for i in range(1, 11))
            for d in DATASETS
        ]
        rows.append(
            dict(
                model="ML4",
                train_pct=p,
                test_pct=100 - p,
                n_datasets=len(DATASETS),
                **stats(m, pca),
                **counts(diff),
            )
        )
    with (output / "overall.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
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
        help="Dynamics files from simulate.py --mode unit",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Use a dedicated output directory for Table S31",
    )
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    configure(args)
    with ProcessPoolExecutor(
        args.workers, initializer=configure, initargs=(args,)
    ) as pool:
        for name in DATASETS:
            dest = OUTPUT / name / "scores.csv"
            dest.parent.mkdir(parents=True, exist_ok=True)
            tasks = [
                (name, pct, rep) for pct in (80, 50, 20, 10, 5) for rep in range(1, 11)
            ]
            rows = []
            for count, batch in enumerate(pool.map(evaluate, tasks), 1):
                rows.extend(batch)
                if count % 10 == 0:
                    print(name, count, "of 50 splits", flush=True)
            rows.sort(key=lambda r: (r["train_pct"], r["repeat"]))
            tmp = dest.with_suffix(".tmp")
            with tmp.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            tmp.replace(dest)
            print(name, "done", dest, flush=True)

    summarize(OUTPUT, OUTPUT)


if __name__ == "__main__":
    main()
