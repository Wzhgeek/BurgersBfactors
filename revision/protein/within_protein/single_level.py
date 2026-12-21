"""Single-level response statistics and trajectories for Figures 2c and 2d."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from run import GROUPS, SHORT, cc, proteins, splits, transform, write
from short_proteins import choose, profile
from single_level_summary import summarize
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

MODELS = ("RF", "KNN", "SVR", "RR")


def blocks(source, data, group, p, rep, n, coupling=None):
    """Yield ten levels at a time, ordered by increasing coupling strength."""
    indices = range(100) if coupling is None else [coupling]
    if rep == "Stats":
        with np.load(data / f"{p}.npz") as arrays:
            x = arrays["x"].reshape(100, 10, n, 6)
        for k in indices:
            yield x[k]
    else:
        folder = source / "EXP_RES" / group / p / "features/trj"
        for k in indices:
            tag = f"{(k+1)/10:.1f}".replace(".", "-")
            path = folder / f"{p}_dyn_trj_feature_{tag}.csv"
            x = np.loadtxt(path, delimiter=",", skiprows=1)
            if (
                x.shape != (n, 1000)
                or not np.isfinite(x).all()
                or not np.all(x[:, ::100] == 1)
            ):
                raise ValueError(f"Invalid trajectory block: {path}")
            yield x.reshape(n, 10, 100).transpose(1, 0, 2)


def predict(model, a, y, b, fast=False):
    if model == "RF":
        if fast:
            from forest import fast_rf

            return fast_rf(a, y, b)
        reg = RandomForestRegressor(
            n_estimators=200, max_depth=5, random_state=42, n_jobs=1
        )
    elif model == "KNN":
        reg = KNeighborsRegressor(n_neighbors=5, n_jobs=1)
    elif model == "SVR":
        # The SVR pipeline applies its own scaler after the common preprocessing.
        scaler = StandardScaler().fit(a)
        a, b = scaler.transform(a), scaler.transform(b)
        reg = SVR(C=1.0, epsilon=0.1, gamma="scale")
    elif model == "RR":
        reg = Ridge(alpha=1.0)
    else:
        raise ValueError(model)
    return reg.fit(a, y).predict(b)


def validate(x, y, folds, models, fast):
    """One pooled validation PCC per model on the outer training rows."""
    predictions = np.empty((len(models), len(y)))
    for i, j in folds:
        a, b = transform(x, i, j)
        for row, model in zip(predictions, models):
            row[j] = predict(model, a, y[i], b, fast)
    return [cc(y, row) for row in predictions]


def search(job):
    source, data, group, p, rep, fast = job
    with np.load(data / f"{p}.npz") as arrays:
        y = arrays["y"].astype(float)
    tr, _ = next(splits(p, len(y)))
    folds = list(KFold(5, shuffle=True, random_state=42).split(tr))
    grid = np.empty((1000, len(MODELS)))
    # The 29 regular Small proteins also supply training subsets of size 4, 6 and 8.
    donor = np.empty((3, 1000, 3)) if group == "33small" else None
    yt = y[tr]
    for k, block in enumerate(blocks(source, data, group, p, rep, len(y))):
        for level, x in enumerate(block):
            idx = k * 10 + level
            xt = x[tr]
            grid[idx] = validate(xt, yt, folds, MODELS, fast)
            if donor is not None:
                donor[:, idx] = profile(xt[:8], yt[:8], fast)
    return p, grid, donor


def best(grid):
    # Ties follow the coupling, level and model order.
    idx, model = np.unravel_index(np.nanargmax(np.round(grid, 10)), grid.shape)
    return dict(
        index=int(idx),
        epsilon=(int(idx) // 10 + 1) / 10,
        level=int(idx) % 10 + 1,
        model=MODELS[model],
        validation_pcc=float(grid[idx, model]),
    )


def lock(grids, donors, out):
    shared = choose(np.stack([donors[p] for p in sorted(donors)]))
    shared["index"] = (round(shared["epsilon"] * 10) - 1) * 10 + shared["level"] - 1
    choices = {p: best(grid) for p, grid in grids.items()}
    choices.update({p: shared for p in SHORT})
    np.savez_compressed(out / "validation_pcc.npz", **grids)
    (out / "locked.json").write_text(
        json.dumps(choices, indent=2, sort_keys=True, allow_nan=False)
    )
    return choices


def refit(job):
    source, data, group, p, rep, choice = job
    with np.load(data / f"{p}.npz") as arrays:
        y = arrays["y"].astype(float)
    coupling, level = divmod(choice["index"], 10)
    x = next(blocks(source, data, group, p, rep, len(y), coupling))[level]
    model = choice["model"]
    partitions = splits(p, len(y))
    cv = ""
    if p not in SHORT:
        tr, te = next(partitions)
        folds = list(KFold(5, shuffle=True, random_state=42).split(tr))
        # Check the selected score with the public scikit-learn estimator.
        cv = validate(x[tr], y[tr], folds, [model], False)[0]
        if not np.isclose(cv, choice["validation_pcc"], atol=1e-9, rtol=1e-9):
            raise ValueError(f"Validation PCC changed for {p} ({rep})")
        partitions = [(tr, te)]
    rows = []
    for tr, te in partitions:
        a, b = transform(x, tr, te, clip=p not in SHORT)
        for idx, z in zip(te, predict(model, a, y[tr], b)):
            rows.append(
                dict(
                    protein=p,
                    group=group,
                    representation=rep,
                    outer_fold=0 if p in SHORT else 1,
                    index0=idx,
                    y=y[idx],
                    prediction=z,
                )
            )
    truth, pred = np.array([(r["y"], r["prediction"]) for r in rows]).T
    record = dict(
        group=group,
        protein=p,
        representation=rep,
        n=len(tr) + len(te),
        n_train=len(tr),
        n_test_per_fit=len(te),
        scored_residues=len(rows),
        protocol="donor_LOO" if p in SHORT else "inner5_refit",
        level=choice["level"],
        epsilon=choice["epsilon"],
        model=model,
        inner_cv_pcc=cv,
        donor_pcc=choice["validation_pcc"] if p in SHORT else "",
        test_pcc=cc(truth, pred),
        rmse=np.sqrt(np.mean((truth - pred) ** 2)),
    )
    return record, rows


def run(args):
    ids = proteins(args.spectrum)
    order = sorted(ids, key=lambda p: (GROUPS.index(ids[p]), p))
    fast = sklearn.__version__ == "1.8.0" and not args.public_forest
    with ProcessPoolExecutor(args.workers) as pool:
        for rep in ("Stats", "Trj"):
            out = args.output / f"{rep}_1"
            out.mkdir(exist_ok=True, parents=True)
            jobs = [
                (args.source, args.data, ids[p], p, rep, fast)
                for p in order
                if p not in SHORT
            ]
            grids, donors = {}, {}
            for p, grid, donor in pool.map(search, jobs):
                grids[p] = grid
                if donor is not None:
                    donors[p] = donor
                print(f"{rep} {len(grids)}/{len(jobs)} {p}", flush=True)
            choices = lock(grids, donors, out)
            fits = [(args.source, args.data, ids[p], p, rep, choices[p]) for p in order]
            records, predictions = [], []
            for record, rows in pool.map(refit, fits):
                records.append(record)
                predictions.extend(rows)
            write(out / "per_protein.csv", records)
            write(out / "predictions.csv", predictions)
    summarize(args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, required=True, help="Protein feature archive"
    )
    parser.add_argument(
        "--data", type=Path, required=True, help="Statistics and labels from prepare.py"
    )
    parser.add_argument(
        "--spectrum",
        type=Path,
        required=True,
        help="Protein identifiers from fresh.npz",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--public-forest", action="store_true")
    run(parser.parse_args())
