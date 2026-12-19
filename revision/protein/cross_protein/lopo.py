"""Leave-one-protein-out prediction, regression comparison and feature ablations.

BS uses Burgers statistics and spectral features. B, D, S and R refer to
Burgers, diffusion, spectral and signed residual features, respectively.
DP permutes residual rows within each protein. The baseline uses the corrected
BS inputs with the original unstandardized training settings.
"""

import argparse
import csv
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[k] = "1"

import numpy as np
from scipy.stats import t
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor

ANALYSES = {
    "main": ("BS", "RF", "RR", "KNN"),
    "ablation": ("BS", "DS", "B", "S", "D", "DR", "DP"),
    "baseline": ("baseline",),
}
ANALYSES["all"] = tuple(dict.fromkeys(a for arms in ANALYSES.values() for a in arms))


def seeds_for(arm):
    return [0] if arm in {"RR", "KNN"} else list(range(42, 47))


def get_model(arm, seed):
    if arm == "RF":
        return RandomForestRegressor(
            n_estimators=1000,
            max_depth=8,
            min_samples_split=4,
            min_samples_leaf=2,
            max_features=1.0,
            n_jobs=1,
            random_state=seed,
        )
    if arm == "KNN":
        return KNeighborsRegressor(n_neighbors=5, weights="uniform", p=2, n_jobs=1)
    if arm == "RR":
        return Ridge(alpha=1.0)
    if arm == "baseline":
        return GradientBoostingRegressor(
            n_estimators=1500,
            max_depth=7,
            learning_rate=0.002,
            subsample=0.8,
            max_features="sqrt",
            min_samples_split=5,
            random_state=seed,
        )
    return GradientBoostingRegressor(
        n_estimators=120,
        max_depth=4,
        learning_rate=0.04,
        subsample=0.8,
        max_features="sqrt",
        min_samples_leaf=8,
        random_state=seed,
    )


def init(inputs, folds, arms, out):
    global banks, schedules, prediction_dir
    schedules, prediction_dir = folds, out / "predictions"
    paths = {"B": "inputs.npz"}
    if "DS" in arms:
        paths.update(D="combined.npz", R="residual.npz")
    banks = {}
    for block, filename in paths.items():
        with np.load(inputs / filename) as data:
            banks[block] = dict(data)


def z(a):
    sd = a.std(0)
    return np.where(sd > 1e-10, (a - a.mean(0)) / np.maximum(sd, 1.0e-10), 0.0)


def fit(job):
    ds, p, arm, seed = job
    tr = [q for q in schedules[ds] if q != p]
    eps = schedules[ds][p]
    blocks = {"baseline": "BS", "RF": "BS", "RR": "BS", "KNN": "BS", "DP": "DR"}.get(arm, arm)

    def target(q):
        return banks["B"][f"{ds}_{q}_y"]

    def matrix(q):
        name = f"{ds}_{q}_"
        topo = banks["B"][name + "topo"]
        mask = banks["B"][name + "mask"]
        parts = []
        for key in blocks:
            if key == "S":
                a = topo
            else:
                a = np.hstack([banks[key][name + f"{j}_{e:.1f}"] for j, e in enumerate(eps, 1)])
                if len(a) == len(mask):
                    a = a[mask]
            if a.shape != topo.shape or not np.isfinite(a).all():
                raise ValueError((ds, q, key))
            if arm == "DP" and key == "R":
                entropy = int.from_bytes(
                    hashlib.sha256(f"perm-20261215-{ds}-{q}-{seed}".encode("ascii")).digest()[:16],
                    "little",
                )
                a = a[np.random.default_rng(entropy).permutation(len(a))]
            parts.append(a)
        x = np.hstack(parts)
        if arm == "baseline":
            return x
        return z(x[:, np.arange(x.shape[1])])

    x = np.ascontiguousarray(np.vstack([matrix(q) for q in tr]))
    targets = [target(q) for q in tr]
    if arm == "baseline":
        b = np.concatenate(targets)
        loc, scale = 0.0, 1.0
    else:
        b = np.concatenate([z(v) for v in targets])
        loc = np.mean([v.mean() for v in targets])
        scale = np.mean([v.std() for v in targets])
    model = get_model(arm, seed)
    if isinstance(model, GradientBoostingRegressor) and arm != "baseline":
        model.fit(x, b, sample_weight=np.ones(len(b)))
    else:
        model.fit(x, b)
    pred = model.predict(np.ascontiguousarray(matrix(p))) * scale + loc
    y = target(p)
    pcc = None if np.ptp(y) == 0 or np.ptp(pred) == 0 else float(np.corrcoef(y, pred)[0, 1])
    result = dict(
        group=ds,
        protein=p,
        arm=arm,
        seed=seed,
        train=tr,
        eps=eps,
        pcc=pcc,
        rmse=float(np.mean((y - pred) ** 2) ** 0.5),
        pred=pred.tolist(),
        y=y.tolist(),
    )
    path = prediction_dir / f"{ds}_{p}_{arm}_{seed}.json"
    path.write_text(json.dumps(result, allow_nan=False))


def summarize(out, folds, arms):
    def getfile(ds, p, arm, seed):
        return out / "predictions" / f"{ds}_{p}_{arm}_{seed}.json"

    groups = list(folds)

    def write(name, rows):
        if not rows:
            return
        with (out / (name + ".csv")).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    summary = []
    byseed = []
    byprotein = []
    diffs = []
    score = {}
    for a in arms:
        seeds = seeds_for(a)
        for ds in groups:
            ps = list(folds[ds])
            n = len(ps)
            files = [getfile(ds, p, a, s) for p in ps for s in seeds]
            records = [json.loads(f.read_text()) for f in files]
            arr = np.array([[r["pcc"], r["rmse"]] for r in records], dtype=float).reshape(
                n, len(seeds), 2
            )
            score[a, ds] = arr[:, :, 0]
            means = arr.mean(axis=1)
            m, e = means.mean(axis=0)
            sd = means[:, 0].std(ddof=1)
            half = t.ppf(0.975, n - 1) * sd / np.sqrt(n)
            summary.append(
                dict(arm=a, group=ds, n=n, pcc=m, sd=sd, low=m - half, high=m + half, rmse=e)
            )
            for p, (v, w) in zip(ps, means):
                byprotein.append(dict(arm=a, group=ds, protein=p, pcc=v, rmse=w))
            for s, (v, w) in zip(seeds, arr.mean(axis=0)):
                byseed.append(dict(arm=a, group=ds, seed=s, pcc=v, rmse=w))
            print(a, ds, *[round(float(w), 6) for w in [m, sd, m - half, m + half, e]])
    for a, b in [("BS", "DS"), ("B", "D"), ("DR", "D"), ("DR", "DP"), ("BS", "S"), ("BS", "B")]:
        for ds in groups:
            if (a, ds) not in score or (b, ds) not in score:
                continue
            dif = score[a, ds] - score[b, ds]
            u = dif.mean(axis=1)
            n = len(u)
            rng = np.random.default_rng(20261216)
            lo, hi = np.percentile(rng.choice(u, size=(10000, n)).mean(axis=1), [2.5, 97.5])
            diffs.append(
                dict(
                    comparison=a + "-" + b,
                    group=ds,
                    n=n,
                    delta=u.mean(),
                    wins=int((u > 0).sum()),
                    low=lo,
                    high=hi,
                    positive_seeds=int((dif.mean(axis=0) > 0).sum()),
                )
            )
    write("summary", summary)
    write("per_protein", byprotein)
    write("by_seed", byseed)
    write("paired", diffs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs", type=Path, required=True, help="Output directory of prepare.py and controls.py"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--analysis", choices=tuple(ANALYSES), default="main")
    args = parser.parse_args()
    folds = json.loads((args.inputs / "folds.json").read_text())
    arms = ANALYSES[args.analysis]
    (args.output / "predictions").mkdir(exist_ok=True, parents=True)
    jobs = [
        (ds, p, arm, seed)
        for arm in arms
        for seed in seeds_for(arm)
        for ds in reversed(folds)
        for p in folds[ds]
    ]
    with ProcessPoolExecutor(
        args.workers, initializer=init, initargs=(args.inputs, folds, arms, args.output)
    ) as pool:
        for i, _ in enumerate(pool.map(fit, jobs), 1):
            if i % 100 == 0:
                print(i, "/", len(jobs), flush=True)
    summarize(args.output, folds, arms)
