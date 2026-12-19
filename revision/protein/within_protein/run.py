"""Within-protein ridge regression for Figure 2a and Tables S32-S35.

Run prepare.py for the response arrays and cross_protein/prepare.py for the
spectra. The first outer block is the primary test set. Pooling out-of-fold
predictions across all five blocks measures sensitivity to the split.
"""

import argparse
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for name in (
    "VECLIB_MAXIMUM_THREADS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[name] = "1"
import numpy as np
from sklearn.model_selection import KFold
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

# Original zero-based graph rows for calcium ions tagged CA. Keep their graph
# contributions, but exclude them from supervised training and scoring.
CALCIUM = {
    "1UHA": (82,),
    "2MCM": (112,),
    "2PKT": (91, 92),
    "2PLT": (98,),
    "1NLS": (237,),
    "1RRO": (108, 109, 110, 111),
    "2HYK": (237,),
    "2R16": (175,),
    "2VYO": (206, 207, 208, 209),
}
SHORT = {"1XY2", "1YJO", "2OL9", "2OLX"}
GROUPS = ("33small", "36med", "35large")
EPS = (0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0)
ALPHA = (0.1, 1.0, 10.0, 100.0, 1000.0)
# Reproduce the shared choice from the 29 training sets with short_proteins.py.
SHARED = dict(epsilon=0.9, level=6, alpha=1.0, model="RR")


def proteins(spectrum):
    with np.load(spectrum) as archive:
        ids = {
            key.split("_")[1]: key.split("_")[0]
            for key in archive.files
            if key.endswith("_topo")
        }
    if len(ids) != 104 or any(
        list(ids.values()).count(g) != int(g[:2]) for g in GROUPS
    ):
        raise ValueError("Expected full spectra for the 104 benchmark proteins")
    return ids


def splits(p, n):
    indices = np.array([i for i in range(n) if i not in CALCIUM.get(p, ())])
    if p in SHORT:
        for i in indices:
            yield indices[indices != i], np.array([i])
    else:
        perm = np.random.RandomState(42).permutation(indices)
        for test in np.array_split(perm, 5):
            yield perm[~np.isin(perm, test)], test


def cc(y, z):
    if np.std(y) < 1e-14 or np.std(z) < 1e-14:
        return float("nan")
    return float(np.corrcoef(y, z)[0, 1])


def transform(x, i, j, clip=True):
    sc = StandardScaler().fit(x[i])
    a, b = sc.transform(x[i]), sc.transform(x[j])
    if clip:
        b = b.clip(a.min(axis=0), a.max(axis=0))
    return a, b


def load(job):
    p, group, data, spectrum = job
    with np.load(data / f"{p}.npz") as arrays:
        y = arrays["y"].astype(float)
        x = (
            arrays["x"]
            .reshape(100, 10, len(y), 6)
            .transpose(0, 2, 1, 3)
            .reshape(100, len(y), 60)
        )
    if p in SHORT:
        start = 6 * (SHARED["level"] - 1)
        return y, {
            SHARED["epsilon"]: x[
                round(10 * SHARED["epsilon"]) - 1, :, start : start + 6
            ]
        }
    with np.load(spectrum) as spectra:
        topo = spectra[f"{group}_{p}_topo"]
    if topo.shape != (len(y), 60):
        raise ValueError(f"Unexpected spectral shape for {p}: {topo.shape}")
    return y, {e: np.column_stack((x[round(10 * e) - 1], topo)) for e in EPS}


def select(features, y):
    """Use only the rows of the outer training set."""
    folds = list(KFold(5, shuffle=True, random_state=42).split(y))
    choices = []
    for e, x in features.items():
        pred = np.empty((len(ALPHA), len(y)))
        for i, j in folds:
            a, b = transform(x, i, j)
            for k, alpha in enumerate(ALPHA):
                pred[k, j] = Ridge(alpha=alpha).fit(a, y[i]).predict(b)
        for alpha, z in zip(ALPHA, pred):
            cv = cc(y, z)
            if np.isfinite(cv):
                choices.append(dict(epsilon=e, alpha=alpha, validation_pcc=cv))
    if not choices:
        raise ValueError("No defined validation PCC")
    return max(choices, key=lambda row: round(row["validation_pcc"], 10))


def train(job):
    p = job[0]
    y, x = load(job)
    records = {}
    for fold, (tr, te) in enumerate(splits(p, len(y)), 1):
        record = dict(training=tr.tolist(), testing=te.tolist())
        if p in SHORT:
            record.update(SHARED)
        else:
            record.update(select({e: a[tr] for e, a in x.items()}, y[tr]))
        records[f"{p}-{fold}"] = record
    return records


def evaluate(job, records):
    p, group = job[:2]
    y, x = load(job)
    rows = []
    for k in range(1, (len(y) if p in SHORT else 5) + 1):
        choice = records[f"{p}-{k}"]
        tr, te = np.array(choice["training"]), np.array(choice["testing"])
        a, b = transform(x[choice["epsilon"]], tr, te, clip=p not in SHORT)
        pred = Ridge(alpha=choice["alpha"]).fit(a, y[tr]).predict(b)
        for index, z in zip(te, pred):
            rows.append(
                dict(
                    protein=p,
                    group=group,
                    outer_fold=0 if p in SHORT else k,
                    index0=index,
                    y=y[index],
                    prediction=z,
                )
            )
    return rows


def write(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, out):
    by = {}
    for row in rows:
        by.setdefault(row["protein"], []).append(row)
    scores = []
    for p, values in by.items():
        for tag in ("first", "pooled"):
            sample = [r for r in values if tag == "pooled" or r["outer_fold"] in (0, 1)]
            y, z = np.array([(r["y"], r["prediction"]) for r in sample]).T
            scores.append(
                dict(
                    split=tag,
                    protein=p,
                    group=sample[0]["group"],
                    n=len(y),
                    pcc=cc(y, z),
                )
            )
    write(out / "per_protein.csv", scores)
    summary = []
    for tag in ("first", "pooled"):
        for g in (*GROUPS, "29regular", "4short"):

            def included(r):
                if g == "29regular":
                    return r["group"] == "33small" and r["protein"] not in SHORT
                if g == "4short":
                    return r["protein"] in SHORT
                return r["group"] == g

            a = np.array(
                [r["pcc"] for r in scores if r["split"] == tag and included(r)]
            )
            summary.append(
                dict(
                    split=tag,
                    group=g,
                    n=len(a),
                    valid=np.isfinite(a).sum(),
                    pcc=np.nanmean(a),
                    sd=np.nanstd(a, ddof=1),
                )
            )
    write(out / "summary.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="Directory produced by within_protein/prepare.py",
    )
    parser.add_argument(
        "--spectrum",
        type=Path,
        required=True,
        help="fresh.npz from cross_protein/prepare.py",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    ids = proteins(args.spectrum)
    jobs = [(p, ids[p], args.data, args.spectrum) for p in sorted(ids)]
    args.output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        records = {k: v for batch in pool.map(train, jobs) for k, v in batch.items()}
    (args.output / "choices.json").write_text(
        json.dumps(records, allow_nan=False, indent=1)
    )
    rows = [row for job in jobs for row in evaluate(job, records)]
    write(args.output / "predictions.csv", rows)
    summarize(rows, args.output)
