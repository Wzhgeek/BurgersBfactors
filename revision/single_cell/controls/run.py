"""Cell feature ablations, convection removal and periodic-neighbor order controls."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from dynamics import build_solver, responses
from prepare import DATASETS


def splits(y):
    """Use the original class thresholds and deduplicated bootstrap per fold."""
    for repeat in range(10):
        cv = KFold(n_splits=5, shuffle=True, random_state=repeat)
        for tr, te in cv.split(np.zeros(len(y)), y):
            ytr, yte = y[tr], y[te]
            train, test = [], []
            for label in np.intersect1d(np.unique(ytr), np.unique(yte)):
                left, right = np.flatnonzero(ytr == label), np.flatnonzero(yte == label)
                if len(left) > 5 and len(right) > 3:
                    train.append(left)
                    test.append(right)
            target = 5 * int(np.ceil(np.mean([len(idx) for idx in train])))
            rng = np.random.RandomState(1)
            drawn = np.concatenate([rng.choice(idx, target) for idx in train])
            yield tr[np.unique(drawn)], te[np.sort(np.concatenate(test))]


def sanitize(x):
    x = np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(x, -1e6, 1e6)


def evaluate(X, y, folds):
    scores, predictions = [], []
    X = sanitize(X)
    for tr, te in folds:
        scaler = StandardScaler()
        clf = LogisticRegression(max_iter=2000, random_state=1)
        clf.fit(scaler.fit_transform(X[tr]), y[tr])
        pred = clf.predict(scaler.transform(X[te]))
        scores.append(balanced_accuracy_score(y[te], pred))
        predictions.append(pred)
    return np.array(scores), np.concatenate(predictions)


def features(response, topo, pc):
    n = len(pc)
    return {
        "PC": pc,
        "PC+response": np.hstack([response.reshape(n, 60), pc]),
        "PC+spectral": np.hstack([topo.reshape(n, 60), pc]),
        "PC+both": np.hstack([np.concatenate([response, topo], axis=2).reshape(n, 120), pc]),
    }


def run_dataset(lib, data, output, name):
    graph = data / "graphs" / name
    eps = DATASETS[name]
    y = pd.read_csv(graph / "labels.csv").label.to_numpy()
    n = len(y)
    pc = np.load(graph / "pca_coords.npy")
    topo = np.load(data / "inputs" / name / "topo.npy").reshape(n, 10, 6)
    folds = list(splits(y))
    out = output / name / f"eps{eps}"
    out.mkdir(parents=True, exist_ok=True)
    scores, levels, paired, diffusion = [], [], [], []
    # GSE75748time is only used for feature ablation and numerical diagnostics.
    seeds = (0,) if name == "GSE75748time" else (0, 1, 2, 3)
    for seed in seeds:
        perm = np.arange(n) if seed == 0 else np.random.default_rng(seed).permutation(n)
        raw, linear, steps = responses(lib, graph, eps, perm, name == "GSE45719" and seed == 0)
        for j, count in enumerate(steps):
            levels.append(
                dict(
                    seed=seed,
                    level=j + 1,
                    steps_or_minus_first_all_nan=count,
                    finite_count=np.isfinite(raw[:, j]).sum(),
                    entries=n * 6,
                )
            )
        dyn = sanitize(raw)
        if seed == 0:
            orig = dyn
        blocks = features(dyn, topo, pc)
        for tag, X in blocks.items():
            if seed and tag != "PC+both":
                continue
            ba, pred = evaluate(X, y, folds)
            if tag == "PC+both":
                if seed == 0:
                    baseline, original_predictions = ba.mean(), pred
                norm = np.linalg.norm(orig)
                paired.append(
                    dict(
                        seed=seed,
                        ba=ba.mean(),
                        delta_ba_vs_original=ba.mean() - baseline,
                        same_label_lattice_edge_fraction=np.mean(y[perm] == np.roll(y[perm], -1)),
                        relative_frobenius_change=(
                            np.linalg.norm(dyn - orig) / norm if norm else np.nan
                        ),
                        changed_predictions=np.count_nonzero(pred != original_predictions),
                        n_predictions=len(pred),
                    )
                )
            for i, value in enumerate(ba):
                scores.append(
                    dict(seed=seed, blocks=tag, repeat=i // 5 + 1, fold=i % 5 + 1, ba=value)
                )
            if linear is not None and tag in ("PC+response", "PC+both"):
                alt, _ = evaluate(features(linear, topo, pc)[tag], y, folds)
                diffusion.append(
                    dict(
                        block=tag,
                        relative_response_F=np.linalg.norm(raw - linear) / np.linalg.norm(raw),
                        burgers_ba=ba.mean(),
                        no_convection_ba=alt.mean(),
                        full_minus_no_convection=ba.mean() - alt.mean(),
                    )
                )
                for i, value in enumerate(alt):
                    scores.append(
                        dict(
                            seed=seed,
                            blocks=tag + " (no convection)",
                            repeat=i // 5 + 1,
                            fold=i % 5 + 1,
                            ba=value,
                        )
                    )
    df = pd.DataFrame(scores)
    df.to_csv(out / "scores.csv", index=False)
    base = df[(df.seed == 0) & df.blocks.isin(blocks)]
    ablation = base.groupby("blocks", sort=False).ba.mean().reset_index()
    ablation.to_csv(out / "ablation.csv", index=False)
    levels = pd.DataFrame(levels)
    levels.to_csv(out / "levels.csv", index=False)
    paired = pd.DataFrame(paired)
    paired.to_csv(out / "paired.csv", index=False)
    if diffusion:
        pd.DataFrame(diffusion).to_csv(out / "diffusion_comparison.csv", index=False)
    valid = levels.query("seed == 0")
    shuffled = paired.iloc[1:]
    summary = dict(
        dataset=name,
        epsilon=eps,
        n_cells=n,
        original_order_ba=baseline,
        n_permutations=len(shuffled),
        permuted_ba_mean=shuffled.ba.mean(),
        permuted_ba_min=shuffled.ba.min(),
        permuted_ba_max=shuffled.ba.max(),
        same_label_neighbors_original=paired.same_label_lattice_edge_fraction.iloc[0],
        same_label_neighbors_random_mean=shuffled.same_label_lattice_edge_fraction.mean(),
        delta_ba_mean=shuffled.delta_ba_vs_original.mean(),
        change_relative_F_mean=shuffled.relative_frobenius_change.mean(),
        changed_predictions=shuffled.changed_predictions.sum(),
        total_predictions=shuffled.n_predictions.sum(),
        n_finite_levels=(valid.finite_count == valid.entries).sum(),
        n_partly_finite_levels=(
            (valid.finite_count > 0) & (valid.finite_count < valid.entries)
        ).sum(),
        n_all_nonfinite_levels=(valid.finite_count == 0).sum(),
        finite_response_entries=valid.finite_count.sum(),
        total_response_entries=valid.entries.sum(),
    )
    pd.DataFrame([summary]).to_csv(out / "order_summary.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        required=True,
        help="Directory containing inputs/ and graphs/ from prepare.py",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", nargs="+", choices=list(DATASETS), default=list(DATASETS))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output) as tmp:
        lib = build_solver(tmp)
        for name in args.dataset:
            run_dataset(lib, args.data_root, args.output, name)


if __name__ == "__main__":
    main()
