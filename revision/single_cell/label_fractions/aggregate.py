"""Aggregate original-seed and paired-seed results. Folds with fewer
than two retained types are undefined. Exclude only those folds, never
resample. Give equal weight to valid folds, then to the 10 repeats and
datasets. Also report a fixed panel with all folds valid at all ratios.
"""

from pathlib import Path
import numpy as np
from settings import DATASETS
import argparse
import pandas as pd
from splitplan import FRACTIONS, plan, select


def save(x, name):
    x.to_csv(
        OUT / (name + ".csv"), index=False, encoding="utf-8-sig", float_format="%.10f"
    )


def validmean(z, axis):
    n = np.sum(np.isfinite(z), axis=axis)
    return np.nansum(z, axis=axis) / np.where(n > 0, n, np.nan)


def describe(y, seed, repeat, method, version, ds):
    result = []
    for i, p, t, u in plan(len(y), seed):
        a, b, k = select(y, t, u)
        result.append(
            dict(
                protocol=version,
                dataset=ds,
                method=method,
                pct=p,
                repeat=repeat,
                seed=seed,
                fold=i + 1,
                n_before=len(y),
                train_pool=len(t),
                test_pool=len(u),
                classes_before=len(np.unique(y[u])),
                eligible_types=k,
                valid=int(k >= 2),
                train_unique=len(np.unique(a)),
                retained_test=len(b) if k >= 2 else 0,
            )
        )
    return result


def aggregate(runs, output):
    global OUT
    OUT = output
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    records = []
    counts = []
    for ds in DATASETS:
        base = runs / ds
        z = np.load(base / "splits.npz")
        cells = z["original_y"][z["keep"]]
        mg = np.load(base / "mg.npz")["metrics"][:, :, :, 1]
        assert mg.shape == (11, 5, 5)
        for version in ["original", "paired"]:
            p_file = (
                "pca_qc.npz"
                if version == "paired" and ds == "GSE94820"
                else "pca_full.npz"
            )
            pp = np.load(base / p_file)
            raw = pp["metrics"]
            assert raw.shape == (1 if ds == "GSE45719" else 20, 10, 5, 5, 2, 6, 2)
            assert np.array_equal(pp["fractions"], FRACTIONS)
            selected = mg[:-1] if version == "original" else mg[1:]
            pc = raw[..., 1].mean(axis=(0, 5))
            m = validmean(selected, axis=2)
            a = validmean(pc, axis=2)
            if version == "paired":
                assert np.array_equal(np.isnan(selected), np.isnan(pc[..., 0]))
            for rep in range(10):
                counts.extend(
                    describe(
                        cells,
                        rep + (version == "paired"),
                        rep + 1,
                        "MGCBRL",
                        version,
                        ds,
                    )
                )
                counts.extend(
                    describe(
                        cells if version == "paired" else z["original_y"],
                        rep + 1,
                        rep + 1,
                        "PCA",
                        version,
                        ds,
                    )
                )
                for idx, pct in enumerate(FRACTIONS):
                    rows.append(
                        dict(
                            protocol=version,
                            dataset=ds,
                            pct=pct,
                            repeat=rep + 1,
                            mg=m[rep, idx],
                            pca_train=a[rep, idx, 0],
                            pca_separate=a[rep, idx, 1],
                            mg_folds=np.isfinite(selected[rep, idx]).sum(),
                            pca_folds=np.isfinite(pc[rep, idx, :, 1]).sum(),
                        )
                    )
                    for fold in range(5):
                        records.append(
                            dict(
                                protocol=version,
                                dataset=ds,
                                pct=pct,
                                repeat=rep + 1,
                                fold=fold + 1,
                                mg=selected[rep, idx, fold],
                                pca_train=pc[rep, idx, fold, 0],
                                pca_separate=pc[rep, idx, fold, 1],
                            )
                        )
    valid = pd.DataFrame(counts)
    save(valid, "cell_counts")
    save(pd.DataFrame(records), "by_fold")
    data = pd.DataFrame(rows)
    save(data, "by_repetition")
    cols = ["mg", "pca_train", "pca_separate"]
    summary = data.groupby(["protocol", "dataset", "pct"], as_index=False).agg(
        mg_ba=("mg", "mean"),
        mg_sd=("mg", "std"),
        pca_train_ba=("pca_train", "mean"),
        pca_train_sd=("pca_train", "std"),
        pca_separate_ba=("pca_separate", "mean"),
        pca_separate_sd=("pca_separate", "std"),
        mg_folds=("mg_folds", "sum"),
        pca_folds=("pca_folds", "sum"),
    )
    save(summary, "by_dataset")
    cts = valid.groupby(["protocol", "pct", "method"], as_index=False).agg(
        valid_folds=("valid", "sum"),
        planned_folds=("valid", "size"),
        n_test_before=("test_pool", "sum"),
        n_test_after=("retained_test", "sum"),
        mean_types_before=("classes_before", "mean"),
        mean_types_retained=("eligible_types", "mean"),
    )
    cts["tested_pct_of_test_pool"] = 100 * cts.n_test_after / cts.n_test_before
    save(cts, "coverage")
    final = []
    for version in ("original", "paired"):
        v = data[data.protocol == version]
        complete = set(
            v.groupby("dataset")
            .filter(lambda g: g.mg_folds.min() == 5 and g.pca_folds.min() == 5)
            .dataset
        )
        print("All 250 folds valid", version, len(complete), sorted(complete))
        for p, g in v.groupby("pct"):
            avail = set(
                g.groupby("dataset")
                .filter(lambda z: z[cols].notna().all().all())
                .dataset
            )
            for panel, names in [("available", avail), ("all_folds", complete)]:
                if panel == "all_folds" and version == "original":
                    continue
                subset = g[g.dataset.isin(names)]
                per_rep = subset.groupby("repeat")[cols].mean()
                per_ds = subset.groupby("dataset")[cols].mean()
                assert len(per_rep) == 10
                result = dict(
                    protocol=version,
                    panel=panel,
                    train_pct=p,
                    test_pct=100 - p,
                    n_datasets=len(names),
                )
                for col in cols:
                    result[col + "_mean"] = per_rep[col].mean()
                    result[col + "_sd"] = per_rep[col].std()
                    if col != "mg":
                        result["gap_vs_" + col + "_pp"] = (
                            100 * (per_rep.mg - per_rep[col]).mean()
                        )
                        result["wins_vs_" + col] = int((per_ds.mg > per_ds[col]).sum())
                final.append(result)
    df = pd.DataFrame(final)
    save(df, "overall")
    print(df.round(5).to_string(index=False))
    print(cts[cts.protocol == "paired"].round(3).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    aggregate(args.runs, args.output)
