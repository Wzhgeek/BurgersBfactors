"""Prepare the six PCA baselines from raw expression counts.
Use the QC row indices only for the paired comparison after PCA.
"""

import argparse
from settings import DATASETS
import os

for var in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[var] = "1"
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA


def prepare(name, args):
    p = args.output / name
    p.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.counts / (name + "_full_X.csv"), index_col=0)
    lab = pd.read_csv(args.counts / (name + "_full_labels.csv"))
    assert np.array_equal(df.columns.astype(str), lab.iloc[:, 0].astype(str))
    x = df.to_numpy(dtype=float).T
    del df
    y = lab.Label.to_numpy(dtype=int)
    keep = np.load((args.indices or args.inputs) / (name + ".npz"))["keep"]
    assert np.array_equal(
        y[keep], np.load(args.inputs / (name + ".npz"))["y"].astype(int)
    )
    np.savez(p / "labels.npz", y=y, keep=keep)
    np.add(x, 1, out=x)
    np.log10(x, out=x)
    x = x[:, x.var(0) > 1e-6]

    for seed in [1] if name == "GSE45719" else range(1, 21):
        z = PCA(n_components=300, random_state=seed).fit_transform(x)
        assert np.isfinite(z).all()
        np.save(p / f"s{seed:02d}.npy", z)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--counts",
        required=True,
        type=Path,
        help="Directory of <dataset>_full_X.csv (genes by cells) and <dataset>_full_labels.csv (ID, Label)",
    )
    parser.add_argument(
        "--inputs",
        required=True,
        type=Path,
        help="Dataset NPZ files with post-QC labels y",
    )
    parser.add_argument(
        "--indices",
        type=Path,
        help="Optional separate directory for zero-based QC cell indices keep",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for name in DATASETS:
        prepare(name, args)
