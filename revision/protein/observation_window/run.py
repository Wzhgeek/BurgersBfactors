"""Observation-window sensitivity, Table S25.

For each protein, use level 5 and epsilon=0.1 and integrate the full nonlinear
equation up to twice the original horizon. Sample 100 time points per window.
Requires a C compiler and Accelerate (macOS) or OpenBLAS (Linux).
"""

import argparse
import csv
import json
import os
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from tempfile import TemporaryDirectory

for name in (
    "VECLIB_MAXIMUM_THREADS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
):
    os.environ[name] = "1"
import ctypes
import subprocess
import sys
from pathlib import Path

import numpy as np


def build_solver(directory):
    source = Path(__file__).with_name("fixed.c")
    output = Path(directory) / "fixed.so"
    flags = ["-O3", "-ffp-contract=off", "-fPIC"]
    if sys.platform == "darwin":
        flags += ["-DACCELERATE_NEW_LAPACK", "-dynamiclib", "-framework", "Accelerate"]
        subprocess.run(["clang", *flags, source, "-o", output], check=True)
    else:
        subprocess.run(
            ["cc", *flags, "-shared", source, "-lopenblas", "-o", output], check=True
        )
    lib = ctypes.CDLL(str(output.resolve()))
    f64 = np.ctypeslib.ndpointer(np.float64, flags=("C_CONTIGUOUS",))
    i32 = np.ctypeslib.ndpointer(np.int32, flags=("C_CONTIGUOUS",))
    lib.solve.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        f64,
        i32,
        i32,
        f64,
    ]
    lib.solve.restype = ctypes.c_int
    return lib


def precompute_laplacian(A: np.ndarray) -> np.ndarray:

    A_adj = A.copy()
    np.fill_diagonal(A_adj, 0.0)
    D = np.diag(A_adj.sum(axis=1))
    return D - A_adj


def extract_stats_features(trj: np.ndarray) -> np.ndarray:

    return np.column_stack(
        [
            trj.max(axis=1),
            trj.min(axis=1),
            trj.mean(axis=1),
            trj.var(axis=1),
            np.median(trj, axis=1),
            trj.std(axis=1),
        ]
    )


def calculate(entry, root, lib, out):
    ds, p = entry
    meta = json.loads(
        (root / "EXP_RES/Bfactor_result_holdout" / ds / p / "result.json").read_text()
    )
    n, T = int(meta["n_atoms"]), int(meta["n_steps"])
    if tuple(float(meta[k]) for k in ("dt", "nu", "dx")) != (0.001, 0.001, 1.0):
        raise ValueError(f"Unexpected integration settings: {p}")
    A = np.load(root / "Pcode/result" / ds / p / "Aijandlabel" / f"{p}_Aij_0-5.npy")
    L = np.ascontiguousarray(precompute_laplacian(A), dtype=np.float64)
    if L.shape != (n, n):
        raise ValueError(f"Unexpected graph dimensions: {p}")
    idx = np.arange(n, dtype=np.int32)
    buf = np.empty((2 * T + 1, n))
    if lib.solve(n, 2 * T, 0.1, L, (idx - 1) % n, (idx + 1) % n, buf) != 2 * T:
        raise RuntimeError(f"Integration failed: {p}")
    stats = {}
    for key, m in (("half", T // 2), ("ref", T), ("double", 2 * T)):
        trj = buf[np.linspace(0, m, 100, dtype=int)].T.copy()
        stats[key] = extract_stats_features(trj)
        if not np.isfinite(stats[key]).all():
            raise ValueError(f"Nonfinite response: {p} {key}")
    np.savez_compressed(out / f"{ds}_{p}.npz", **stats)
    full = stats["ref"]
    path = root / "EXP_RES" / ds / p / "features/stats" / f"{p}_dyn_trj_feature_0-1.csv"
    ref = np.loadtxt(path, delimiter=",", skiprows=1, usecols=range(24, 30))
    err = np.max(np.abs(ref - full))
    result = dict(
        dataset=ds,
        protein=p,
        n=n,
        half_steps=T // 2,
        steps=T,
        double_steps=2 * T,
        ref_max_abs_error=err,
    )
    for k, a in stats.items():
        result[k + "_relative_F"] = np.linalg.norm(a - full) / np.linalg.norm(full)
        result[k + "_mean_response"] = a[:, 2].mean()
    return result


def save(path, data):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)


def summarize(data):
    totals = []
    for ds in ("33small", "36med", "35large", "all"):
        group = [r for r in data if ds == "all" or r["dataset"] == ds]

        def vals(k):
            return np.array([r[k] for r in group])

        total = dict(
            dataset=ds,
            n_proteins=len(group),
            n_nodes=int(vals("n").sum()),
            max_abs_error=vals("ref_max_abs_error").max(),
        )
        for w in ("half", "ref", "double"):
            v = vals(w + "_relative_F")
            total.update(
                {
                    w + "_rel_F_mean": v.mean(),
                    w + "_rel_F_median": np.median(v),
                    w + "_mean_response": vals(w + "_mean_response").mean(),
                }
            )
        totals.append(total)
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Root containing Pcode/result and EXP_RES, including Bfactor_result_holdout",
    )
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    opt = parser.parse_args()
    features = opt.output / "features"
    features.mkdir(parents=True, exist_ok=True)
    jobs = []
    for ds in ("33small", "36med", "35large"):
        paths = sorted(
            (opt.source / "EXP_RES/Bfactor_result_holdout" / ds).glob("*/result.json")
        )
        if len(paths) != int(ds[:2]):
            raise ValueError(f"Unexpected protein count: {ds} {len(paths)}")
        jobs.extend((ds, f.parent.name) for f in paths)
    with (
        TemporaryDirectory() as folder,
        ThreadPoolExecutor(max_workers=opt.workers) as pool,
    ):
        calculate_one = partial(
            calculate, root=opt.source, lib=build_solver(folder), out=features
        )
        data = list(pool.map(calculate_one, jobs))
    save(opt.output / "per_protein.csv", data)
    save(opt.output / "summary.csv", summarize(data))
