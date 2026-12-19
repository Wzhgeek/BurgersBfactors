"""Build the ten-scale spectral descriptors, training-only schedules and LOPO input arrays."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for name in (
    "VECLIB_MAXIMUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[name] = "1"

import numpy as np

DATASETS = ("33small", "36med", "35large")


def adjacency(root, ds, protein, level):
    path = root / "Pcode/result" / ds / protein / "Aijandlabel" / f"{protein}_Aij_0-{level}.npy"
    w = np.load(path)
    np.fill_diagonal(w, 0.0)
    if not (np.isfinite(w).all() and np.min(w) >= 0 and np.max(np.abs(w - w.T)) < 1e-12):
        raise ValueError(f"Invalid weights in {path}")
    return w


def descriptor(w):
    degrees = w.sum(axis=1)
    laplacian = -w
    np.fill_diagonal(laplacian, degrees)
    eigenvalues = np.linalg.eigvalsh(laplacian)
    tol = 1e-8 * max(abs(eigenvalues[-1]), 1.0)
    zeros = np.count_nonzero(np.abs(eigenvalues) < tol)
    positive = eigenvalues[zeros:]
    if not positive.size:
        return np.array([zeros, 0.0, 0.0, 0.0, 0.0, degrees.sum()])
    return np.array(
        [zeros, positive[0], positive.mean(), positive.std(), eigenvalues[-1], degrees.sum()]
    )


def spectra(job):
    root, ds, protein = job
    tables = []
    for level in range(1, 11):
        w = adjacency(root, ds, protein, level).astype(np.float64)
        w = (w + w.T) / 2
        full = descriptor(w)
        values = np.empty((len(w), 6))
        for i in range(len(w)):
            # Recompute degrees after removing the node and all incident edges.
            reduced = np.delete(np.delete(w, i, axis=0), i, axis=1)
            values[i] = np.abs(full - descriptor(reduced))
        tables.append(np.round(values, 6))
    return f"{ds}_{protein}_topo", np.hstack(tables)


def labels(path):
    values, mask = [], []
    for line in path.read_text().splitlines():
        try:
            values.append(float(line.split()[3]))
            mask.append(True)
        except (ValueError, IndexError):
            mask.append(False)
    return np.array(values), np.array(mask, dtype=bool)


def feature_path(root, ds, protein, kind, epsilon):
    code = f"{epsilon:.1f}".replace(".", "-")
    return (
        root
        / "EXP_RES"
        / ds
        / protein
        / "features"
        / kind
        / f"{protein}_dyn_trj_feature_{code}.csv"
    )


def prepare(root, out, cache, workers):
    out.mkdir(parents=True, exist_ok=True)
    schedules, data, jobs = {}, {}, []
    for ds in DATASETS:
        ids = sorted(
            p.name for p in (root / "EXP_RES" / ds).iterdir() if (p / "features/stats").is_dir()
        )
        grid = np.stack(
            [
                np.loadtxt(
                    root / "all_single_pcc_stats" / ds / f"{p}_all_single_pcc_stats.csv",
                    delimiter=",",
                    skiprows=1,
                )
                for p in ids
            ]
        )
        if grid.shape != (int(ds[:2]), 100, 10):
            raise ValueError((ds, grid.shape))
        data[ds + "_grid"] = grid
        schedules[ds] = {}
        for i, p in enumerate(ids):
            # Each of the ten coupling strengths is selected without the held-out protein.
            totals = np.nansum(np.delete(grid, i, axis=0), axis=0)
            schedules[ds][p] = ((np.nanargmax(totals, axis=0) + 1) / 10).tolist()
            jobs.append((root, ds, p))

    if cache is None:
        with ProcessPoolExecutor(workers) as pool:
            fresh = dict(pool.map(spectra, jobs))
    else:
        with np.load(cache) as arrays:
            fresh = dict(arrays)
    np.savez_compressed(out / "fresh.npz", **fresh)
    for _, ds, p in jobs:
        prefix = f"{ds}_{p}_"
        y, mask = labels(root / "code_data" / ds / f"{p}_ca.xyzb")
        data[prefix + "mask"] = mask
        data[prefix + "y"] = y

        def align(matrix, width):
            # Some input files already exclude rows without a B factor.
            if len(matrix) == len(mask):
                matrix = matrix[mask]
            if matrix.shape != (len(y), width) or not np.isfinite(matrix).all():
                raise ValueError((ds, p, matrix.shape, len(y)))
            return matrix

        data[prefix + "topo"] = align(fresh[prefix + "topo"], 60)
        stats = {}
        for j, values in enumerate(zip(*schedules[ds].values())):
            for e in sorted(set(values)):
                if e not in stats:
                    stats[e] = np.loadtxt(
                        feature_path(root, ds, p, "stats", e), delimiter=",", skiprows=1
                    )
                data[prefix + f"{j+1}_{e:.1f}"] = align(stats[e][:, 6 * j : 6 * (j + 1)], 6)
    np.savez_compressed(out / "inputs.npz", **data)
    (out / "folds.json").write_text(json.dumps(schedules, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Root with EXP_RES, Pcode, code_data and all_single_pcc_stats",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--spectra",
        type=Path,
        help="Reuse an existing fresh.npz instead of recalculating the spectra",
    )
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    prepare(args.source, args.output, args.spectra, args.workers)
