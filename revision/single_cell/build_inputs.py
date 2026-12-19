"""Rebuild preprocessed/ and topo_features/ from paired expression and label CSVs.

Both directories can be passed together to the two input preparation scripts
via --archives. The cell spectra use principal submatrices of the generator.
Computing all ten levels for large datasets can take considerable CPU time.
"""

import argparse
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

for name in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "OPENBLAS_NUM_THREADS",
):
    os.environ[name] = "1"

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scRNA import build_graph as bg
from label_fractions.settings import DATASETS


def prepare_expression(counts, folder, name):
    expr = pd.read_csv(counts / f"{name}_full_X.csv", index_col=0)
    labels = pd.read_csv(counts / f"{name}_full_labels.csv", dtype=str)
    if not np.array_equal(expr.columns.astype(str), labels["Sample Name"].to_numpy()):
        raise ValueError(f"{name}: expression columns must be in label order")
    matrix = expr.to_numpy(dtype=np.float32).T
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "expression.npz", matrix=matrix)
    meta = dict(n_cells=matrix.shape[0], n_genes=matrix.shape[1], dtype="float32")
    (folder / "meta.json").write_text(json.dumps(meta))
    with (folder / "labels.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["cell_id", "cell_type", "label"])
        writer.writerows(labels[["Sample Name", "Cell type", "Label"]].values)


def descriptor(a):
    # Preserve the sign and diagonal of the cell graph generator A - D.
    m = a + 1e-10 * np.eye(len(a))
    eig = np.linalg.eigvalsh(0.5 * (m + m.T))
    tol = 1e-8 * max(np.abs(eig).max(), 1.0)
    nz = eig[np.abs(eig) > tol]
    if not nz.size:
        return np.array([len(a)] + [np.nan] * 5)
    return np.array(
        [len(a) - nz.size, np.abs(nz).min(), nz.mean(), nz.std(), nz.max(), nz.sum()]
    )


def perturbations(path):
    a = np.load(path)
    full = descriptor(a)
    scores = np.empty((len(a), 6))
    for i in range(len(a)):
        keep = np.delete(np.arange(len(a)), i)
        scores[i] = np.abs(full - descriptor(a[np.ix_(keep, keep)]))
    return np.nan_to_num(scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--counts",
        type=Path,
        required=True,
        help="Directory containing <dataset>_full_X.csv and <dataset>_full_labels.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Directory for preprocessed/ and topo_features/",
    )
    parser.add_argument("--dataset", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--workers", type=int, default=2, help="Parallel graph levels")
    args = parser.parse_args()
    config = bg.load_yaml(
        Path(__file__).resolve().parents[2] / "scRNA/config_graph.yaml"
    )
    source = args.output / "preprocessed"
    target = args.output / "topo_features" / config["paths"]["topo_features_tag"]
    with ProcessPoolExecutor(args.workers) as pool:
        for name in args.dataset:
            prepare_expression(args.counts, source / name, name)
            with TemporaryDirectory(dir=args.output) as work:
                bg.process_slice(name, source, Path(work), config, ["euclidean"])
                paths = [
                    Path(work) / name / f"{name}_Aij_0-{i}.npy" for i in range(1, 11)
                ]
                spectra = np.hstack(list(pool.map(perturbations, paths)))
            (target / name).mkdir(parents=True, exist_ok=True)
            np.save(target / name / f"{name}_topo.npy", spectra)
            print(name, spectra.shape, flush=True)


if __name__ == "__main__":
    main()
