"""Summarize Figures 2c and 2d, Tables S8-S15 and Sections S7.1-S7.2."""

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np


def write(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def test_summary(rows):
    """Each protein contributes one test PCC, including negative correlations."""
    groups = np.array([r["group"] for r in rows])
    size = np.array([int(r["n"]) for r in rows])
    pcc = np.array([float(r["test_pcc"]) for r in rows])
    eps = np.array([float(r["epsilon"]) for r in rows])
    model = np.array([r["model"] for r in rows])
    subsets = {g: groups == g for g in ("33small", "36med", "35large")}
    subsets["all"] = np.ones(len(rows), dtype=bool)
    subsets["33small_N>=10"] = subsets["33small"] & (size >= 10)
    subsets["all_N>=10"] = size >= 10
    subsets["all_N>=25"] = size >= 25
    for group, mask in subsets.items():
        selected = pcc[mask]
        scores = selected[np.isfinite(selected)]
        counts = Counter(model[mask])
        yield dict(
            group=group,
            representation=rows[0]["representation"],
            n=len(selected),
            valid=len(scores),
            mean_pcc=scores.mean(),
            sd_pcc=scores.std(ddof=1),
            negative=int((scores < 0).sum()),
            mean_nonnegative=scores[scores >= 0].mean(),
            pcc_vs_size=np.corrcoef(size, pcc)[0, 1] if group == "all" else "",
            mean_epsilon=eps[mask].mean(),
            sd_epsilon=eps[mask].std(ddof=1),
            at_maximum=int((eps[mask] == 10).sum()),
            **{m: counts[m] for m in ("RF", "RR", "SVR", "KNN")},
        )


def validation_ranges(folder, rows):
    """Maximize within each training grid before averaging across proteins."""
    regular = [r for r in rows if int(r["n"]) >= 10]
    with np.load(folder / "validation_pcc.npz") as archive:
        grid = np.stack([archive[r["protein"]] for r in regular])
    # Each of the 100 couplings has ten consecutive rows and four regressors.
    if grid.shape != (100, 1000, 4):
        raise ValueError(f"Unexpected validation grid in {folder}: {grid.shape}")
    grid = grid.reshape(len(regular), 100, 10, 4)
    for start, stop in ((0, 50), (50, 100), (0, 100)):
        best = np.nanmax(grid[:, start:stop], axis=(1, 2, 3))
        yield dict(
            representation=rows[0]["representation"],
            n=len(regular),
            epsilon_min=(start + 1) / 10,
            epsilon_max=stop / 10,
            mean_validation_pcc=best.mean(),
        )


def summarize(output: Path):
    tests, validation = [], []
    for name in ("Stats_1", "Trj_1"):
        folder = output / name
        with (folder / "per_protein.csv").open(encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        if len({r["protein"] for r in rows}) != 104 or len(rows) != 104:
            raise ValueError(f"Expected one row per protein in {folder}")
        tests.extend(test_summary(rows))
        validation.extend(validation_ranges(folder, rows))
    write(output / "single_level_summary.csv", tests)
    write(output / "validation_ranges.csv", validation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    summarize(parser.parse_args().output)
