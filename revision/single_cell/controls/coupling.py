"""Summarize stored ML4 cross-validation scores for the three coupling grids."""

import argparse
import csv
import json
from pathlib import Path
import re
from statistics import mean
import sys
import tarfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from label_fractions.settings import DATASETS

TAG = "stats6_topo6_l10_pca30_ml4_scanpy_qc_hvg2000_pca30"


def partials(root, name):
    folder = root / name / TAG / "partial"
    if folder.is_dir():
        for f in sorted(folder.glob("*_eps*-0_*.json")):
            yield json.loads(f.read_text())
        return
    with tarfile.open(root / f"scrna_{name}__{TAG}.tar.gz") as archive:
        for member in archive:
            if member.isfile() and re.search(r"_eps\d+-0_.*\.json$", member.name):
                yield json.load(archive.extractfile(member))


def selected_scores(root, name):
    scores = {}
    for record in partials(root, name):
        grid = record["grid"][0]
        eps = float(grid["epsilon"])
        if eps in scores or set(grid["models"]) != {"LR", "SVM", "RF", "KNN"}:
            raise ValueError(f"{name}: invalid ML4 entry at epsilon {eps}")
        scores[eps] = max(
            model["balanced_accuracy_mean"] for model in grid["models"].values()
        )
    if set(scores) != set(range(1, 51)):
        raise ValueError(f"Expected 50 coupling strengths for {name}")
    return [
        max(score for eps, score in scores.items() if eps <= limit)
        for limit in (1, 10, 50)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archives",
        type=Path,
        required=True,
        help=f"Directory containing scrna_<dataset>__{TAG}.tar.gz or <dataset>/{TAG}/partial/",
    )
    parser.add_argument("--output", type=Path, required=True, help="Output directory")
    args = parser.parse_args()
    rows = {name: selected_scores(args.archives, name) for name in DATASETS}
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "coupling.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset", "eps1", "eps1_10", "eps1_50"])
        for dataset, scores in rows.items():
            writer.writerow([dataset, *scores])
        writer.writerow(["mean", *map(mean, zip(*rows.values()))])


if __name__ == "__main__":
    main()
