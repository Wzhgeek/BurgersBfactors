"""Assemble post-QC cell inputs from the original preprocessing and spectral archives."""

import argparse
import csv
import io
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sources import reader

import numpy as np

from settings import DATASETS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pcode",
        required=True,
        type=Path,
        help="Parent of scRNA/build_graph.py and scRNA/config_graph.yaml",
    )
    parser.add_argument(
        "--archives",
        required=True,
        type=Path,
        help="Directory with preprocessed/ and topo_features/ or their .tar.gz archives",
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.pcode.resolve()))
    from scRNA import build_graph as bg

    cfg = bg.load_yaml(args.pcode / "scRNA/config_graph.yaml")
    graph = cfg["graph"]
    tag = cfg["paths"]["topo_features_tag"]
    args.output.mkdir(parents=True, exist_ok=True)
    with (
        reader(args.archives, "preprocessed") as expression,
        reader(args.archives, "topo_features") as spectra,
    ):
        for name in DATASETS:
            labels = expression(f"{name}/labels.csv").decode("utf-8-sig")
            y = np.array(
                [row["label"] for row in csv.DictReader(io.StringIO(labels))], dtype=str
            )
            with np.load(io.BytesIO(expression(f"{name}/expression.npz"))) as data:
                matrix = data["matrix"].astype(float)
            qc, keep, _, _ = bg.apply_qc(matrix, bg.get_qc_cfg(graph))
            del matrix
            pc, _, _ = bg.compute_pca_coords(qc, bg.get_pca_cfg(graph))
            del qc
            raw = spectra(f"{tag}/{name}/{name}_topo.npy")
            topo = np.load(io.BytesIO(raw))
            if pc.shape != (len(keep), 30) or topo.shape != (len(keep), 60):
                raise ValueError(f"Inconsistent feature dimensions for {name}")
            np.savez_compressed(
                args.output / f"{name}.npz", pc=pc, topo=topo, y=y[keep], keep=keep
            )


if __name__ == "__main__":
    main()
