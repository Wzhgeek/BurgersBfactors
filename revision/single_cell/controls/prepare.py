"""Rebuild the fixed Euclidean cell graphs from preprocessed expression and PC settings."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sources import reader


DATASETS = {"GSE45719": 1, "GSE75748cell": 12, "GSE75748time": 43}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pcode",
        type=Path,
        required=True,
        help="Directory containing scRNA/build_graph.py and scRNA/config_graph.yaml",
    )
    parser.add_argument(
        "--archives",
        type=Path,
        required=True,
        help="Directory with preprocessed/ and topo_features/ or their .tar.gz archives",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Data root for run.py"
    )
    parser.add_argument(
        "--dataset", choices=list(DATASETS), nargs="+", default=list(DATASETS)
    )
    args = parser.parse_args()
    sys.path.insert(0, str(args.pcode.resolve()))
    from scRNA import build_graph as bg

    config = bg.load_yaml(args.pcode / "scRNA/config_graph.yaml")
    inputs = args.output / "inputs"
    graphs = args.output / "graphs"
    graphs.mkdir(parents=True, exist_ok=True)
    with (
        reader(args.archives, "preprocessed") as expression,
        reader(args.archives, "topo_features") as spectra,
    ):
        for name in args.dataset:
            data = inputs / name
            data.mkdir(parents=True, exist_ok=True)
            for filename in ("expression.npz", "labels.csv", "meta.json"):
                raw = expression(f"{name}/{filename}")
                (data / filename).write_bytes(raw)
            raw = spectra(
                f"{config['paths']['topo_features_tag']}/{name}/{name}_topo.npy"
            )
            (data / "topo.npy").write_bytes(raw)
            bg.process_slice(name, inputs, graphs, config, ["euclidean"])


if __name__ == "__main__":
    main()
