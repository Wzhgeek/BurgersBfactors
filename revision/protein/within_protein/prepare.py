"""Pack the original within-protein labels and response statistics for Figure 2a.

Use the same source root as cross_protein/prepare.py. Each output array x is
indexed by coupling (outer), level (inner), residue and response statistic.
"""

import argparse
from pathlib import Path
import numpy as np


def pack(root, out, group, p):
    labels = root / "Pcode/result" / group / p / "Aijandlabel" / f"{p}_label.npy"
    y = np.load(labels).reshape(-1)
    base = root / "EXP_RES" / group / p / "features/stats"
    if not np.isfinite(y).all():
        raise ValueError(labels)
    blocks = []
    for i in range(1, 101):
        tag = f"{i/10:.1f}".replace(".", "-")
        path = base / f"{p}_dyn_trj_feature_{tag}.csv"
        a = np.loadtxt(path, delimiter=",", skiprows=1)
        if (
            a.shape != (len(y), 60)
            or not np.isfinite(a).all()
            or not np.all(a[:, ::6] == 1)
        ):
            raise ValueError(path)
        blocks.append(a.reshape(len(y), 10, 6))
    x = np.stack(blocks).transpose(0, 2, 1, 3).reshape(1000, len(y), 6)
    np.savez_compressed(out / f"{p}.npz", x=x, y=y)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Root containing Pcode/result and EXP_RES",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Directory for per-protein arrays"
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for group in ("33small", "36med", "35large"):
        ids = sorted(
            path.name
            for path in (args.source / "Pcode/result" / group).iterdir()
            if (path / "Aijandlabel" / f"{path.name}_label.npy").exists()
        )
        if len(ids) != int(group[:2]):
            raise ValueError(f"Unexpected protein count for {group}: {len(ids)}")
        for protein in ids:
            pack(args.source, args.output, group, protein)
