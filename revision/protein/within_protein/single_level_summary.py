"""Size and coupling-range summaries for SI Sections S7.1 and S7.2.

These are descriptive statistics for the original single-level scores in
Figure 2b. They are separate from the training-only selection in run.py.
"""

import argparse
from pathlib import Path
import csv
import numpy as np

GROUPS = ("33small", "36med", "35large")


def summarize(source, kind):
    rows = []
    all_sizes = []
    grids = []
    for g in GROUPS:
        path = source / "Result_single" / f"{g}_result_{kind}.csv"
        with path.open(encoding="utf-8-sig") as stream:
            entries = [r for r in csv.DictReader(stream) if len(r["Protein"]) == 4]
        if len(entries) != int(g[:2]):
            raise ValueError(f"Unexpected protein count in {path}")
        # The final summary includes the separate two-residue holdout for
        # 2OLX. Do not substitute the earlier grid for that short protein.
        values = []
        for r in entries:
            p = r["Protein"]
            n = int(r["Atoms"])
            values.append((n, float(r["Single_PCC"]), float(r["Epsilon"])))
            if n >= 10:
                path = (
                    source
                    / "Bfactor_result_holdout"
                    / g
                    / p
                    / "all_score"
                    / f"{p}_all_single_pcc_{kind}.csv"
                )
                grid = np.genfromtxt(path, delimiter=",", skip_header=1)
                if grid.shape != (100, 10):
                    raise ValueError(path)
                grids.append([np.nanmax(part) for part in (grid[:50], grid[50:], grid)])
        all_sizes.extend(values)
        n, pcc, eps = np.array(values).T
        rows.append(
            dict(
                group=g,
                representation=kind,
                n=len(values),
                mean_pcc=pcc.mean(),
                mean_epsilon=eps.mean(),
                sd_epsilon=eps.std(ddof=1),
                at_maximum=int((eps == 10).sum()),
            )
        )
        if g == "33small":
            rows.append(
                dict(
                    group="33small_N>=10",
                    representation=kind,
                    n=int((n >= 10).sum()),
                    mean_pcc=pcc[n >= 10].mean(),
                )
            )
    n, pcc, _ = np.array(all_sizes).T
    for size in (0, 10, 25):
        valid = n >= size
        rows.append(
            dict(
                group="all" if size == 0 else f"all_N>={size}",
                representation=kind,
                n=int(valid.sum()),
                mean_pcc=pcc[valid].mean(),
            )
        )
        if size == 0:
            rows[-1]["pcc_vs_size"] = np.corrcoef(n, pcc)[0, 1]
    for label, score in zip(
        ("0.1-5.0", "5.1-10.0", "0.1-10.0"), np.mean(grids, axis=0)
    ):
        rows.append(
            dict(
                group="all_N>=10",
                representation=kind,
                epsilon_range=label,
                n=len(grids),
                mean_pcc=score,
            )
        )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Root with EXP_RES/Result_single and EXP_RES/Bfactor_result_holdout",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = [
        row
        for kind in ("stats", "trj")
        for row in summarize(args.source / "EXP_RES", kind)
    ]
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "single_level_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "group",
                "representation",
                "n",
                "epsilon_range",
                "mean_pcc",
                "pcc_vs_size",
                "mean_epsilon",
                "sd_epsilon",
                "at_maximum",
            ],
        )
        w.writeheader()
        w.writerows(rows)
