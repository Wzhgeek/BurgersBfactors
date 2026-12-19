"""Build the protein inputs from the benchmark files in this repository.

The graphs stage is inexpensive. Full also regenerates Burgers responses and
the single-level score grids used as inputs to the LOPO coupling schedules.
Outputs follow the same layout as the archived experiment inputs.
"""

import argparse
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

for name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[name] = "1"

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from src.step1_io import load_xyzb
from src.step1_distance import compute_filtration_thresholds, pairwise_distance_matrix
from src.step1_aij import compute_aij_matrix

GROUPS = ("33small", "36med", "35large")
REPAIR = {"1V05", "2EAQ", "1O08"}
PARTIAL = {"2R16", "2VYO", "3SEB"}


def graph_inputs(source):
    """Read all graph nodes. Keep the original LOPO target mask separately."""
    p = source.name[:4]
    if p not in (REPAIR | PARTIAL):
        return load_xyzb(source)
    # Some legacy whitespace-delimited records lost fields. Parse the fixed
    # PDB columns to recover their original coordinates and B factors.
    rows = []
    for line in (REPO / "protein" / f"{p}.pdb").read_text().splitlines():
        if (
            line.startswith(("ATOM  ", "HETATM"))
            and line[12:16].strip() == "CA"
            and line[16] in (" ", "A")
        ):
            rows.append(
                [float(line[a:b]) for a, b in ((30, 38), (38, 46), (46, 54), (60, 66))]
            )
    values = np.asarray(rows)
    if len(values) != len(source.read_text().splitlines()):
        raise ValueError(f"Unexpected PDB row count for {p}")
    return values[:, :3], values[:, 3]


def build_graphs(source, out):
    ds, p = source.parent.name, source.name[:4]
    xyz, y = graph_inputs(source)
    target = out / "code_data" / ds / source.name
    target.parent.mkdir(parents=True, exist_ok=True)
    if p in REPAIR:
        np.savetxt(target, np.column_stack((xyz, y)), fmt="%.3f %.3f %.3f %.2f")
    else:
        # Non-numeric B fields in the partial records mark rows omitted in
        # LOPO. Figure 2a has its own calcium mask and uses the graph labels.
        target.write_bytes(source.read_bytes())
    folder = out / "Pcode/result" / ds / p / "Aijandlabel"
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / f"{p}_label.npy", y)
    dist = pairwise_distance_matrix(xyz)
    # 1Q9B used run_step1.py's percentile over both directions. The other
    # structures used one distance per unordered pair.
    if p == "1Q9B":
        cuts = np.percentile(dist[dist > 0], np.linspace(5, 95, 10))
    else:
        cuts = compute_filtration_thresholds(dist, 10)[0]
    matrices = []
    for level, cut in enumerate(cuts, 1):
        a = compute_aij_matrix(np.where(dist <= cut, dist, 0.0), k=1)
        np.save(folder / f"{p}_Aij_0-{level}.npy", a)
        matrices.append(a)
    return y, matrices


def save_grid(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        path,
        values,
        delimiter=",",
        fmt="%.10g",
        comments="",
        header=",".join(f"L{i:02d}" for i in range(1, 11)),
    )


def simulate(job):
    from run import find_n_steps, _pick_best_regressor
    from src.features import simulate_trajectories
    from src.utils import load_yaml

    source, out = job
    ds, p = source.parent.name, source.name[:4]
    y, matrices = build_graphs(source, out)
    cfg = load_yaml(REPO / "config.yaml")
    models = {name: cfg["regressors"][name] for name in ("rf", "knn", "svr", "lr")}
    dt = nu = 0.001
    dx = 1.0
    steps = find_n_steps(matrices[4], nu, dt, dx, 0.1, len(y))
    if steps <= 0:
        raise ValueError(f"The reference trajectory did not reach the threshold: {p}")
    folder = out / "EXP_RES" / ds / p / "features"
    result = out / "EXP_RES/Bfactor_result_holdout" / ds / p
    names = {"stats": ("max", "min", "mean", "var", "median", "std"), "trj": range(100)}
    grids = {kind: np.empty((100, 10)) for kind in names}
    headers = {}
    for kind, cols in names.items():
        (folder / kind).mkdir(parents=True, exist_ok=True)
        headers[kind] = ",".join(
            f"L{level:02d}_{col}" for level in range(1, 11) for col in cols
        )
    for k in range(100):
        eps = (k + 1) / 10
        blocks = {"stats": [], "trj": []}
        for j, a in enumerate(matrices):
            trj, stats = simulate_trajectories(
                a, nu, eps, dt, dx, steps, len(y), n_sample_points=100
            )
            for kind, features in (("stats", stats), ("trj", trj)):
                blocks[kind].append(features)
                # Single-level descriptive analysis only. Figure 2a does
                # its own train-only selection in within_protein/run.py.
                score, _, _ = _pick_best_regressor(
                    models, features, y, 0.5 if p == "2OLX" else 0.2, 42, 0, False
                )
                grids[kind][k, j] = score
        tag = f"{eps:.1f}".replace(".", "-")
        for kind, parts in blocks.items():
            path = folder / kind / f"{p}_dyn_trj_feature_{tag}.csv"
            np.savetxt(
                path,
                np.hstack(parts),
                delimiter=",",
                header=headers[kind],
                comments="",
                fmt="%.10g",
            )
    for kind, grid in grids.items():
        save_grid(result / "all_score" / f"{p}_all_single_pcc_{kind}.csv", grid)
    # The archived LOPO grid for 2OLX used a single test residue. PCC
    # was undefined and its contribution to every grid total was zero.
    # The descriptive two-residue split above is for Figure 2b only.
    lo_grid = np.zeros_like(grids["stats"]) if p == "2OLX" else grids["stats"]
    save_grid(
        out / "all_single_pcc_stats" / ds / f"{p}_all_single_pcc_stats.csv", lo_grid
    )
    meta = dict(
        dataset=ds, pdb_id=p, n_atoms=len(y), n_steps=steps, nu=nu, dt=dt, dx=dx
    )
    (result / "result.json").write_text(json.dumps(meta, indent=2))
    return p


def summarize(out):
    summary = out / "EXP_RES/Result_single"
    summary.mkdir(parents=True, exist_ok=True)
    for ds in GROUPS:
        for kind in ("stats", "trj"):
            rows = []
            for source in members(ds):
                p = source.name[:4]
                base = out / "EXP_RES/Bfactor_result_holdout" / ds / p
                meta = json.loads((base / "result.json").read_text())
                grid = np.loadtxt(
                    base / "all_score" / f"{p}_all_single_pcc_{kind}.csv",
                    delimiter=",",
                    skiprows=1,
                )
                # The single-level reports break ties by level, then coupling.
                j, i = np.unravel_index(np.argmax(grid.T), grid.T.shape)
                rows.append(
                    dict(
                        Protein=p,
                        Atoms=meta["n_atoms"],
                        Epsilon=(i + 1) / 10,
                        Single_PCC=round(float(grid[i, j]), 4),
                    )
                )
            with (summary / f"{ds}_result_{kind}.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)


def members(ds):
    files = sorted((REPO / "code_data" / ds).glob("????_ca.xyzb"))
    if len(files) != int(ds[:2]):
        raise ValueError(
            f"Unexpected number of benchmark proteins in {ds}: {len(files)}"
        )
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="A separate generated-input directory, used as --source by the experiments",
    )
    parser.add_argument(
        "--stage",
        choices=("graphs", "full", "summary"),
        required=True,
        help="full includes graphs and summary. For per-protein jobs run summary once after all full jobs.",
    )
    parser.add_argument(
        "--protein", help="Optional PDB identifier for one graphs or full job"
    )
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    out = args.output.resolve()
    if out == REPO or (out / "Pcode/.git").exists():
        parser.error("Use a separate output directory, e.g. result/revision/inputs")
    jobs = [
        (f, out)
        for ds in GROUPS
        for f in members(ds)
        if not args.protein or f.name[:4] == args.protein.upper()
    ]
    if not jobs or (args.stage == "summary" and args.protein):
        parser.error("Select a benchmark PDB identifier for graphs or full only")
    if args.stage == "graphs":
        count = sum(len(build_graphs(f, out)[0]) for f, _ in jobs)
        print(f"{len(jobs)} proteins, {count} nodes, {10*len(jobs)} graphs")
        return
    if args.stage == "full":
        with ProcessPoolExecutor(args.workers) as pool:
            for name in pool.map(simulate, jobs):
                print(name, flush=True)
    if not args.protein:
        summarize(out)


if __name__ == "__main__":
    main()
