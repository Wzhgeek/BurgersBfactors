"""Compute diffusion and signed Burgers residual features using the LOPO schedules."""

import argparse
import json
from pathlib import Path

from prepare import adjacency, feature_path
import numpy as np


def linear_trace(L, epsilon, nu, dt, dx, steps):
    # B = nu * D2 - epsilon * L, D2 uses periodic second differences.
    # For a unit input i, the self-response after k steps is [R(dt B)^k]_ii.
    # R(z) is the fourth order explicit RK polynomial used in the original code.
    # Evaluate this diagonal exactly in the eigenbasis of the symmetric matrix B.
    n = len(L)
    eye = np.eye(n)
    D2 = (np.roll(eye, 1, axis=0) + np.roll(eye, -1, axis=0) - 2 * eye) / (dx * dx)
    B = nu * D2 - epsilon * L
    if not np.allclose(B, B.T, rtol=0, atol=1e-13):
        raise ValueError("Graph operator is asymmetric")
    vals, Q = np.linalg.eigh(B)
    z = dt * vals
    R = 1 + z * (1 + z * (0.5 + z * (1 / 6 + z / 24)))
    if np.max(np.abs(R)) > 1 + 1e-10:
        raise ValueError("unstable RK4")
    trace = (Q * Q) @ np.power(R[:, None], steps[None, :])
    trace[:, 0] = 1
    if not np.isfinite(trace).all():
        raise ValueError("Nonfinite response")
    return trace


def summarize(tr):
    stats = np.column_stack(
        [tr.max(1), tr.min(1), tr.mean(1), tr.var(1), np.median(tr, axis=1), tr.std(1)]
    )
    # Match the ten significant digits used to store the Burgers features.
    return np.array([[float(f"{v:.10g}") for v in row] for row in stats])


def build_controls(root, inputs):
    schedules = json.loads((inputs / "folds.json").read_text())
    diffusion, residual = {}, {}
    for ds, folds in schedules.items():
        levels = [sorted(set(values)) for values in zip(*folds.values())]
        for p in folds:
            meta = json.loads(
                (root / "EXP_RES/Bfactor_result_holdout" / ds / p / "result.json").read_text()
            )
            steps = np.linspace(0, meta["n_steps"], 100, dtype=int)
            for level, candidates in enumerate(levels, 1):
                a = adjacency(root, ds, p, level)
                laplacian = np.diag(a.sum(axis=1)) - a
                for e in candidates:
                    path = feature_path(root, ds, p, "trj", e)
                    burgers = np.loadtxt(
                        path,
                        delimiter=",",
                        skiprows=1,
                        usecols=range(100 * (level - 1), 100 * level),
                    )
                    linear = linear_trace(laplacian, e, meta["nu"], meta["dt"], meta["dx"], steps)
                    key = f"{ds}_{p}_{level}_{e:.1f}"
                    if burgers.shape != linear.shape or not np.all(burgers[:, 0] == 1):
                        raise ValueError(key)
                    diffusion[key] = summarize(linear)
                    # Subtract paired trajectories before computing the six statistics.
                    residual[key] = summarize(burgers - linear)
    np.savez_compressed(inputs / "combined.npz", **diffusion)
    np.savez_compressed(inputs / "residual.npz", **residual)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Same archive as prepare.py")
    parser.add_argument(
        "--inputs",
        type=Path,
        required=True,
        help="Read folds.json and write both feature files here",
    )
    args = parser.parse_args()
    build_controls(args.source, args.inputs)
