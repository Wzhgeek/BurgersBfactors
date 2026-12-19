"""Fixed-ID lattice perturbations and the linear diffusion control."""

import ctypes
import subprocess
import sys
from pathlib import Path

import numpy as np


def build_solver(directory):
    source = Path(__file__).with_name("rk4.c")
    output = Path(directory) / "rk4.so"
    flags = ["-O3", "-ffp-contract=off", "-fPIC"]
    if sys.platform == "darwin":
        flags += ["-DACCELERATE_NEW_LAPACK", "-dynamiclib", "-framework", "Accelerate"]
        subprocess.run(["clang", *flags, source, "-o", output], check=True)
    else:
        subprocess.run(["cc", *flags, "-shared", source, "-lopenblas", "-o", output], check=True)
    lib = ctypes.CDLL(str(output.resolve()))
    f64 = np.ctypeslib.ndpointer(np.float64, flags=("C_CONTIGUOUS",))
    i32 = np.ctypeslib.ndpointer(np.int32, flags=("C_CONTIGUOUS",))
    lib.solve.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_double, f64, i32, i32, f64]
    lib.solve.restype = ctypes.c_int
    return lib


def precompute_laplacian(A: np.ndarray) -> np.ndarray:

    A_adj = A.copy()
    np.fill_diagonal(A_adj, 0.0)
    D = np.diag(A_adj.sum(axis=1))
    return D - A_adj


def extract_stats_features(trj: np.ndarray) -> np.ndarray:

    return np.column_stack(
        [
            trj.max(axis=1),
            trj.min(axis=1),
            trj.mean(axis=1),
            trj.var(axis=1),
            np.median(trj, axis=1),
            trj.std(axis=1),
        ]
    )


def resample_traj_time(trj: np.ndarray, n_saved: int, n_target: int, last_step: int) -> np.ndarray:
    if n_saved <= 0:
        raise ValueError("n_saved must be positive")
    if n_saved == n_target:
        return trj[:, :n_saved].copy()
    src_x = np.linspace(0, last_step, n_saved)
    dst_x = np.linspace(0, last_step, n_target)
    out = np.empty((trj.shape[0], n_target), dtype=np.float64)
    for i in range(trj.shape[0]):
        out[i] = np.interp(dst_x, src_x, trj[i, :n_saved])
    return out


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


def solve(lib, A, eps, perm, m=3000):
    n = len(A)
    L = precompute_laplacian(A)
    prev = np.empty(n, np.int32)
    prev[perm] = np.roll(perm, 1)
    nxt = np.empty(n, np.int32)
    nxt[perm] = np.roll(perm, -1)
    buf = np.empty((m + 1, n), np.float64)
    steps = lib.solve(n, m, eps, L, prev, nxt, buf)
    assert steps not in [0, -9999]
    return steps, buf[: abs(steps) + 1].T.copy()


def responses(lib, graph, eps, perm, compare_diffusion=False):
    stats, linear, steps = [], [], []
    for level in range(1, 11):
        A = np.load(graph / f"{graph.name}_Aij_0-{level}.npy")
        count, trace = solve(lib, A, eps, perm)
        steps.append(count)
        if count < 0:
            # All cells have at least one NaN in their stored traces.
            block = np.full((len(A), 6), np.nan)
        else:
            if count < 3000:
                trace = resample_traj_time(trace, count + 1, 3001, count)
            block = extract_stats_features(trace)
        stats.append(block)
        if compare_diffusion:
            if count != 3000 or not np.isfinite(block).all():
                raise ValueError("The paired control requires the full finite trajectory")
            L = precompute_laplacian(A)
            trace = linear_trace(L, eps, 0.001, 0.001, 1.0, np.arange(3001))
            if np.any(np.all(trace[:, :-1] <= 0.1, axis=0)):
                raise ValueError("The diffusion trajectory stopped early")
            linear.append(extract_stats_features(trace))
    return np.stack(stats, axis=1), np.stack(linear, axis=1) if linear else None, steps
