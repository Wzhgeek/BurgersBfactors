"""Compute the ten dynamics blocks for fixed.py (fixed) or control.py (unit).
Build the library with nvcc -O3 -arch=sm_86 -shared -Xcompiler -fPIC rk4.cu -lcublas -o rk4.so
"""

import argparse
from settings import CONFIG, DATASETS
import ctypes as ct
import time
import sys
from tempfile import TemporaryDirectory
from pathlib import Path
from scipy.spatial.distance import pdist, squareform
import numpy as np


def run(name, args, lib):
    dest = args.output / f"{name}.npz"
    eps = CONFIG[name][0] if args.mode == "fixed" else 1
    if (
        args.mode == "fixed"
        and name in ("GSE75748cell", "GSE75748time")
        and args.responses
    ):
        blocks = sorted((args.responses / name / f"eps{eps}").glob("seed0_L*.npz"))
        if len(blocks) != 10:
            raise ValueError(f"{name} requires ten original-order responses")
        dyn = np.hstack([np.load(f)["stats"] for f in blocks])
        np.savez_compressed(
            dest, dyn=dyn, epsilon=eps, steps=[int(np.load(f)["steps"]) for f in blocks]
        )
        return
    if args.mode == "fixed" and name in ("GSE75748cell", "GSE75748time"):
        # These two datasets used the original-order CPU simulations.
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "controls"))
        from dynamics import build_solver, responses

        n = len(np.load(args.inputs / dest.name)["pc"])
        with TemporaryDirectory() as directory:
            solver = build_solver(directory)
            stats, _, steps = responses(solver, args.graphs / name, eps, np.arange(n))
        np.savez_compressed(dest, dyn=stats.reshape(n, 60), epsilon=eps, steps=steps)
        return
    z = np.load(args.inputs / dest.name)
    pc = z["pc"]
    n = len(pc)
    d = pdist(pc)
    dist = squareform(d)
    blocks = []
    steps = []
    for j, cut in enumerate(np.percentile(d[d > 0], np.linspace(5, 95, 10))):
        start = time.monotonic()
        scale = np.median(d[(d > 0) & (d <= cut)])
        adj = np.where((dist <= cut) & (dist > 0), np.exp(-dist / scale), 0.0)
        buf = np.empty((3001, n), np.float64)
        end = lib.solve(n, 3000, adj.astype(np.float32), adj.sum(1), buf, eps)
        if end in (-1, 0):
            raise RuntimeError("GPU error")
        if end < 0:
            stats = np.full((n, 6), np.nan)
        else:
            x = buf[: end + 1].T.copy()
            if end < 3000:
                src = np.arange(end + 1)
                dst = np.linspace(0, end, 3001)
                x = np.stack([np.interp(dst, src, r) for r in x])
            with np.errstate(all="ignore"):
                stats = np.column_stack(
                    [
                        x.max(1),
                        x.min(1),
                        x.mean(1),
                        x.var(1),
                        np.median(x, axis=1),
                        x.std(1),
                    ]
                )
        steps.append(end)
        blocks.append(stats)
        print(
            name,
            eps,
            j + 1,
            end,
            int(np.isfinite(stats).sum()),
            "sec",
            round(time.monotonic() - start, 2),
            flush=True,
        )
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, dyn=np.hstack(blocks), epsilon=eps, steps=steps)
    tmp.replace(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs",
        type=Path,
        required=True,
        help="Dataset NPZ files with the 30 PC coordinates pc",
    )
    parser.add_argument("--mode", choices=["fixed", "unit"], required=True)
    parser.add_argument("--library", type=Path, required=True, help="Path to rk4.so")
    parser.add_argument(
        "--responses",
        type=Path,
        help="Original seed0 response directory for the two GSE75748 datasets in fixed mode",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Use separate directories for fixed and unit modes",
    )
    parser.add_argument(
        "--graphs",
        type=Path,
        help="Graph directory from controls/prepare.py for both GSE75748 datasets",
    )
    args = parser.parse_args()
    if args.mode == "fixed" and not (args.responses or args.graphs):
        parser.error(
            "Fixed coupling requires --graphs or archived --responses for both GSE75748 datasets."
        )
    args.output.mkdir(parents=True, exist_ok=True)
    lib = ct.CDLL(str(args.library.resolve()))
    f64 = np.ctypeslib.ndpointer(np.float64, flags=("C_CONTIGUOUS",))
    f32 = np.ctypeslib.ndpointer(np.float32, flags=("C_CONTIGUOUS",))
    lib.solve.argtypes = [ct.c_int, ct.c_int, f32, f64, f64, ct.c_double]
    lib.solve.restype = ct.c_int

    for name in DATASETS:
        run(name, args, lib)
