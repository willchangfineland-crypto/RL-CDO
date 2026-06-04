from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Run SHMPC Case A/B and generate figures.")
    parser.add_argument("--case", default="both", choices=["A", "B", "both", "a", "b"])
    parser.add_argument("--paper-grid", action="store_true")
    parser.add_argument("--dt", type=float, default=None)
    parser.add_argument("--horizon-steps", type=int, default=None)
    parser.add_argument("--terminal-weight", type=float, default=None)
    parser.add_argument("--input-weight", type=float, default=None)
    parser.add_argument("--delta-weight", type=float, default=None)
    parser.add_argument("--output-dir", type=Path, default=root / "outputs" / "shmpc_case_ab")
    parser.add_argument("--julia", default="julia")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    runner = root / "run_shmpc_case_ab.jl"
    plotter = root / "scripts" / "plot_shmpc_case_ab.py"

    julia_cmd = [
        args.julia,
        "--project=.julia_env",
        str(runner),
        f"--case={args.case}",
        f"--output-dir={args.output_dir}",
    ]
    if args.paper_grid:
        julia_cmd.append("--paper-grid")
    if args.dt is not None:
        julia_cmd.append(f"--dt={args.dt}")
    if args.horizon_steps is not None:
        julia_cmd.append(f"--horizon-steps={args.horizon_steps}")
    if args.terminal_weight is not None:
        julia_cmd.append(f"--terminal-weight={args.terminal_weight}")
    if args.input_weight is not None:
        julia_cmd.append(f"--input-weight={args.input_weight}")
    if args.delta_weight is not None:
        julia_cmd.append(f"--delta-weight={args.delta_weight}")

    print("running_julia", " ".join(map(str, julia_cmd)))
    subprocess.run(julia_cmd, cwd=root, check=True)

    plot_cmd = [
        sys.executable,
        str(plotter),
        f"--input-dir={args.output_dir}",
        f"--output-dir={args.output_dir / 'figures'}",
    ]
    print("running_plotter", " ".join(map(str, plot_cmd)))
    subprocess.run(plot_cmd, cwd=root, check=True)


if __name__ == "__main__":
    main()
