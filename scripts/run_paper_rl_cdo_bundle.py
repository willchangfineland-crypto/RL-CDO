from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the independent paper RL-CDO GenHel controller on A-E cases.")
    parser.add_argument("--case", default="all", help="Case selector passed to run_paper_rl_cdo_cases.jl.")
    parser.add_argument("--variant", default="full", help="Controller variant, default: full.")
    parser.add_argument("--output-dir", default=str(ROOT / "outputs" / "paper_rl_cdo_full_ae"))
    parser.add_argument("--julia", default="julia", help="Julia executable path or command.")
    parser.add_argument("--theta-blend", type=float, default=None)
    parser.add_argument("--sat-smooth-k", type=float, default=None)
    parser.add_argument(
        "--method-arg",
        action="append",
        default=[],
        help="Extra run_paper_rl_cdo_cases.jl override, e.g. --method-arg=deck-guard-margin-m=0.8",
    )
    args = parser.parse_args()

    cmd = [
        args.julia,
        "--project=.julia_env",
        str(ROOT / "run_paper_rl_cdo_cases.jl"),
        f"--case={args.case}",
        f"--variant={args.variant}",
        f"--output-dir={args.output_dir}",
    ]
    if args.theta_blend is not None:
        cmd.append(f"--theta-blend={args.theta_blend}")
    if args.sat_smooth_k is not None:
        cmd.append(f"--sat-smooth-k={args.sat_smooth_k}")
    for item in args.method_arg:
        cmd.append(f"--{item}")

    print(" ".join(cmd))
    return subprocess.call(cmd, cwd=ROOT)


if __name__ == "__main__":
    sys.exit(main())
