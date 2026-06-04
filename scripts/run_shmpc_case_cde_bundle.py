from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Run tuned SHMPC Case C/D/E surrogate experiments.")
    parser.add_argument("--julia", default="julia", help="Julia executable.")
    parser.add_argument("--output-dir", type=Path, default=root / "outputs" / "shmpc_case_cde_tuned_final")
    parser.add_argument("--skip-plots", action="store_true")
    return parser.parse_args()


def run(cmd: list[str], cwd: Path) -> None:
    print("running=" + " ".join(str(x) for x in cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    project = root / ".julia_env"
    runner = root / "run_shmpc_case_cde.jl"
    args.output_dir.mkdir(parents=True, exist_ok=True)

    common = [
        args.julia,
        f"--project={project}",
        str(runner),
        f"--output-dir={args.output_dir}",
    ]
    runs = [
        common + ["--case=c", "--ceti-sigma-w-ms=1.0"],
        common + ["--case=d", "--ceti-sigma-w-ms=1.0"],
        common
        + [
            "--case=e",
            "--ceti-sigma-w-ms=0.5",
            "--deck-motion-scale=1.0",
            "--horizon-steps=75",
            "--terminal-weight=50000",
            "--input-weight=0.0",
            "--delta-weight=2.0",
            "--terminal-clearance-m=0.05",
            "--input-full-range-time-s=0.15",
        ],
    ]
    for cmd in runs:
        run(cmd, root)

    if not args.skip_plots:
        plotter = root / "scripts" / "plot_shmpc_case_cde.py"
        run([sys.executable, str(plotter), f"--input-dir={args.output_dir}"], root)


if __name__ == "__main__":
    main()
