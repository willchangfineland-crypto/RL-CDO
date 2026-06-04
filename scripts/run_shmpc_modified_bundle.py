from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Run tuned SHMPC-mod A-E cases in isolated Julia processes.")
    parser.add_argument("--julia", default="julia", help="Julia executable.")
    parser.add_argument("--output-dir", type=Path, default=root / "outputs" / "shmpc_modified_cases_qualitative")
    parser.add_argument("--case", default="all", help="Single case A-E or all.")
    parser.add_argument("--skip-plots", action="store_true")
    return parser.parse_args()


def run(cmd: list[str], cwd: Path) -> None:
    print("running:", " ".join(map(str, cmd)), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    repo = root.parent
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.case.lower() == "all":
        cases = ["a", "b", "c", "d", "e"]
    else:
        cases = [args.case.lower()]

    for case in cases:
        run(
            [
                args.julia,
                f"--project={root / '.julia_env'}",
                str(root / "run_shmpc_modified_cases.jl"),
                f"--case={case}",
                f"--output-dir={output_dir}",
            ],
            cwd=repo,
        )

    if not args.skip_plots:
        run(
            [
                sys.executable,
                str(root / "scripts" / "plot_shmpc_case_ab.py"),
                "--input-dir",
                str(output_dir),
                "--output-dir",
                str(output_dir / "figures_ab"),
            ],
            cwd=repo,
        )
        run(
            [
                sys.executable,
                str(root / "scripts" / "plot_shmpc_case_cde.py"),
                "--input-dir",
                str(output_dir),
                "--output-dir",
                str(output_dir / "figures_cde"),
            ],
            cwd=repo,
        )
    print("done output_dir=", output_dir)


if __name__ == "__main__":
    main()
