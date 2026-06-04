from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Run RL-CDO safe-tracking GenHel deck-landing cases.")
    parser.add_argument("--julia", default="julia", help="Julia executable.")
    parser.add_argument("--output-dir", type=Path, default=root / "outputs" / "new_method_cases")
    parser.add_argument("--case", default="all", help="Single case A-E or all.")
    parser.add_argument("--variant", default="full", help="Ablation variant name.")
    parser.add_argument("--skip-summary", action="store_true")
    parser.add_argument(
        "--julia-arg",
        action="append",
        default=[],
        help="Extra --key=value argument forwarded to run_new_method_cases.jl. Repeat as needed.",
    )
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

    cmd = [
        args.julia,
        f"--project={root / '.julia_env'}",
        str(root / "run_new_method_cases.jl"),
        f"--case={args.case}",
        f"--variant={args.variant}",
        f"--output-dir={output_dir}",
        *args.julia_arg,
    ]
    run(cmd, cwd=repo)

    if not args.skip_summary:
        run(
            [
                sys.executable,
                str(root / "scripts" / "summarize_new_method_results.py"),
                "--input-root",
                str(output_dir),
            ],
            cwd=repo,
        )
    print("done output_dir=", output_dir)


if __name__ == "__main__":
    main()

