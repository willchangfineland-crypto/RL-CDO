from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


VARIANTS = [
    "full",
    "no_ispa",
    "no_cdo",
    "basic_do",
    "no_predictor_in_cdo",
    "no_actor_critic",
    "no_saturation_smoothing",
    "no_velocity_constraints",
]


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Run RL-CDO safe-tracking ablation suite.")
    parser.add_argument("--julia", default="julia", help="Julia executable.")
    parser.add_argument("--output-root", type=Path, default=root / "outputs" / "new_method_ablation")
    parser.add_argument("--case", default="all", help="Single case A-E or all.")
    parser.add_argument("--variant", action="append", choices=VARIANTS, help="Variant to run. Repeatable.")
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
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    variants = args.variant or VARIANTS

    for variant in variants:
        run(
            [
                sys.executable,
                str(root / "scripts" / "run_new_method_bundle.py"),
                "--julia",
                args.julia,
                "--case",
                args.case,
                "--variant",
                variant,
                "--output-dir",
                str(output_root / variant),
                "--skip-summary",
                *sum((["--julia-arg", item] for item in args.julia_arg), []),
            ],
            cwd=repo,
        )

    run(
        [
            sys.executable,
            str(root / "scripts" / "summarize_new_method_results.py"),
            "--input-root",
            str(output_root),
        ],
        cwd=repo,
    )
    print("done output_root=", output_root)


if __name__ == "__main__":
    main()

