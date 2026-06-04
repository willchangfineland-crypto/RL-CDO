from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Run forecast-error-aware SHMPC-mod cases.")
    parser.add_argument("--julia", default="julia", help="Julia executable.")
    parser.add_argument("--output-dir", type=Path, default=root / "outputs" / "shmpc_forecast_tube_cases")
    parser.add_argument("--case", default="a", help="Single case A-E or all.")
    parser.add_argument("--skip-plots", action="store_true")
    parser.add_argument("--forecast-tube-mode", default="fixed_tube", choices=["fixed_tube", "timevarying_tube"])
    parser.add_argument("--forecast-source", default="manual_envelope")
    parser.add_argument("--forecast-confidence-scale", type=float, default=1.0)
    parser.add_argument("--forecast-position-bounds-m", default="0.02,0.02,0.03")
    parser.add_argument("--forecast-velocity-bounds-mps", default="0.02,0.02,0.03")
    parser.add_argument("--forecast-attitude-bounds-rad", default="0.001,0.001,0.001")
    parser.add_argument("--forecast-angular-rate-bounds-radps", default="0.002,0.002,0.002")
    parser.add_argument("--forecast-growth-model", default="constant")
    parser.add_argument("--forecast-abort-if-terminal-empty", default="true")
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

    cases = ["a", "b", "c", "d", "e"] if args.case.lower() == "all" else [args.case.lower()]
    forecast_args = [
        "--forecast-tube-enabled=true",
        f"--forecast-tube-mode={args.forecast_tube_mode}",
        f"--forecast-source={args.forecast_source}",
        f"--forecast-confidence-scale={args.forecast_confidence_scale}",
        f"--forecast-position-bounds-m={args.forecast_position_bounds_m}",
        f"--forecast-velocity-bounds-mps={args.forecast_velocity_bounds_mps}",
        f"--forecast-attitude-bounds-rad={args.forecast_attitude_bounds_rad}",
        f"--forecast-angular-rate-bounds-radps={args.forecast_angular_rate_bounds_radps}",
        f"--forecast-growth-model={args.forecast_growth_model}",
        f"--forecast-abort-if-terminal-empty={args.forecast_abort_if_terminal_empty}",
    ]

    for case in cases:
        run(
            [
                args.julia,
                f"--project={root / '.julia_env'}",
                str(root / "run_shmpc_modified_cases.jl"),
                f"--case={case}",
                f"--output-dir={output_dir}",
                *forecast_args,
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
