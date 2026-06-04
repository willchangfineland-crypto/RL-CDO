from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
VARIANTS = (
    "full",
    "no_ispa",
    "no_cdo",
    "basic_cdo",
    "no_actor_critic",
    "no_saturation_smoothing",
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run paper RL-CDO ablation variants.")
    parser.add_argument("--case", default="A", help="Case selector passed to Julia runner.")
    parser.add_argument("--output-dir", default=str(ROOT / "outputs" / "paper_rl_cdo_ablation"))
    parser.add_argument("--julia", default="julia", help="Julia executable path or command.")
    parser.add_argument("--variants", nargs="*", default=list(VARIANTS))
    parser.add_argument(
        "--method-arg",
        action="append",
        default=[],
        help="Extra run_paper_rl_cdo_cases.jl override, e.g. --method-arg=cdo-lead-gain=0.4",
    )
    args = parser.parse_args()

    for variant in args.variants:
        out_dir = Path(args.output_dir) / variant
        cmd = [
            args.julia,
            "--project=.julia_env",
            str(ROOT / "run_paper_rl_cdo_cases.jl"),
            f"--case={args.case}",
            f"--variant={variant}",
            f"--output-dir={out_dir}",
        ]
        for item in args.method_arg:
            cmd.append(f"--{item}")
        print(" ".join(map(str, cmd)))
        ret = subprocess.call(cmd, cwd=ROOT)
        if ret != 0:
            return ret
    return 0


if __name__ == "__main__":
    sys.exit(main())
