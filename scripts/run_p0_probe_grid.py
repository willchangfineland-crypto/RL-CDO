from __future__ import annotations

import argparse
import itertools
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def run(cmd: list[str]) -> int:
    print(" ".join(cmd), flush=True)
    return subprocess.call(cmd, cwd=ROOT)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run a small P0 probe grid for independent RL-CDO deck margin and A/B terminal error."
    )
    parser.add_argument("--case", default="all", help="A, B, C, D, E, or all.")
    parser.add_argument("--output-root", default=str(ROOT / "outputs" / "paper_rl_cdo_p0_probe_grid"))
    parser.add_argument("--julia", default="julia", help="Julia executable forwarded through PATH.")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run only the default candidate, useful for smoke testing the clean workspace.",
    )
    args = parser.parse_args()

    output_root = Path(args.output_root)
    candidates = [
        {
            "name": "default_guard",
            "method_args": [
                "deck-guard-margin-m=0.65",
                "deck-guard-lookahead-s=0.45",
                "deck-guard-collective-gain=2.8",
                "deck-guard-sink-gain=0.55",
            ],
        }
    ]
    if not args.quick:
        for margin, lookahead, cdo_lead in itertools.product([0.65, 0.85], [0.45, 0.60], [0.30, 0.42]):
            candidates.append(
                {
                    "name": f"guard_m{margin:.2f}_h{lookahead:.2f}_cdo{cdo_lead:.2f}".replace(".", "p"),
                    "method_args": [
                        f"deck-guard-margin-m={margin}",
                        f"deck-guard-lookahead-s={lookahead}",
                        "deck-guard-collective-gain=3.2",
                        "deck-guard-sink-gain=0.65",
                        f"cdo-lead-gain={cdo_lead}",
                    ],
                }
            )

    for candidate in candidates:
        out_dir = output_root / candidate["name"]
        cmd = [
            sys.executable,
            str(ROOT / "scripts" / "run_paper_rl_cdo_bundle.py"),
            f"--case={args.case}",
            "--variant=full",
            f"--output-dir={out_dir}",
            f"--julia={args.julia}",
        ]
        for item in candidate["method_args"]:
            cmd.extend(["--method-arg", item])
        ret = run(cmd)
        if ret != 0:
            return ret
        summary = out_dir / "summary.csv"
        ret = run(
            [
                sys.executable,
                str(ROOT / "scripts" / "summarize_paper_rl_cdo_results.py"),
                str(out_dir),
                "--csv",
                str(summary),
            ]
        )
        if ret != 0:
            return ret

    return 0


if __name__ == "__main__":
    sys.exit(main())
