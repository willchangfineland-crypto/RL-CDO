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
        "--scan",
        default="p0",
        choices=("p0", "cdo", "actor", "all"),
        help="Candidate family: p0 guard/homing, cdo gain/disturbance, actor RBF/lr, or all.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run only the default candidate, useful for smoke testing the clean workspace.",
    )
    args = parser.parse_args()

    output_root = Path(args.output_root)
    p0_candidates = [
        {
            "name": "p0_default_guard_homing",
            "method_args": [
                "deck-guard-margin-m=0.85",
                "deck-guard-lookahead-s=0.65",
                "deck-guard-collective-gain=3.4",
                "deck-guard-sink-gain=0.75",
                "deck-guard-accel-gain=1.20",
                "deck-guard-sink-accel-gain=0.55",
                "deck-guard-accel-limit-mps2=3.0",
                "terminal-deck-guard-m=0.18",
                "deck-guard-ref-z-gain=0.70",
                "terminal-homing-window-s=1.75",
                "terminal-homing-pos-gain=1.35",
                "terminal-homing-vel-limit-mps=3.5",
            ],
        }
    ]
    cdo_candidates = []
    actor_candidates = []
    if not args.quick:
        for margin, lookahead, homing_gain in itertools.product([0.85, 1.05], [0.65, 0.80], [1.20, 1.55]):
            p0_candidates.append(
                {
                    "name": f"p0_guard_m{margin:.2f}_h{lookahead:.2f}_home{homing_gain:.2f}".replace(".", "p"),
                    "method_args": [
                        f"deck-guard-margin-m={margin}",
                        f"deck-guard-lookahead-s={lookahead}",
                        "deck-guard-collective-gain=3.8",
                        "deck-guard-sink-gain=0.85",
                        "deck-guard-accel-gain=1.45",
                        "deck-guard-sink-accel-gain=0.70",
                        "deck-guard-accel-limit-mps2=3.4",
                        "terminal-deck-guard-m=0.22",
                        "deck-guard-ref-z-gain=0.85",
                        f"terminal-homing-pos-gain={homing_gain}",
                        "terminal-homing-window-s=2.10",
                    ],
                }
            )
        for lead, follow, pos_lim, att_lim in itertools.product([0.32, 0.40, 0.50], [0.18, 0.24], [2.2, 2.8], [2.8, 3.6]):
            cdo_candidates.append(
                {
                    "name": f"cdo_l{lead:.2f}_f{follow:.2f}_pl{pos_lim:.1f}_al{att_lim:.1f}".replace(".", "p"),
                    "method_args": [
                        f"cdo-lead-gain={lead}",
                        f"cdo-follow-gain={follow}",
                        f"cdo-disturbance-limit-pos={pos_lim}",
                        f"cdo-disturbance-limit-att={att_lim}",
                        "cdo-prediction-feedback-gain=-0.35",
                    ],
                }
            )
        for width, actor_lr, critic_lr, weight_limit in itertools.product([0.95, 1.15, 1.35], [0.008, 0.012], [0.014, 0.018], [2.0, 2.5]):
            actor_candidates.append(
                {
                    "name": f"actor_w{width:.2f}_alr{actor_lr:.3f}_clr{critic_lr:.3f}_lim{weight_limit:.1f}".replace(".", "p"),
                    "method_args": [
                        f"rbf-width={width}",
                        f"actor-lr={actor_lr}",
                        f"critic-lr={critic_lr}",
                        f"weight-limit={weight_limit}",
                    ],
                }
            )
    candidates = []
    if args.scan in ("p0", "all"):
        candidates.extend(p0_candidates)
    if args.scan in ("cdo", "all"):
        candidates.extend(cdo_candidates or p0_candidates)
    if args.scan in ("actor", "all"):
        candidates.extend(actor_candidates or p0_candidates)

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
