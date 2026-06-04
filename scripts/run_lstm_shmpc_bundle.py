from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def run(cmd: list[str], cwd: Path) -> None:
    print("running", " ".join(str(part) for part in cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Run the LSTM-enhanced SHMPC export/train/eval workflow.")
    parser.add_argument(
        "--stage",
        choices=["export", "train", "rollout", "compare", "all"],
        default="all",
    )
    parser.add_argument("--julia", default="julia")
    parser.add_argument("--case", default="all")
    parser.add_argument("--mode", default="all")
    parser.add_argument("--include-e", action="store_true")
    parser.add_argument("--replay-benchmark", action="store_true")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=root / "outputs" / "lstm_shmpc_dataset",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=root / "outputs" / "lstm_shmpc_dataset" / "manifest.json",
    )
    parser.add_argument(
        "--predictor-output-dir",
        type=Path,
        default=root / "outputs" / "lstm_shmpc_predictor" / "default",
    )
    parser.add_argument(
        "--integration-config",
        type=Path,
        default=root / "configs" / "lstm_shmpc_integration.json",
    )
    parser.add_argument(
        "--training-config",
        type=Path,
        default=root / "configs" / "lstm_shmpc_training.json",
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=root / "outputs" / "lstm_shmpc",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    project = root / ".julia_env"
    export_script = root / "export_lstm_shmpc_dataset.jl"
    rollout_script = root / "run_lstm_shmpc_cases.jl"
    compare_script = root / "scripts" / "make_lstm_shmpc_comparison.py"
    train_module = "predictor.deck_lstm.train"

    if args.stage in ("export", "all"):
        export_cmd = [
            args.julia,
            f"--project={project}",
            str(export_script),
            f"--output-dir={args.dataset_dir}",
        ]
        if args.replay_benchmark:
            export_cmd.append("--replay-benchmark")
        if args.include_e:
            export_cmd.append("--include-e")
        run(export_cmd, root)

    if args.stage in ("train", "all"):
        train_cmd = [
            sys.executable,
            "-m",
            train_module,
            "--manifest",
            str(args.manifest),
            "--output-dir",
            str(args.predictor_output_dir),
            "--config",
            str(args.training_config),
            "--device",
            args.device,
            "--save-dataset-bundle",
        ]
        if args.epochs is not None:
            train_cmd.extend(["--epochs", str(args.epochs)])
        run(train_cmd, root)

    if args.stage in ("rollout", "all"):
        checkpoint = args.predictor_output_dir / "best_model.pt"
        rollout_cmd = [
            args.julia,
            f"--project={project}",
            str(rollout_script),
            f"--case={args.case}",
            f"--mode={args.mode}",
            f"--integration-config={args.integration_config}",
            f"--output-root={args.output_root}",
            f"--checkpoint={checkpoint}",
        ]
        if args.include_e:
            rollout_cmd.append("--include-e")
        run(rollout_cmd, root)

    if args.stage in ("compare", "all"):
        compare_cmd = [
            sys.executable,
            str(compare_script),
            "--current-ab-dir",
            str(root / "outputs" / "shmpc_case_ab"),
            "--current-cde-dir",
            str(root / "outputs" / "shmpc_case_cde_tuned_final"),
            "--lstm-root",
            str(args.output_root),
            "--output-dir",
            str(args.output_root / "comparison"),
        ]
        run(compare_cmd, root)


if __name__ == "__main__":
    main()
