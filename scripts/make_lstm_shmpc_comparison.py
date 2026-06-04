from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from statistics import median


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Compare current SHMPC outputs with LSTM-SHMPC rollouts.")
    parser.add_argument("--current-ab-dir", type=Path, default=root / "outputs" / "shmpc_case_ab")
    parser.add_argument("--current-cde-dir", type=Path, default=root / "outputs" / "shmpc_case_cde_tuned_final")
    parser.add_argument("--lstm-root", type=Path, default=root / "outputs" / "lstm_shmpc")
    parser.add_argument("--output-dir", type=Path, default=root / "outputs" / "lstm_shmpc" / "comparison")
    return parser.parse_args()


def parse_value(text: str):
    value = text.strip()
    lower = value.lower()
    if lower == "true":
        return True
    if lower == "false":
        return False
    try:
        return float(value)
    except ValueError:
        return value


def parse_metadata(path: Path) -> dict[str, object]:
    data: dict[str, object] = {}
    current_block = ""
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.rstrip()
        if not line:
            continue
        if line.endswith(":") and "=" not in line:
            current_block = line[:-1].strip()
            continue
        if current_block and raw_line.startswith("  ") and "=" in line:
            key, value = line.split("=", 1)
            data[f"{current_block}.{key.strip()}"] = parse_value(value)
            continue
        if current_block and not raw_line.startswith("  "):
            current_block = ""
        if "=" in line:
            key, value = line.split("=", 1)
            data[key.strip()] = parse_value(value)
    return data


def load_timeseries_metrics(path: Path) -> dict[str, float]:
    if not path.is_file():
        return {"solver_time_median_s": math.nan, "solver_time_worst_s": math.nan}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        solver_times = []
        for row in reader:
            try:
                value = float(row["solver_time_s"])
            except Exception:
                continue
            if math.isfinite(value):
                solver_times.append(value)
    return {
        "solver_time_median_s": median(solver_times) if solver_times else math.nan,
        "solver_time_worst_s": max(solver_times) if solver_times else math.nan,
    }


def collect_record(mode: str, case_name: str, metadata_path: Path, csv_path: Path) -> dict[str, object] | None:
    if not metadata_path.is_file():
        return None
    meta = parse_metadata(metadata_path)
    csv_metrics = load_timeseries_metrics(csv_path)
    x_err = float(meta.get("terminal_errors.X_m", math.nan))
    y_err = float(meta.get("terminal_errors.Y_m", math.nan))
    z_err = float(meta.get("terminal_errors.Z_m", math.nan))
    translational_norm = math.sqrt(x_err**2 + y_err**2 + z_err**2) if all(
        math.isfinite(v) for v in (x_err, y_err, z_err)
    ) else math.nan
    feasible_fraction = float(meta.get("feasible_fraction", meta.get("success", math.nan)))
    min_deck_margin_m = float(meta.get("min_deck_margin_m", math.nan))
    constraint_violation_count = float(meta.get("constraint_violation_count", 0.0))
    raw_success = meta.get("success", None)
    if raw_success is not None:
        success = bool(raw_success)
    elif math.isfinite(feasible_fraction):
        success = feasible_fraction >= 0.999 and (
            not math.isfinite(min_deck_margin_m) or min_deck_margin_m >= -1.0e-6
        )
    else:
        success = True
    if isinstance(feasible_fraction, float) and not math.isfinite(feasible_fraction):
        feasible_fraction = 1.0 if success else math.nan
    return {
        "mode": mode,
        "case_name": case_name,
        "metadata_path": str(metadata_path),
        "csv_path": str(csv_path),
        "success": success,
        "feasible_fraction": feasible_fraction,
        "min_deck_margin_m": min_deck_margin_m,
        "constraint_violation_count": constraint_violation_count,
        "terminal_x_m": x_err,
        "terminal_y_m": y_err,
        "terminal_z_m": z_err,
        "terminal_trans_error_norm_m": translational_norm,
        "solver_time_median_s": float(meta.get("median_solver_time_s", csv_metrics["solver_time_median_s"])),
        "solver_time_worst_s": float(meta.get("worst_solver_time_s", csv_metrics["solver_time_worst_s"])),
    }


def maybe_make_plots(output_dir: Path, records: list[dict[str, object]]) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return

    grouped: dict[str, list[dict[str, object]]] = {}
    for record in records:
        grouped.setdefault(str(record["case_name"]), []).append(record)

    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    for case_name, items in grouped.items():
        items.sort(key=lambda item: str(item["mode"]))
        labels = [str(item["mode"]) for item in items]
        terminal = [float(item["terminal_trans_error_norm_m"]) for item in items]
        feasible = [float(item["feasible_fraction"]) for item in items]
        plt.figure(figsize=(8, 4))
        ax1 = plt.subplot(1, 2, 1)
        ax1.bar(labels, terminal, color="#3f7fbf")
        ax1.set_title(f"Case {case_name} terminal norm")
        ax1.set_ylabel("m")
        ax1.tick_params(axis="x", rotation=20)
        ax2 = plt.subplot(1, 2, 2)
        ax2.bar(labels, feasible, color="#4a9f6d")
        ax2.set_title(f"Case {case_name} feasible fraction")
        ax2.set_ylim(0.0, 1.05)
        ax2.tick_params(axis="x", rotation=20)
        plt.tight_layout()
        plt.savefig(figures_dir / f"case_{case_name.lower()}_comparison.png", dpi=180)
        plt.close()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []

    for case_name in ("A", "B"):
        suffix = case_name.lower()
        record = collect_record(
            "current_as_is",
            case_name,
            args.current_ab_dir / f"case_{suffix}_metadata.txt",
            args.current_ab_dir / f"case_{suffix}_timeseries.csv",
        )
        if record:
            records.append(record)

    for case_name in ("C", "D"):
        suffix = case_name.lower()
        record = collect_record(
            "current_as_is",
            case_name,
            args.current_cde_dir / f"case_{suffix}_metadata.txt",
            args.current_cde_dir / f"case_{suffix}_timeseries.csv",
        )
        if record:
            records.append(record)

    for mode in ("baseline_bridge", "baseline_preview", "lstm_shmpc_v1", "lstm_shmpc_v1v2"):
        mode_dir = args.lstm_root / mode
        if not mode_dir.is_dir():
            continue
        for case_name in ("A", "B", "C", "D"):
            suffix = case_name.lower()
            record = collect_record(
                mode,
                case_name,
                mode_dir / f"case_{suffix}_metadata.txt",
                mode_dir / f"case_{suffix}_timeseries.csv",
            )
            if record:
                records.append(record)

    csv_path = args.output_dir / "comparison_metrics.csv"
    fieldnames = [
        "mode",
        "case_name",
        "success",
        "feasible_fraction",
        "min_deck_margin_m",
        "constraint_violation_count",
        "terminal_x_m",
        "terminal_y_m",
        "terminal_z_m",
        "terminal_trans_error_norm_m",
        "solver_time_median_s",
        "solver_time_worst_s",
        "metadata_path",
        "csv_path",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    summary_path = args.output_dir / "comparison_summary.md"
    grouped: dict[str, list[dict[str, object]]] = {}
    for record in records:
        grouped.setdefault(str(record["case_name"]), []).append(record)
    with summary_path.open("w", encoding="utf-8") as handle:
        handle.write("# LSTM-SHMPC Comparison Summary\n\n")
        for case_name in ("A", "B", "C", "D"):
            items = sorted(grouped.get(case_name, []), key=lambda item: str(item["mode"]))
            if not items:
                continue
            handle.write(f"## Case {case_name}\n\n")
            handle.write("| Mode | Success | Feasible Fraction | Min Deck Margin (m) | Terminal Norm (m) | Median Solver Time (s) |\n")
            handle.write("| --- | --- | ---: | ---: | ---: | ---: |\n")
            for item in items:
                handle.write(
                    f"| {item['mode']} | {item['success']} | {float(item['feasible_fraction']):.4f} | "
                    f"{float(item['min_deck_margin_m']):.4f} | {float(item['terminal_trans_error_norm_m']):.4f} | "
                    f"{float(item['solver_time_median_s']):.6f} |\n"
                )
            handle.write("\n")

    maybe_make_plots(args.output_dir, records)
    print("comparison_csv", csv_path)
    print("comparison_summary", summary_path)


if __name__ == "__main__":
    main()
