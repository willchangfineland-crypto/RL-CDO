from __future__ import annotations

import argparse
import csv
import math
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np


CASES = ("A", "B", "C", "D", "E")
METHODS = (
    (
        "SHMPC",
        {
            "A": ("outputs/shmpc_case_ab/case_a_metadata.txt", "outputs/shmpc_case_ab"),
            "B": ("outputs/shmpc_case_ab/case_b_metadata.txt", "outputs/shmpc_case_ab"),
            "C": ("outputs/shmpc_case_cde_tuned_final/case_c_metadata.txt", "outputs/shmpc_case_cde_tuned_final"),
            "D": ("outputs/shmpc_case_cde_tuned_final/case_d_metadata.txt", "outputs/shmpc_case_cde_tuned_final"),
            "E": ("outputs/shmpc_case_cde_tuned_final/case_e_metadata.txt", "outputs/shmpc_case_cde_tuned_final"),
        },
    ),
    (
        "SHMPC-mod",
        {
            "A": ("outputs/shmpc_modified_cases_qualitative/case_a_modified_metadata.txt", "outputs/shmpc_modified_cases_qualitative"),
            "B": ("outputs/shmpc_modified_cases_qualitative/case_b_modified_metadata.txt", "outputs/shmpc_modified_cases_qualitative"),
            "C": ("outputs/shmpc_modified_cases_qualitative/case_c_modified_metadata.txt", "outputs/shmpc_modified_cases_qualitative"),
            "D": ("outputs/shmpc_modified_cases_qualitative/case_d_modified_metadata.txt", "outputs/shmpc_modified_cases_qualitative"),
            "E": ("outputs/shmpc_modified_cases_qualitative/case_e_modified_metadata.txt", "outputs/shmpc_modified_cases_qualitative"),
        },
    ),
)
TERMINAL_KEYS = (
    "U_mps",
    "V_mps",
    "W_mps",
    "X_m",
    "Y_m",
    "Z_m",
    "P_degps",
    "Q_degps",
    "R_degps",
    "phi_deg",
    "theta_deg",
    "psi_deg",
)


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Summarize SHMPC vs SHMPC-mod reproduction metrics.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=root / "outputs" / "shmpc_method_comparison",
        help="Directory for generated tables and figures.",
    )
    parser.add_argument(
        "--manuscript-fig-dir",
        type=Path,
        default=root.parent / "MDPI_template_ACS" / "figures",
        help="Directory that receives manuscript-ready figures.",
    )
    return parser.parse_args()


def parse_value(text: str):
    value = text.strip()
    lowered = value.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    try:
        return float(value)
    except ValueError:
        return value


def parse_metadata(path: Path) -> dict[str, object]:
    values: dict[str, object] = {"metadata_path": str(path)}
    current_block = ""
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not raw_line.strip():
            continue
        if raw_line.strip() in {"terminal_errors:", "final_terminal_errors:", "approach_terminal_errors:"}:
            current_block = raw_line.strip()[:-1]
            continue
        if current_block and raw_line.startswith("  ") and "=" in raw_line:
            key, value = raw_line.strip().split("=", 1)
            values[f"{current_block}.{key.strip()}"] = parse_value(value)
            continue
        if current_block and not raw_line.startswith("  "):
            current_block = ""
        if "=" in raw_line:
            key, value = raw_line.split("=", 1)
            values[key.strip()] = parse_value(value)
    for key in TERMINAL_KEYS:
        if f"final_terminal_errors.{key}" in values:
            values[key] = values[f"final_terminal_errors.{key}"]
        elif f"terminal_errors.{key}" in values:
            values[key] = values[f"terminal_errors.{key}"]
    return values


def terminal_norm(values: dict[str, object], keys: tuple[str, ...]) -> float:
    return math.sqrt(sum(float(values[key]) ** 2 for key in keys))


def safe_float(values: dict[str, object], key: str) -> float:
    raw = values.get(key, math.nan)
    if isinstance(raw, (int, float)):
        return float(raw)
    return math.nan


def build_rows(root: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for method_name, case_map in METHODS:
        for case in CASES:
            relative_metadata, relative_output = case_map[case]
            metadata = parse_metadata(root / relative_metadata)
            row = {
                "method": method_name,
                "case": case,
                "output_dir": str(root / relative_output),
                "failed_reason": metadata.get("failed_reason", ""),
                "feasible_fraction": safe_float(metadata, "feasible_fraction"),
                "min_deck_margin_m": safe_float(metadata, "min_deck_margin_m"),
                "dt_s": safe_float(metadata, "dt_s"),
                "horizon_steps": metadata.get("horizon_steps", metadata.get("approach_horizon_steps", "")),
                "maneuver_time_s": safe_float(metadata, "maneuver_time_s"),
                "metadata_path": metadata["metadata_path"],
            }
            for key in TERMINAL_KEYS:
                row[key] = safe_float(metadata, key)
            row["pos_norm_m"] = terminal_norm(metadata, ("X_m", "Y_m", "Z_m"))
            row["vel_norm_mps"] = terminal_norm(metadata, ("U_mps", "V_mps", "W_mps"))
            row["rate_norm_degps"] = terminal_norm(metadata, ("P_degps", "Q_degps", "R_degps"))
            row["att_norm_deg"] = terminal_norm(metadata, ("phi_deg", "theta_deg", "psi_deg"))
            rows.append(row)
    return rows


def format_value(value: object, digits: int = 3) -> str:
    if isinstance(value, float):
        if math.isnan(value):
            return "n/a"
        return f"{value:.{digits}f}"
    return str(value)


def write_csv(rows: list[dict[str, object]], output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "comparison_metrics.csv"
    fieldnames = [
        "method",
        "case",
        "failed_reason",
        "feasible_fraction",
        "min_deck_margin_m",
        "dt_s",
        "horizon_steps",
        "maneuver_time_s",
        *TERMINAL_KEYS,
        "pos_norm_m",
        "vel_norm_mps",
        "rate_norm_degps",
        "att_norm_deg",
        "metadata_path",
        "output_dir",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return csv_path


def write_markdown(rows: list[dict[str, object]], output_dir: Path) -> Path:
    md_path = output_dir / "comparison_summary.md"
    grouped: dict[str, dict[str, dict[str, object]]] = {}
    for row in rows:
        grouped.setdefault(str(row["case"]), {})[str(row["method"])] = row

    lines = [
        "# SHMPC Method Comparison",
        "",
        "| Case | Method | Feasible fraction | Min deck margin (m) | Position norm (m) | Velocity norm (m/s) | Rate norm (deg/s) | Attitude norm (deg) | Failed reason |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for case in CASES:
        for method_name in ("SHMPC", "SHMPC-mod"):
            row = grouped[case][method_name]
            lines.append(
                "| "
                + " | ".join(
                    [
                        case,
                        method_name,
                        format_value(row["feasible_fraction"]),
                        format_value(row["min_deck_margin_m"]),
                        format_value(row["pos_norm_m"]),
                        format_value(row["vel_norm_mps"]),
                        format_value(row["rate_norm_degps"]),
                        format_value(row["att_norm_deg"]),
                        str(row["failed_reason"]),
                    ]
                )
                + " |"
            )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return md_path


def plot_grouped_bars(ax: plt.Axes, rows: list[dict[str, object]], metric: str, ylabel: str) -> None:
    x = np.arange(len(CASES))
    width = 0.35
    baseline = [next(row for row in rows if row["case"] == case and row["method"] == "SHMPC")[metric] for case in CASES]
    modified = [next(row for row in rows if row["case"] == case and row["method"] == "SHMPC-mod")[metric] for case in CASES]
    baseline_arr = np.array(baseline, dtype=float)
    modified_arr = np.array(modified, dtype=float)

    ax.bar(x - width / 2, baseline_arr, width, label="SHMPC", color="#1b9e77")
    ax.bar(x + width / 2, modified_arr, width, label="SHMPC-mod", color="#d95f02")
    ax.set_xticks(x, CASES)
    ax.set_ylabel(ylabel)
    ax.grid(True, axis="y", alpha=0.3)


def make_metric_figure(rows: list[dict[str, object]], output_dir: Path, manuscript_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.4), constrained_layout=True)
    plot_grouped_bars(axes[0, 0], rows, "pos_norm_m", "terminal position norm (m)")
    plot_grouped_bars(axes[0, 1], rows, "vel_norm_mps", "terminal velocity norm (m/s)")
    plot_grouped_bars(axes[1, 0], rows, "att_norm_deg", "terminal attitude norm (deg)")
    plot_grouped_bars(axes[1, 1], rows, "min_deck_margin_m", "minimum deck margin (m)")
    axes[0, 0].legend(loc="upper left")
    fig.suptitle("SHMPC vs SHMPC-mod on the reproduced Case A-E benchmark")

    output_dir.mkdir(parents=True, exist_ok=True)
    manuscript_dir.mkdir(parents=True, exist_ok=True)
    for target_dir in (output_dir, manuscript_dir):
        fig.savefig(target_dir / "shmpc_method_comparison_metrics.png", dpi=200, bbox_inches="tight")
        fig.savefig(target_dir / "shmpc_method_comparison_metrics.pdf", bbox_inches="tight")
    plt.close(fig)


def make_side_by_side_figure(
    left_path: Path,
    right_path: Path,
    left_title: str,
    right_title: str,
    stem: str,
    output_dir: Path,
    manuscript_dir: Path,
) -> None:
    left = mpimg.imread(left_path)
    right = mpimg.imread(right_path)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), constrained_layout=True)
    axes[0].imshow(left)
    axes[0].set_title(left_title)
    axes[1].imshow(right)
    axes[1].set_title(right_title)
    for ax in axes:
        ax.axis("off")

    output_dir.mkdir(parents=True, exist_ok=True)
    manuscript_dir.mkdir(parents=True, exist_ok=True)
    for target_dir in (output_dir, manuscript_dir):
        fig.savefig(target_dir / f"{stem}.png", dpi=200, bbox_inches="tight")
        fig.savefig(target_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def copy_source_figure(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    rows = build_rows(root)
    csv_path = write_csv(rows, args.output_dir)
    md_path = write_markdown(rows, args.output_dir)
    make_metric_figure(rows, args.output_dir, args.manuscript_fig_dir)

    baseline_case_e = root / "outputs" / "shmpc_case_cde_tuned_final" / "figures" / "case_e_positions.png"
    modified_case_e = root / "outputs" / "shmpc_modified_cases_qualitative" / "figures_cde" / "case_e_positions.png"
    make_side_by_side_figure(
        baseline_case_e,
        modified_case_e,
        "Case E SHMPC",
        "Case E SHMPC-mod",
        "case_e_positions_comparison",
        args.output_dir,
        args.manuscript_fig_dir,
    )
    copy_source_figure(
        root / "outputs" / "shmpc_case_cde_tuned_final" / "figures" / "case_d_constraints.png",
        args.manuscript_fig_dir / "case_d_constraints_shmpc.png",
    )
    copy_source_figure(
        root / "outputs" / "shmpc_modified_cases_qualitative" / "figures_cde" / "case_d_constraints.png",
        args.manuscript_fig_dir / "case_d_constraints_shmpc_mod.png",
    )

    print(f"wrote_csv={csv_path}")
    print(f"wrote_markdown={md_path}")
    print(f"wrote_figures={args.output_dir}")
    print(f"wrote_manuscript_figures={args.manuscript_fig_dir}")


if __name__ == "__main__":
    main()
