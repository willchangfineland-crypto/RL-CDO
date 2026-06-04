from __future__ import annotations

import argparse
import csv
import math
import re
from collections import defaultdict
from pathlib import Path


SUMMARY_FIELDS = [
    "variant",
    "case",
    "completed_case",
    "completed_cases",
    "failed_reason",
    "min_deck_margin_m",
    "final_position_error_norm_m",
    "final_velocity_error_norm_mps",
    "final_attitude_error_norm_deg",
    "final_rate_error_norm_degps",
    "input_saturation_ratio",
    "max_command_rate_degps",
    "mean_command_rate_degps",
    "mean_disturbance_estimate_norm",
    "mean_method_compute_time_s",
    "rel_final_position_error_pct",
    "rel_min_deck_margin_pct",
    "rel_mean_compute_time_pct",
    "metadata_path",
]


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Summarize RL-CDO safe-tracking ablation outputs.")
    parser.add_argument("--input-root", type=Path, default=root / "outputs" / "new_method_ablation")
    parser.add_argument("--output-csv", type=Path)
    parser.add_argument("--output-md", type=Path)
    return parser.parse_args()


def parse_value(value: str):
    text = value.strip()
    if text.lower() == "true":
        return True
    if text.lower() == "false":
        return False
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        return text


def parse_metadata(path: Path) -> dict[str, object]:
    data: dict[str, object] = {"metadata_path": str(path)}
    block = ""
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.endswith(":"):
            block = stripped[:-1]
            continue
        if "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        key = key.strip()
        if block in {"approach_terminal_errors", "final_terminal_errors"} and line.startswith("  "):
            key = f"{block}.{key}"
        data[key] = parse_value(value)
    return data


def case_from_path(path: Path) -> str:
    match = re.search(r"case_([a-e])_metadata\.txt$", path.name, re.IGNORECASE)
    return match.group(1).upper() if match else "?"


def to_float(data: dict[str, object], key: str) -> float:
    value = data.get(key, math.nan)
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def build_rows(input_root: Path) -> list[dict[str, object]]:
    paths = sorted(input_root.rglob("case_*_metadata.txt"))
    rows: list[dict[str, object]] = []
    for path in paths:
        meta = parse_metadata(path)
        variant = str(meta.get("variant") or path.parent.name)
        case = case_from_path(path)
        row = {
            "variant": variant,
            "case": case,
            "completed_case": 1 if meta.get("failed_reason") == "completed" else 0,
            "failed_reason": meta.get("failed_reason", ""),
            "min_deck_margin_m": to_float(meta, "min_deck_margin_m"),
            "final_position_error_norm_m": to_float(meta, "final_position_error_norm_m"),
            "final_velocity_error_norm_mps": to_float(meta, "final_velocity_error_norm_mps"),
            "final_attitude_error_norm_deg": to_float(meta, "final_attitude_error_norm_deg"),
            "final_rate_error_norm_degps": to_float(meta, "final_rate_error_norm_degps"),
            "input_saturation_ratio": to_float(meta, "input_saturation_ratio"),
            "max_command_rate_degps": to_float(meta, "max_command_rate_degps"),
            "mean_command_rate_degps": to_float(meta, "mean_command_rate_degps"),
            "mean_disturbance_estimate_norm": to_float(meta, "mean_disturbance_estimate_norm"),
            "mean_method_compute_time_s": to_float(meta, "mean_method_compute_time_s"),
            "metadata_path": str(path),
        }
        rows.append(row)

    completed_by_variant: dict[str, int] = defaultdict(int)
    for row in rows:
        completed_by_variant[str(row["variant"])] += int(row["completed_case"])
    for row in rows:
        row["completed_cases"] = completed_by_variant[str(row["variant"])]

    full_by_case = {row["case"]: row for row in rows if row["variant"] == "full"}
    for row in rows:
        full = full_by_case.get(row["case"])
        if not full:
            row["rel_final_position_error_pct"] = math.nan
            row["rel_min_deck_margin_pct"] = math.nan
            row["rel_mean_compute_time_pct"] = math.nan
            continue
        for out_key, metric in [
            ("rel_final_position_error_pct", "final_position_error_norm_m"),
            ("rel_min_deck_margin_pct", "min_deck_margin_m"),
            ("rel_mean_compute_time_pct", "mean_method_compute_time_s"),
        ]:
            denom = float(full.get(metric, math.nan))
            value = float(row.get(metric, math.nan))
            row[out_key] = math.nan if not math.isfinite(denom) or abs(denom) < 1e-12 else 100.0 * value / denom
    return rows


def fmt(value: object) -> str:
    if isinstance(value, float):
        if not math.isfinite(value):
            return "nan"
        return f"{value:.6g}"
    return str(value)


def write_markdown(rows: list[dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    display = [
        "variant",
        "case",
        "completed_case",
        "failed_reason",
        "min_deck_margin_m",
        "final_position_error_norm_m",
        "input_saturation_ratio",
        "mean_disturbance_estimate_norm",
        "mean_method_compute_time_s",
        "rel_final_position_error_pct",
    ]
    lines = [
        "# New Method Ablation Summary",
        "",
        "| " + " | ".join(display) + " |",
        "| " + " | ".join(["---"] * len(display)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(fmt(row.get(key, "")) for key in display) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    input_root = args.input_root.resolve()
    rows = build_rows(input_root)
    output_csv = (args.output_csv or input_root / "ablation_summary.csv").resolve()
    output_md = (args.output_md or input_root / "ablation_summary.md").resolve()
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in SUMMARY_FIELDS})
    write_markdown(rows, output_md)
    print("summary_csv=", output_csv)
    print("summary_md=", output_md)
    print("rows=", len(rows))


if __name__ == "__main__":
    main()

