from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path


KEYS = (
    "failed_reason",
    "min_deck_margin_m",
    "final_position_error_norm_m",
    "input_saturation_ratio",
    "previous_layer_full_min_deck_margin_m",
    "previous_layer_full_final_position_error_norm_m",
    "previous_layer_full_input_saturation_ratio",
)


def read_meta(path: Path) -> dict[str, str]:
    data: dict[str, str] = {"metadata": str(path)}
    for line in path.read_text(encoding="utf-8").splitlines():
        if " = " in line:
            key, value = line.split(" = ", 1)
            if key in KEYS or key in ("variant",):
                data[key] = value
    data["case"] = path.stem.replace("_metadata", "").replace("case_", "").upper()
    return data


def number(value: str) -> float:
    try:
        return float(value)
    except Exception:
        return math.nan


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize paper RL-CDO metadata files.")
    parser.add_argument("result_dir", nargs="?", default="outputs/paper_rl_cdo_full_ae")
    parser.add_argument("--csv", default=None, help="Optional CSV output path.")
    args = parser.parse_args()

    root = Path(args.result_dir)
    rows = [read_meta(path) for path in sorted(root.rglob("case_*_metadata.txt"))]
    headers = ("case", "variant", *KEYS, "delta_margin", "delta_position", "delta_sat")
    for row in rows:
        row["delta_margin"] = str(number(row.get("min_deck_margin_m", "nan")) - number(row.get("previous_layer_full_min_deck_margin_m", "nan")))
        row["delta_position"] = str(number(row.get("final_position_error_norm_m", "nan")) - number(row.get("previous_layer_full_final_position_error_norm_m", "nan")))
        row["delta_sat"] = str(number(row.get("input_saturation_ratio", "nan")) - number(row.get("previous_layer_full_input_saturation_ratio", "nan")))

    if args.csv:
        out = Path(args.csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=headers)
            writer.writeheader()
            writer.writerows({key: row.get(key, "") for key in headers} for row in rows)

    print(",".join(headers))
    for row in rows:
        print(",".join(row.get(key, "") for key in headers))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
