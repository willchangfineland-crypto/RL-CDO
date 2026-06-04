from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
DEFAULT_OUTPUT = ROOT / "results" / "forecast_tube_experiments"

BASE_POSITION_BOUNDS_M = (0.02, 0.02, 0.03)
BASE_VELOCITY_BOUNDS_MPS = (0.02, 0.02, 0.03)
BASE_ATTITUDE_BOUNDS_RAD = (0.001, 0.001, 0.001)
BASE_RATE_BOUNDS_RADPS = (0.002, 0.002, 0.002)

DEFAULT_GROUPS = (
    "legacy_equivalence",
    "envelope_sweep",
    "confidence_scale_sweep",
    "growth_model_comparison",
    "tube_mode_comparison",
    "monte_carlo",
    "ablation",
)


@dataclass(frozen=True)
class RunSpec:
    group: str
    label: str
    case: str
    seed: int
    mode: str
    forecast_enabled: bool
    envelope_scale: float = 1.0
    confidence_scale: float = 1.0
    growth_model: str = "constant"
    growth_slope: float = 0.03
    growth_sqrt_scale: float = 0.05


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a reproducible forecast-error tube SHMPC experiment suite."
    )
    parser.add_argument("--julia", default="julia", help="Julia executable.")
    parser.add_argument("--force", action="store_true", help="Rerun cached cases.")
    parser.add_argument("--skip-plots", action="store_true", help="Skip optional per-run plots.")
    parser.add_argument("--seeds", default="1", help="Comma-separated integer seeds.")
    parser.add_argument("--cases", default="A", help="Comma-separated cases A-E or all.")
    parser.add_argument(
        "--modes",
        default="fixed_tube,timevarying_tube",
        help="Comma-separated forecast tube modes to include.",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--groups",
        default=",".join(DEFAULT_GROUPS),
        help="Comma-separated study groups to run.",
    )
    parser.add_argument(
        "--max-runs",
        type=int,
        default=0,
        help="Optional cap for smoke testing; 0 means no cap.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Write suite files without launching Julia. Intended for harness tests.",
    )
    return parser.parse_args()


def parse_csv_list(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def parse_cases(value: str) -> list[str]:
    raw = parse_csv_list(value)
    if len(raw) == 1 and raw[0].lower() == "all":
        return ["A", "B", "C", "D", "E"]
    cases = [item.upper() for item in raw]
    bad = [item for item in cases if item not in {"A", "B", "C", "D", "E"}]
    if bad:
        raise ValueError(f"unknown cases: {bad}")
    return cases


def parse_seeds(value: str) -> list[int]:
    return [int(item) for item in parse_csv_list(value)]


def parse_modes(value: str) -> list[str]:
    modes = [item.lower() for item in parse_csv_list(value)]
    bad = [item for item in modes if item not in {"fixed_tube", "timevarying_tube"}]
    if bad:
        raise ValueError(f"unknown forecast tube modes: {bad}")
    return modes


def slug_float(value: float) -> str:
    text = f"{value:.4g}".replace("-", "m").replace(".", "p")
    return text


def run_id(spec: RunSpec) -> str:
    enabled = "legacy" if not spec.forecast_enabled else spec.mode
    return "_".join(
        [
            spec.group,
            f"case{spec.case.lower()}",
            enabled,
            f"seed{spec.seed}",
            f"env{slug_float(spec.envelope_scale)}",
            f"conf{slug_float(spec.confidence_scale)}",
            spec.growth_model,
            spec.label,
        ]
    )


def scaled_triplet(values: Iterable[float], scale: float) -> str:
    return ",".join(f"{max(scale, 0.0) * float(v):.9g}" for v in values)


def build_specs(cases: list[str], modes: list[str], seeds: list[int], groups: list[str]) -> list[RunSpec]:
    specs: list[RunSpec] = []
    primary_seed = seeds[0] if seeds else 1

    if "legacy_equivalence" in groups:
        for case in cases:
            specs.append(RunSpec("legacy_equivalence", "legacy", case, primary_seed, "fixed_tube", False, 0.0))
            for mode in modes:
                specs.append(RunSpec("legacy_equivalence", "zero_error", case, primary_seed, mode, True, 0.0))

    if "envelope_sweep" in groups:
        for case in cases:
            for mode in modes:
                for scale in (0.0, 0.5, 1.0, 1.5):
                    specs.append(RunSpec("envelope_sweep", "envelope", case, primary_seed, mode, True, scale))

    if "confidence_scale_sweep" in groups:
        for case in cases:
            for mode in modes:
                for confidence in (0.5, 1.0, 2.0):
                    specs.append(
                        RunSpec(
                            "confidence_scale_sweep",
                            "confidence",
                            case,
                            primary_seed,
                            mode,
                            True,
                            1.0,
                            confidence,
                        )
                    )

    if "growth_model_comparison" in groups:
        for case in cases:
            for mode in modes:
                for growth in ("constant", "linear", "sqrt"):
                    specs.append(
                        RunSpec("growth_model_comparison", "growth", case, primary_seed, mode, True, 1.0, 1.0, growth)
                    )

    if "tube_mode_comparison" in groups:
        for case in cases:
            for mode in modes:
                specs.append(RunSpec("tube_mode_comparison", "mode", case, primary_seed, mode, True, 1.0))

    if "monte_carlo" in groups:
        for case in cases:
            for mode in modes:
                for seed in seeds:
                    specs.append(RunSpec("monte_carlo", "seeded", case, seed, mode, True, 1.0))

    if "ablation" in groups:
        for case in cases:
            for seed in seeds:
                specs.append(RunSpec("ablation", "legacy", case, seed, "fixed_tube", False, 0.0))
                if "fixed_tube" in modes:
                    specs.append(RunSpec("ablation", "fixed", case, seed, "fixed_tube", True, 1.0))
                if "timevarying_tube" in modes:
                    specs.append(RunSpec("ablation", "timevarying", case, seed, "timevarying_tube", True, 1.0))

    return specs


def metadata_path(run_dir: Path, case: str) -> Path:
    return run_dir / f"case_{case.lower()}_modified_metadata.txt"


def csv_path(run_dir: Path, case: str) -> Path:
    return run_dir / f"case_{case.lower()}_timeseries.csv"


def parse_scalar(value: str):
    value = value.strip()
    if value.lower() in {"true", "false"}:
        return value.lower() == "true"
    try:
        return int(value)
    except ValueError:
        pass
    try:
        parsed = float(value)
        return parsed
    except ValueError:
        return value


def parse_modified_metadata(path: Path) -> dict[str, object]:
    data: dict[str, object] = {}
    if not path.exists():
        return data
    section = ""
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.endswith(":"):
            section = line[:-1]
            continue
        if "=" not in line:
            continue
        key, value = [part.strip() for part in line.split("=", 1)]
        prefix = ""
        if section == "final_terminal_errors":
            prefix = "final_terminal_"
        elif section == "approach_terminal_errors":
            prefix = "approach_terminal_"
        data[prefix + key] = parse_scalar(value)
    return data


def parse_timeseries(path: Path) -> dict[str, object]:
    if not path.exists():
        return {}
    solver_times: list[float] = []
    terminal_empty_count = 0
    commit_denied_count = 0
    rows = 0
    with path.open(newline="", encoding="utf-8", errors="replace") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows += 1
            try:
                st = float(row.get("solver_time_s", "nan"))
                if math.isfinite(st):
                    solver_times.append(st)
            except ValueError:
                pass
            if str(row.get("forecast_terminal_set_empty", "")).lower() == "true":
                terminal_empty_count += 1
            if str(row.get("forecast_commit_allowed", "")).lower() == "false":
                commit_denied_count += 1
    return {
        "timeseries_rows": rows,
        "solver_time_mean_s": statistics.fmean(solver_times) if solver_times else math.nan,
        "solver_time_median_s": statistics.median(solver_times) if solver_times else math.nan,
        "solver_time_max_s": max(solver_times) if solver_times else math.nan,
        "terminal_empty_count_csv": terminal_empty_count,
        "terminal_empty_ratio_csv": terminal_empty_count / rows if rows else math.nan,
        "commit_denied_count_csv": commit_denied_count,
        "commit_denied_ratio_csv": commit_denied_count / rows if rows else math.nan,
    }


def build_julia_cmd(args: argparse.Namespace, spec: RunSpec, run_dir: Path) -> list[str]:
    cmd = [
        args.julia,
        f"--project={ROOT / '.julia_env'}",
        str(ROOT / "run_shmpc_modified_cases.jl"),
        f"--case={spec.case.lower()}",
        f"--output-dir={run_dir}",
        f"--ceti-seed={spec.seed}",
    ]
    if spec.forecast_enabled:
        cmd.extend(
            [
                "--forecast-tube-enabled=true",
                f"--forecast-tube-mode={spec.mode}",
                "--forecast-source=manual_envelope",
                f"--forecast-confidence-scale={spec.confidence_scale}",
                f"--forecast-position-bounds-m={scaled_triplet(BASE_POSITION_BOUNDS_M, spec.envelope_scale)}",
                f"--forecast-velocity-bounds-mps={scaled_triplet(BASE_VELOCITY_BOUNDS_MPS, spec.envelope_scale)}",
                f"--forecast-attitude-bounds-rad={scaled_triplet(BASE_ATTITUDE_BOUNDS_RAD, spec.envelope_scale)}",
                f"--forecast-angular-rate-bounds-radps={scaled_triplet(BASE_RATE_BOUNDS_RADPS, spec.envelope_scale)}",
                f"--forecast-growth-model={spec.growth_model}",
                f"--forecast-growth-slope={spec.growth_slope}",
                f"--forecast-growth-sqrt-scale={spec.growth_sqrt_scale}",
                "--forecast-abort-if-terminal-empty=true",
            ]
        )
    return cmd


def maybe_plot(args: argparse.Namespace, spec: RunSpec, run_dir: Path) -> None:
    if args.skip_plots or args.dry_run:
        return
    plotter = "plot_shmpc_case_ab.py" if spec.case in {"A", "B"} else "plot_shmpc_case_cde.py"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / plotter),
            "--input-dir",
            str(run_dir),
            "--output-dir",
            str(run_dir / "figures"),
        ],
        cwd=REPO,
        check=True,
    )


def summarize_run(spec: RunSpec, run_dir: Path, status: str, return_code: int | None) -> dict[str, object]:
    meta = parse_modified_metadata(metadata_path(run_dir, spec.case))
    ts = parse_timeseries(csv_path(run_dir, spec.case))
    row: dict[str, object] = {
        "group": spec.group,
        "run_id": run_id(spec),
        "label": spec.label,
        "case": spec.case,
        "seed": spec.seed,
        "mode": spec.mode if spec.forecast_enabled else "legacy_modified",
        "forecast_enabled": spec.forecast_enabled,
        "envelope_scale": spec.envelope_scale,
        "confidence_scale": spec.confidence_scale,
        "growth_model": spec.growth_model,
        "status": status,
        "return_code": return_code if return_code is not None else "",
        "output_dir": str(run_dir),
    }
    row.update(meta)
    row.update(ts)
    failed_reason = str(row.get("failed_reason", "missing"))
    row["success"] = failed_reason == "completed"
    row["commit_denied_count"] = row.get("forecast_commit_denied_count", row.get("commit_denied_count_csv", 0))
    row["terminal_empty_count"] = row.get("terminal_empty_count_csv", 0)
    for key in ("final_terminal_X_m", "final_terminal_Y_m", "final_terminal_Z_m"):
        row.setdefault(key, math.nan)
    try:
        row["final_terminal_xyz_norm_m"] = math.sqrt(
            float(row["final_terminal_X_m"]) ** 2
            + float(row["final_terminal_Y_m"]) ** 2
            + float(row["final_terminal_Z_m"]) ** 2
        )
    except (TypeError, ValueError):
        row["final_terminal_xyz_norm_m"] = math.nan
    return row


def write_summary_csv(rows: list[dict[str, object]], path: Path) -> None:
    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def as_float(value: object) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return math.nan
    return parsed if math.isfinite(parsed) else math.nan


def fmt_cell(value: object) -> str:
    if isinstance(value, float):
        return "" if not math.isfinite(value) else f"{value:.6g}"
    return "" if value is None else str(value)


def write_summary_markdown(rows: list[dict[str, object]], path: Path) -> None:
    lines = [
        "# Forecast Tube Paper Suite Summary",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        "This report summarizes executable experiment outputs. It does not by itself establish recursive feasibility or exact robust invariance; the current implementation uses conservative box outer approximations.",
        "",
        "## Overview",
        "",
        f"- Runs summarized: {len(rows)}",
        f"- Completed controller rollouts: {sum(1 for row in rows if row.get('success') is True)}",
        f"- Cached/dry-run rows: {sum(1 for row in rows if row.get('status') in {'cached', 'dry_run'})}",
        "",
        "## Result Table",
        "",
        "| group | case | mode | seed | status | success | feasible_fraction | denied | terminal_empty | min_deck_margin_m | min_terminal_margin | terminal_xyz_norm_m | solver_mean_s |",
        "|---|---:|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {group} | {case} | {mode} | {seed} | {status} | {success} | {feas} | {denied} | {empty} | {deck} | {term} | {tnorm} | {stime} |".format(
                group=row.get("group", ""),
                case=row.get("case", ""),
                mode=row.get("mode", ""),
                seed=row.get("seed", ""),
                status=row.get("status", ""),
                success=row.get("success", ""),
                feas=fmt_cell(row.get("feasible_fraction", "")),
                denied=fmt_cell(row.get("commit_denied_count", "")),
                empty=fmt_cell(row.get("terminal_empty_count", "")),
                deck=fmt_cell(row.get("min_deck_margin_m", "")),
                term=fmt_cell(row.get("forecast_min_terminal_margin", "")),
                tnorm=fmt_cell(row.get("final_terminal_xyz_norm_m", "")),
                stime=fmt_cell(row.get("solver_time_mean_s", "")),
            )
        )

    legacy_rows = {
        (row.get("case"), row.get("seed")): row
        for row in rows
        if row.get("group") == "legacy_equivalence" and row.get("label") == "legacy"
    }
    zero_rows = [
        row
        for row in rows
        if row.get("group") == "legacy_equivalence" and row.get("label") == "zero_error"
    ]
    lines.extend(
        [
            "",
            "## Zero-Error Equivalence Checks",
            "",
            "These rows compare executable legacy-equivalence rollouts when both sides are available. The deterministic unit test remains the stricter numerical zero-error check.",
            "",
            "| case | zero mode | seed | feasible_fraction_delta | terminal_xyz_norm_delta_m | min_deck_margin_delta_m |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    if zero_rows:
        for row in zero_rows:
            legacy = legacy_rows.get((row.get("case"), row.get("seed")))
            if legacy is None:
                continue
            lines.append(
                "| {case} | {mode} | {seed} | {dfeas} | {dterm} | {ddeck} |".format(
                    case=row.get("case", ""),
                    mode=row.get("mode", ""),
                    seed=row.get("seed", ""),
                    dfeas=fmt_cell(as_float(row.get("feasible_fraction")) - as_float(legacy.get("feasible_fraction"))),
                    dterm=fmt_cell(
                        as_float(row.get("final_terminal_xyz_norm_m")) - as_float(legacy.get("final_terminal_xyz_norm_m"))
                    ),
                    ddeck=fmt_cell(as_float(row.get("min_deck_margin_m")) - as_float(legacy.get("min_deck_margin_m"))),
                )
            )
    else:
        lines.append("|  |  |  |  |  |  |")

    lines.extend(
        [
            "",
            "## Interpretation Checklist",
            "",
            "- Zero-error rollout comparisons are reported above when `legacy_equivalence` rows exist; deterministic numerical equivalence is tested in `verify_shmpc_forecast_tube.jl`.",
            "- Safety-related metrics include commit-denial count, terminal-empty count, minimum deck margin, and forecast-eroded terminal margin.",
            "- Conservatism trends should be read from feasible fraction, commit-denial counts, terminal-empty counts, minimum deck/terminal margins, and terminal-error dispersion.",
            "- This suite inherits solver settings from `run_shmpc_modified_cases.jl`; it does not pass solver-tolerance, solver-iteration, or warm-start overrides.",
            "- Fixed-tube versus time-varying-tube comparisons are engineering comparisons over box radii, not proof of a polyhedral RPI construction.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_suite_metadata(args: argparse.Namespace, specs: list[RunSpec], path: Path) -> None:
    data = {
        "suite_schema_version": 1,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "root": str(ROOT),
        "output_dir": str(args.output_dir.resolve()),
        "force": args.force,
        "skip_plots": args.skip_plots,
        "dry_run": args.dry_run,
        "groups": parse_csv_list(args.groups),
        "cases": parse_cases(args.cases),
        "modes": parse_modes(args.modes),
        "seeds": parse_seeds(args.seeds),
        "run_count": len(specs),
        "base_bounds": {
            "position_m": BASE_POSITION_BOUNDS_M,
            "velocity_mps": BASE_VELOCITY_BOUNDS_MPS,
            "attitude_rad": BASE_ATTITUDE_BOUNDS_RAD,
            "angular_rate_radps": BASE_RATE_BOUNDS_RADPS,
        },
        "assumptions": [
            "The suite calls the existing modified SHMPC runner; it does not replace the controller.",
            "Forecast uncertainty is represented as axis-aligned output-space boxes.",
            "CETI seed only changes C/D/E cases that enable CETI in the current runner.",
            "The suite does not pass solver-tolerance, solver-iteration, or warm-start overrides.",
        ],
        "stable_output_files": [
            "suite_metadata.json",
            "summary.csv",
            "summary.md",
            "experiment_summary_template.md",
            "<group>/<run_id>/run_spec.json",
            "<group>/<run_id>/case_<case>_modified_metadata.txt",
            "<group>/<run_id>/case_<case>_timeseries.csv",
        ],
        "variable_metadata_fields": ["generated_utc"],
    }
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def write_review_template(output_dir: Path) -> None:
    source = REPO / "notes" / "forecast_tube_experiment_summary_template.md"
    if not source.exists():
        return
    text = source.read_text(encoding="utf-8")
    header = (
        "<!-- Auto-copied by run_forecast_tube_paper_suite.py. "
        "Fill this after reviewing summary.csv and summary.md. -->\n\n"
        f"<!-- Output bundle: {output_dir} -->\n\n"
    )
    (output_dir / "experiment_summary_template.md").write_text(header + text, encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    groups = parse_csv_list(args.groups)
    unknown = [item for item in groups if item not in DEFAULT_GROUPS]
    if unknown:
        raise ValueError(f"unknown groups: {unknown}")

    specs = build_specs(parse_cases(args.cases), parse_modes(args.modes), parse_seeds(args.seeds), groups)
    if args.max_runs and args.max_runs > 0:
        specs = specs[: args.max_runs]

    rows: list[dict[str, object]] = []
    write_suite_metadata(args, specs, output_dir / "suite_metadata.json")

    for spec in specs:
        rid = run_id(spec)
        run_dir = output_dir / spec.group / rid
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "run_spec.json").write_text(json.dumps(asdict(spec), indent=2), encoding="utf-8")

        meta = metadata_path(run_dir, spec.case)
        if meta.exists() and not args.force:
            print(f"cached {rid}", flush=True)
            rows.append(summarize_run(spec, run_dir, "cached", 0))
            continue

        if args.dry_run:
            print(f"dry-run {rid}", flush=True)
            rows.append(summarize_run(spec, run_dir, "dry_run", None))
            continue

        cmd = build_julia_cmd(args, spec, run_dir)
        print("running:", " ".join(map(str, cmd)), flush=True)
        completed = subprocess.run(cmd, cwd=REPO)
        status = "completed" if completed.returncode == 0 else "failed"
        if completed.returncode == 0:
            maybe_plot(args, spec, run_dir)
        rows.append(summarize_run(spec, run_dir, status, completed.returncode))
        if completed.returncode != 0:
            print(f"run failed: {rid}", file=sys.stderr, flush=True)

    write_summary_csv(rows, output_dir / "summary.csv")
    write_summary_markdown(rows, output_dir / "summary.md")
    write_review_template(output_dir)
    print(f"summary_csv={output_dir / 'summary.csv'}")
    print(f"summary_md={output_dir / 'summary.md'}")
    if any(row.get("status") == "failed" for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
