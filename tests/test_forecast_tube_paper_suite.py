from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_forecast_tube_paper_suite_dry_run_outputs(tmp_path: Path) -> None:
    out = tmp_path / "forecast_suite"
    script = ROOT / "scripts" / "run_forecast_tube_paper_suite.py"
    subprocess.run(
        [
            sys.executable,
            str(script),
            "--dry-run",
            "--skip-plots",
            "--groups=legacy_equivalence",
            "--cases=A",
            "--modes=fixed_tube",
            "--seeds=1",
            "--output-dir",
            str(out),
        ],
        cwd=ROOT.parent,
        check=True,
    )

    metadata = json.loads((out / "suite_metadata.json").read_text(encoding="utf-8"))
    assert metadata["dry_run"] is True
    assert metadata["run_count"] == 2

    summary_csv = out / "summary.csv"
    summary_md = out / "summary.md"
    summary_template = out / "experiment_summary_template.md"
    assert summary_csv.exists()
    assert summary_md.exists()
    assert summary_template.exists()
    assert "Forecast Tube Paper Suite Summary" in summary_md.read_text(encoding="utf-8")

    with summary_csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert {row["label"] for row in rows} == {"legacy", "zero_error"}

    run_specs = list((out / "legacy_equivalence").glob("*/run_spec.json"))
    assert len(run_specs) == 2
