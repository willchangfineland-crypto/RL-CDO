# Runbook

## Julia Dependencies

The local Julia project is `.julia_env`.

Direct packages:

- `ApproxFun`
- `Clarabel`
- `ControlSystems`
- `Interpolations`
- `JLD`
- `JSON`
- `JuMP`
- `MAT`
- `OSQP`
- `Plots`
- `PythonCall`

Install/restore:

```julia
using Pkg
Pkg.activate(raw"D:\RL_CDO_GenHel_Clean\.julia_env")
Pkg.instantiate()
Pkg.precompile()
```

## Primary RL-CDO Entry Points

Full A-E run:

```powershell
python .\scripts\run_paper_rl_cdo_bundle.py --case all --variant full --output-dir outputs\paper_rl_cdo_p0_full
```

Case A smoke:

```powershell
python .\scripts\run_paper_rl_cdo_bundle.py --case A --variant full --output-dir outputs\paper_rl_cdo_smoke_a
```

Case C deck-guard probe:

```powershell
python .\scripts\run_paper_rl_cdo_bundle.py --case C --variant full --output-dir outputs\paper_rl_cdo_probe_c --method-arg deck-guard-margin-m=0.80 --method-arg deck-guard-lookahead-s=0.55
```

CDO scan example:

```powershell
python .\scripts\run_paper_rl_cdo_ablation.py --case C --output-dir outputs\paper_rl_cdo_cdo_scan --method-arg cdo-lead-gain=0.40 --method-arg cdo-follow-gain=0.20
```

Prepared P0 grid:

```powershell
python .\scripts\run_p0_probe_grid.py --case all
```

CDO gain/disturbance scan:

```powershell
python .\scripts\run_p0_probe_grid.py --case C --scan cdo
```

Actor-critic RBF/lr scan:

```powershell
python .\scripts\run_p0_probe_grid.py --case A --scan actor
```

Quick smoke:

```powershell
python .\scripts\run_p0_probe_grid.py --case A --quick --julia C:\Users\changxiao\AppData\Local\Programs\Julia-1.12.6\bin\julia.exe
```

Summarize:

```powershell
python .\scripts\summarize_paper_rl_cdo_results.py outputs\paper_rl_cdo_p0_full --csv outputs\paper_rl_cdo_p0_full\summary.csv
```

## Acceptance Checks

P0 C/D/E deck margin:

- `failed_reason = completed`
- `min_deck_margin_m >= 0.0`
- target: `min_deck_margin_m >= 0.03`

P0 A/B terminal accuracy:

- `failed_reason = completed`
- `final_position_error_norm_m < 1.0`
- `min_deck_margin_m >= 0.0`

Do not hide failures by editing metadata or summary output.

## Implementation Notes

- Independent RL-CDO now uses speed/pitch scheduled GenHel linearization with fixed-trim fallback.
- A/B terminal homing becomes active in the final `terminal_homing_window_s`.
- C/D/E deck protection uses a reference Z cap, a vertical-acceleration guard, and a collective guard.
- Case E must be reported as a GenHel-compatible high-speed surrogate, not as a strict highest-EI SCONE reproduction.
