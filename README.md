# RL-CDO GenHel Clean Workspace

This is the clean working directory for the independent RL-CDO controller migrated to the GenHel moving-deck landing simulation.

Use this folder as the main workspace from now on.

## What Is Included

- `paper_rl_cdo_controller.jl`: independent paper-style RL-CDO controller.
- `run_paper_rl_cdo_cases.jl`: A-E case runner for the independent RL-CDO controller.
- `run_shmpc_modified_cases.jl`, `run_shmpc_case_ab.jl`, `run_shmpc_case_cde.jl`: shared GenHel/SHMPC case definitions, bounds, references, and plant integration.
- `GenHel.jl` and support files: nonlinear helicopter plant, trim, linearization, control mixing, RK4 integration, deck motion, and CETI disturbance.
- `.julia_env/`: Julia project and manifest.
- `scripts/`: Python wrappers and summarizers.
- `NatoGD/`: ship motion / airwake data used by the broader environment.
- `docs/`: compact working documentation.
- `notes/repro_log.md`: running implementation log.

Historical outputs and exploratory result folders are intentionally excluded.

## Current Priority

P0 work is active:

1. Fix negative deck margin for independent RL-CDO in Cases C/D/E.
2. Reduce A/B terminal position error from about 10 m to below 1 m.

The first code pass already:

- removed duplicated reference feed-forward in the position and attitude dynamic-surface loops;
- added ISPA-linked and terminal deck guards for collective/reference protection;
- added terminal homing for A/B touchdown accuracy;
- upgraded the local dynamic-inversion model from fixed trim to speed/pitch scheduled linearization;
- recalibrated CDO, RBF actor-critic defaults, and exposed scan parameters as command-line overrides.

## Setup

Install Julia 1.12.x, then run from this directory:

```powershell
julia --project=.julia_env setup_julia_env.jl
julia --project=.julia_env -e "using Pkg; Pkg.instantiate(); Pkg.precompile()"
```

If `julia` is not on `PATH`, call the full `julia.exe` path.

On this machine Julia was found at:

```powershell
C:\Users\changxiao\AppData\Local\Programs\Julia-1.12.6\bin\julia.exe
```

## Main Commands

Run all independent RL-CDO cases:

```powershell
python .\scripts\run_paper_rl_cdo_bundle.py --case all --variant full --output-dir outputs\paper_rl_cdo_p0_full
```

Run one case:

```powershell
python .\scripts\run_paper_rl_cdo_bundle.py --case A --variant full --output-dir outputs\paper_rl_cdo_p0_a
```

Pass controller tuning overrides:

```powershell
python .\scripts\run_paper_rl_cdo_bundle.py --case C --variant full --output-dir outputs\paper_rl_cdo_probe_c --method-arg deck-guard-margin-m=0.80 --method-arg cdo-lead-gain=0.40
```

Summarize results:

```powershell
python .\scripts\summarize_paper_rl_cdo_results.py outputs\paper_rl_cdo_p0_full --csv outputs\paper_rl_cdo_p0_full\summary.csv
```

Run the prepared P0 probe grid after Julia is available:

```powershell
python .\scripts\run_p0_probe_grid.py --case all
```

Run only CDO gain/disturbance candidates:

```powershell
python .\scripts\run_p0_probe_grid.py --case C --scan cdo
```

## Git Workflow

This directory is intended to become the GitHub-backed working repo. After each meaningful change:

```powershell
git status --short
git add .
git commit -m "Describe the change"
git push
```

Current blocker: the remote is configured as `https://github.com/willchangfineland-crypto/RL-CDO.git`, but this Windows network currently cannot open TCP 443 to `github.com`; retry `git push` after network access recovers.
