# Current SHMPC Status

## Scope

This branch targets practical closed-loop performance in the current GenHel/NATOGD repository.
It does not try to be a strict 1:1 reconstruction of the original paper assets.

The recommended implementation path is:

- `run_shmpc_modified_cases.jl`
- `shmpc_modified_core.jl`

This is the SHMPC branch that currently gives the most stable results in this repository.

## Method Choice

The active SHMPC variant includes:

- shrinking horizon
- move blocking
- `z0` nominal-state decision
- scalar constraint tightening
- ancillary correction
- disturbance-observer residual feedback hook
- explicit touchdown stage when enabled

This is a pragmatic SHMPC adaptation to the current plant and disturbance models.

## Current Recommended Run

From repository root:

```powershell
.\.venv\Scripts\python.exe .\standalone_natogd_shmpc_bundle\scripts\run_shmpc_modified_bundle.py --output-dir .\standalone_natogd_shmpc_bundle\outputs\shmpc_modified_cases_qualitative
```

This wrapper launches each case in a fresh Julia process and then regenerates the plots.
In the current repository, direct single-process `--case=all` execution is not recommended because cross-case state carryover can degrade Cases C and D.

To skip plots:

```powershell
.\.venv\Scripts\python.exe .\standalone_natogd_shmpc_bundle\scripts\run_shmpc_modified_bundle.py --output-dir .\standalone_natogd_shmpc_bundle\outputs\shmpc_modified_cases_qualitative --skip-plots
```

## Current Default Case Strategy

- A/B: approach SHMPC plus explicit touchdown-stage SHMPC with terminal set enabled.
- C/D: move-blocked disturbed touchdown-stage SHMPC with `touchdown_steps = 8` and `enable_terminal_set = false`.
- E: high-speed safe-entry fallback with `touchdown_steps = 0`.

## Current Results

Output directory:

- `C:\Users\FDAA\NatoGD-GenHel\standalone_natogd_shmpc_bundle\outputs\shmpc_modified_cases_qualitative`

Figures:

- `C:\Users\FDAA\NatoGD-GenHel\standalone_natogd_shmpc_bundle\outputs\shmpc_modified_cases_qualitative\figures_ab`
- `C:\Users\FDAA\NatoGD-GenHel\standalone_natogd_shmpc_bundle\outputs\shmpc_modified_cases_qualitative\figures_cde`

Summary metrics:

| Case | strategy | feasible_fraction | min_deck_margin_m | approach_min_deck_margin_m | touchdown_min_deck_margin_m | final_X_m | final_Y_m | final_Z_m |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A | touchdown-stage | 1.0 | 0.006 | 0.171 | 0.006 | -0.083 | 0.020 | -0.159 |
| B | touchdown-stage | 1.0 | 0.157 | 0.157 | 0.233 | 0.089 | 0.020 | -0.388 |
| C | touchdown-stage | 1.0 | 0.004 | 0.004 | 0.273 | 0.170 | 0.080 | -0.444 |
| D | touchdown-stage | 1.0 | 0.030 | 0.030 | 0.281 | 0.135 | 0.052 | -0.452 |
| E | safe-entry fallback | 1.0 | 0.382 | 0.382 | n/a | -1.054 | 0.790 | -0.840 |

## Interpretation

What is already good:

- all A-E runs finish without integration failure
- all A-E runs keep `feasible_fraction = 1.0`
- all constrained cases keep positive recorded deck margin
- Cases C and D now complete with explicit touchdown stages and small final horizontal errors
- the SHMPC controller is genuinely in the closed loop, not an isolated optimization demo

What is still weak:

- baseline SHMPC still has smaller terminal-state norms in the A-E comparison
- Cases C and D currently need `enable_terminal_set = false` to preserve positive-margin touchdown-stage completion
- case `E` is still a conservative high-speed safe-entry fallback rather than a full touchdown-stage reproduction

## Recommendation

If the goal is:

- use SHMPC in the current repository
- keep the aircraft controllable
- reproduce the qualitative staged behavior of the two papers as closely as the current surrogate allows

then this modified SHMPC branch is the correct baseline to build on.

If the goal changes back to:

- strict paper-faithful terminal-set math
- exact touchdown-stage reproduction for the highest-energy case
- original-model-level agreement

then the separate `run_shmpc_mod_paperabc_di.jl` exploration path should be resumed instead.
