# SHMPC Modified Case Environment Report

## Conclusion

The current `run_shmpc_modified_cases.jl` branch is a valid SHMPC-style method adaptation for this repository.
It is not a strict reproduction of the exact paper environment.

The current branch does use the following SHMPC-modified method elements:

- shrinking horizon
- move blocking
- `z0` nominal-state decision
- constraint tightening
- soft terminal safe-entry set
- ancillary correction
- disturbance-observer residual feedback hook

The current branch does not yet include:

- explicit polyhedral RPI set computation from the paper
- explicit backward-reachability terminal polytope
- explicit touchdown-stage controller after the MPC stage
- the original paper plant and inner-loop assets

## Case Similarity To Paper Conditions

### A

Similarity:

- same low-speed landing logic
- same moving-deck objective logic
- same unconstrained-case role

Differences:

- current plant is `GenHel`, not the original paper plant
- current deck motion is the repository ship-motion model, not the original paper dataset
- current default run uses `dt = 0.05`, `horizon_steps = 90`, not the paper grid

Assessment:

- logically similar
- not numerically identical

### B

Similarity:

- same low-speed landing logic
- same moving-deck objective logic
- same constrained-case role

Differences:

- same asset differences as Case A
- terminal handling is the modified safe-entry version, not the original paper touchdown-stage stack

Assessment:

- logically similar
- not numerically identical

### C

Similarity:

- same role as "constrained + wind disturbance"
- uses CETI-based disturbance path in the current repository

Differences:

- current CETI settings are repository-adapted, not the exact original paper values
- current deck and plant remain repository surrogates

Assessment:

- methodologically similar
- not dataset-identical

### D

Similarity:

- same role as "constrained + disturbance + model mismatch"
- model mismatch is introduced by `prediction_speed_scale`

Differences:

- mismatch mechanism is repository-adapted
- not the exact original identified model mismatch path from the paper

Assessment:

- methodologically similar
- not numerically identical

### E

Similarity:

- same role as the hardest high-speed case
- uses higher target speed `15.43 m/s`

Differences:

- this is a hard high-speed surrogate in the current repository
- it is not the original highest-EI dataset from the paper

Assessment:

- hardest-case surrogate
- not the original highest-EI case

## Current Environment Actually Used

The current modified SHMPC branch uses:

- helicopter plant: `GenHel`
- deck motion: repository ship-motion path from `ship_deck_motion.jl`
- disturbance for C/D/E: `CETI.jl`

It does not use the NATOGD ship-motion or NATOGD airwake path in the current A-E modified benchmark branch.

## Current Test Results

Output directory:

- `C:\Users\FDAA\NatoGD-GenHel\standalone_natogd_shmpc_bundle\outputs\shmpc_modified_cases_current`

Summary:

| Case | feasible_fraction | min_deck_margin_m | terminal_X_m | terminal_Y_m | terminal_Z_m |
|---|---:|---:|---:|---:|---:|
| A | 1.0 | 0.19798 | 0.16901 | 0.44845 | -0.59241 |
| B | 1.0 | 0.20117 | 0.17084 | 0.44778 | -0.59538 |
| C | 1.0 | 0.06808 | 0.26990 | 0.45880 | -0.46588 |
| D | 1.0 | 0.10182 | 0.25954 | 0.51211 | -0.50201 |
| E | 1.0 | 0.09150 | -1.20961 | 0.66023 | -0.48150 |

## Practical Recommendation

If the goal is:

- use an actual SHMPC-style controller
- keep it stable in the current repository
- evaluate it on A-E style cases

then the current modified branch is the correct baseline.

If the goal later changes back to:

- exact paper terminal-set math
- exact touchdown-stage reproduction
- exact original environment

then a different paper-faithful branch should be continued separately.
