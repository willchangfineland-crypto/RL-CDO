# SHMPC Modified Missing-Detail Redesign Report

## Scope

This document records the redesign choices for the parts of `SHMPC_modified.md` / `SHMPC改.md` that were not specified clearly enough to implement as a literal paper replica. The goal is now method-faithful, stable control in the current `GenHel` bundle, not a 1:1 reproduction of unavailable paper assets.

## Redesigned Parts

- Polyhedral RPI tightening was redesigned as disturbance-aware scalar tightening. The observer residual norm increases input and deck margins online.
- The unavailable backward-reachable terminal polytope was redesigned as a contractive terminal funnel. The funnel applies time-varying output boxes near the end of the shrinking horizon.
- The missing touchdown-stage implementation was redesigned as a second short SHMPC phase. After tuning, it is enabled for A-D in the current surrogate, while Case E still uses a safe-entry fallback.
- The paper-style disturbance observer was redesigned as a structured residual observer with disturbance and disturbance-rate states.
- The missing reference generator was redesigned as a smooth full-output reference profile, rather than only a fixed terminal target.

## Current Default Case Strategy

- A/B: use redesigned approach SHMPC plus explicit touchdown-stage SHMPC.
- C/D: use redesigned disturbed SHMPC with move blocking, touchdown stage enabled, and `enable_terminal_set = false`. This preserves positive margins and much better horizontal closure than the earlier safe-entry-only tuning.
- E: use high-speed safe-entry fallback; touchdown stage remains disabled because the current high-speed surrogate is not yet robust to the staged touchdown configuration.

## Final A-E Results

Output directory:

`C:\Users\FDAA\NatoGD-GenHel\standalone_natogd_shmpc_bundle\outputs\shmpc_modified_cases_qualitative`

| Case | Final reason | Feasible fraction | Min deck margin m | Approach min margin m | Touchdown min margin m | X error m | Y error m | Z error m |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | completed | 1.0 | 0.0056 | 0.1712 | 0.0056 | -0.0829 | 0.0204 | -0.1586 |
| B | completed | 1.0 | 0.1566 | 0.1566 | 0.2325 | 0.0886 | 0.0204 | -0.3876 |
| C | completed | 1.0 | 0.0036 | 0.0036 | 0.2729 | 0.1700 | 0.0795 | -0.4441 |
| D | completed | 1.0 | 0.0305 | 0.0305 | 0.2809 | 0.1351 | 0.0523 | -0.4522 |
| E | completed | 1.0 | 0.3825 | 0.3825 | n/a | -1.0539 | 0.7905 | -0.8396 |

## Important Interpretation

The tuned redesigned A-E set now separates into two behaviors. Cases A-D reproduce the paper-inspired staged touchdown logic qualitatively: they complete with explicit touchdown phases, feasible fraction 1.0, and nonnegative recorded margins. Case E is still intentionally conservative and should be read as a high-speed safe-entry fallback rather than a successful full touchdown-stage reproduction.

An important repository-specific discovery is that Cases C and D only retain positive-margin touchdown-stage behavior with `enable_terminal_set = false` in the current GenHel surrogate. That is a local implementation fact, not a claim about the source paper.

## Reproduction Command

```powershell
.\.venv\Scripts\python.exe .\standalone_natogd_shmpc_bundle\scripts\run_shmpc_modified_bundle.py --output-dir .\standalone_natogd_shmpc_bundle\outputs\shmpc_modified_cases_qualitative
```

This wrapper already regenerates the figures. If only the plots need to be rebuilt:

```powershell
.\.venv\Scripts\python.exe .\standalone_natogd_shmpc_bundle\scripts\plot_shmpc_case_ab.py --input-dir .\standalone_natogd_shmpc_bundle\outputs\shmpc_modified_cases_qualitative --output-dir .\standalone_natogd_shmpc_bundle\outputs\shmpc_modified_cases_qualitative\figures_ab
.\.venv\Scripts\python.exe .\standalone_natogd_shmpc_bundle\scripts\plot_shmpc_case_cde.py --input-dir .\standalone_natogd_shmpc_bundle\outputs\shmpc_modified_cases_qualitative --output-dir .\standalone_natogd_shmpc_bundle\outputs\shmpc_modified_cases_qualitative\figures_cde
```
