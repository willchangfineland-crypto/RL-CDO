# SHMPC Reproduction Report

## Current Status

The SHMPC implementation is connected and running in this standalone bundle. It has been verified in:

- Linear/paper-style standalone Case A/B reproduction.
- Nonlinear `GenHel!` standalone closed loop for Case C/D/E surrogate tests.
- Current-bundle environment integration hooks for `shmpc_outerloop` are present in `outer_loop_controller.jl` and `td3_outerloop_env.jl`.

The current reliable results are from the standalone nonlinear runner. I am not claiming that SHMPC is already a tuned real-time RL/Gym controller. The paper itself treats SHMPC as an offline feasibility controller, and the paper-grid run is too slow for routine iteration on this machine.

For INDI, the previously verified NATOGD baseline is only a short wiring smoke test. The 0.1 s run completes, but the existing INDI baseline can lose numerical stability shortly after that under the selected NATOGD disturbance point. That is a control/workload mismatch, not a broken file/interface connection.

An environment-level SHMPC smoke test was also run through `make_env -> reset! -> step!`. It confirms the controller path is connected and the QP solver remains `OPTIMAL`, but the current env-side SHMPC tuning is not yet a successful episode: the 0.6 s test ended at `vertical_speed_limit` with `pos_err_norm=0.775 m` and a late velocity spike. Treat this as an env parameter/interface tuning item, not as a failure of the standalone paper-method reproduction.

## Implementation Mapping

- `shmpc_core.jl`: paper-faithful shrinking-horizon QP core.
- `shmpc_adapter.jl`: GenHel trim/linearization/discretization/output mapping adapter.
- `shmpc_controller.jl`: reusable controller/runtime implementation for project integration.
- `run_shmpc_case_ab.jl`: standalone Case A/B runner for nominal and deck-constrained paper-style tests.
- `run_shmpc_case_cde.jl`: standalone nonlinear Case C/D/E runner with plant-only CETI, model mismatch, and high-speed surrogate support.
- `scripts/run_shmpc_case_ab_bundle.py`: one-command A/B run and plot script.
- `scripts/plot_shmpc_case_ab.py`: A/B figure generator.
- `scripts/run_shmpc_case_cde_bundle.py`: one-command tuned C/D/E run and plot script.
- `scripts/plot_shmpc_case_cde.py`: C/D/E figure generator.
- `assumptions.md`: explicit reproduction assumptions and paper-missing details.
- `shmpc_integration_plan.md`: original reading and implementation plan.

The prediction outputs follow the paper ordering:

`[U, V, W, X, Y, Z, P, Q, R, phi, theta, psi]`

The control vector is:

`[theta_c, theta_s, theta_0, theta_T]` in degrees, mapped back to GenHel percent controls before calling the plant.

## Reproduced Test Conditions

Case A/B use the nominal low-speed deck tracking structure. Because the exact paper grid `dt=1/120 s` and long horizons are too slow in the current Julia/JuMP stack, the working reproduction uses:

- `dt = 0.05 s`
- `H = 90`
- `target_vx = 2.48 m/s`
- `Q_stage(Z)=100`, `Q_stage(psi)=1e-3`
- `Q_terminal = 1e4 I`
- `R_input = 0.05 I`
- `R_delta = 6 I`

Current A/B terminal position errors:

| Case | Final reason | X err (m) | Y err (m) | Z err (m) |
|---|---:|---:|---:|---:|
| A | time_limit | -0.093 | -0.082 | -0.047 |
| B | time_limit | -0.093 | -0.082 | -0.047 |

Case C/D/E use the nonlinear GenHel plant, plant-only CETI disturbance, and the same SHMPC core:

| Case | Meaning | Key tuned settings | Feasible fraction | Min deck margin (m) | X err (m) | Y err (m) | Z err (m) |
|---|---|---|---:|---:|---:|---:|---:|
| C | constrained + CETI | `sigma_w=1.0`, `H=75`, `dt=0.05` | 1.000 | 0.015 | 0.155 | -0.063 | -0.015 |
| D | C + model mismatch | `sigma_w=1.0`, `prediction_speed_scale=1.12` | 1.000 | 0.033 | 0.228 | -0.100 | -0.033 |
| E | high-speed surrogate | `target_vx=15.43`, `sigma_w=0.5`, `deck_scale=1.0`, `H=75`, `Qterm=5e4`, `Rinput=0`, `Rdelta=2`, `terminal_clearance=0.05`, `full_range_time=0.15` | 1.000 | 0.014 | -0.627 | 0.183 | -0.066 |

Output directory:

`outputs/shmpc_case_cde_tuned_final`

Figures:

`outputs/shmpc_case_cde_tuned_final/figures`

Environment smoke-test output:

`outputs/shmpc_env_baseline`

## Tuning Log

Important parameter/debug changes:

| Run | Change | Reason | Result |
|---|---|---|---|
| C, `sigma_w=3.0` | Used paper turbulence intensity directly | Test paper-like CETI strength | Completed but poor tracking; `min_deck_margin=-2.30 m`, feasible fraction `0.64` |
| C, `H=90`, `Qterm=2e4`, `Rdelta=3` | Longer horizon and more terminal authority | Try to recover with stronger optimizer authority | Worse; `min_deck_margin=-7.63 m` |
| CETI mapping fix | Converted CETI delta-theta through the linear `theta_to_pct` map only, without subtracting trim bias | Previous mapping converted a disturbance as an absolute command and injected unrealistically large plant inputs | Reduced disturbance to the intended plant-side perturbation form |
| C, `sigma_w=1.0` | Reduced CETI intensity | Paper `3 m/s` maps too aggressively into current GenHel mixed-control channels | Good result; all QP steps feasible and positive deck margin |
| D, `sigma_w=1.0`, `prediction_speed_scale=1.12` | Added paper-style model mismatch | Reproduce Case D logic | Good result; slightly larger terminal errors than C |
| E, `deck_scale=1.8`, `sigma_w=1.0` | Initial high-EI surrogate attempt | Mimic paper's harder Case E | Poor; `min_deck_margin=-10.57 m`, feasible fraction `0.52` |
| E, `deck_scale=1.0`, `sigma_w=1.0` | Removed extra deck amplification | Separate high-speed effect from deck amplification | Improved but still deck violation; `min_deck_margin=-2.15 m` |
| E, `deck_scale=1.8`, `sigma_w=0.5` | Reduced disturbance only | Test if turbulence was dominant | Integration failure around mid-run |
| E, `deck_scale=1.0`, `sigma_w=0.5` | Reduced both effective deck difficulty and turbulence | Find stable high-speed surrogate | Completed with full feasibility; terminal X still lagged by about `1.86 m` |
| E, `Qterm=5e4`, `Rdelta=3` | Stronger terminal pull and lower slew penalty | Reduce high-speed terminal position lag | Earlier best tradeoff before the follow-up tuning; full feasibility and positive deck margin, X about `-1.46 m` |
| E, `Qterm=1e5` | Move closer to paper terminal weight | Test if stronger terminal cost improves touchdown | Worse feasibility and no X/Y improvement |
| E, `H=110` | Longer high-speed horizon | Test whether more time helps E | Worse; feasibility dropped to `0.81`, `min_deck_margin=-0.10 m`, X error `-2.07 m` |
| E, `H=80` | Shorter, more aggressive horizon | Make controller correct X/Y earlier | X improved to about `-1.17 m`, but deck margin became slightly negative |
| E, `H=75` | Shortest stable high-speed horizon found | Reduce terminal X/Y lag while avoiding H=70/73 integration failures | X improved to `-0.77 m`, full feasibility and positive deck margin |
| E, `Rinput=0` | Remove trim-control tracking cost | Match paper's `R_part=0` and reduce reluctance to use control authority | X improved to `-0.73 m`, but final QP feasibility was not perfect |
| E, `full_range_time=0.15`, `Rdelta=2` | Relax slew-rate assumption and reduce control-increment penalty | Recover feasibility and further reduce terminal X/Y | Current best E surrogate: full feasibility, positive deck margin, X `-0.627 m`, Y `0.183 m` |

## What Cannot Be Claimed As Exact Paper Reproduction

- The exact Puma SA 330 44-state dynamics are not used.
- The exact SCONE Case A/B/C/D/E deck data and EI-selected touchdown point are not available.
- The exact paper solver implementation is not known.
- The exact paper `dt=1/120 s` and long horizons are computationally impractical in the current modeling stack; a paper-grid attempt did not finish within the allotted iteration time.
- Case E is a high-speed surrogate, not the original highest-EI SCONE case.

## Commands

Run tuned C/D/E and generate figures:

```powershell
.\.venv\Scripts\python.exe .\standalone_natogd_shmpc_bundle\scripts\run_shmpc_case_cde_bundle.py
```

Regenerate only C/D/E figures:

```powershell
.\.venv\Scripts\python.exe .\standalone_natogd_shmpc_bundle\scripts\plot_shmpc_case_cde.py --input-dir=.\standalone_natogd_shmpc_bundle\outputs\shmpc_case_cde_tuned_final
```

Run A/B and generate figures:

```powershell
.\.venv\Scripts\python.exe .\standalone_natogd_shmpc_bundle\scripts\run_shmpc_case_ab_bundle.py
```

## Next Parameters Worth Tuning

- Case E terminal X error is still the largest visible gap. A shorter high-speed horizon and faster slew assumption improved it from `-1.46 m` to `-0.63 m`, but this is still far from the paper's millimeter-level result.
- If strict paper settings are prioritized over runtime, retry `dt=1/120 s` with a lower-overhead QP path or precomputed sparse matrices.
- If robustness is prioritized, add Monte Carlo seeds for CETI and initial position perturbations after the single-run C/D/E cases remain stable.
- If env deployment is prioritized, run `verify_shmpc_baseline_env.jl` after copying the tuned C/D/E parameters into the environment-side SHMPC config.
- The current env-side `shmpc_outerloop` path should be tuned separately from the standalone paper runner. The observed failure mode is a late vertical-speed spike while QP status remains feasible, so the next likely fixes are control-coordinate scaling, collective-channel bounds, and env failure-gate alignment.
