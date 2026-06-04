# Current Status

## Baseline Before This Clean Workspace

Independent RL-CDO full A-E previously completed numerically, but performance was not acceptable:

| Case | min_deck_margin_m | final_position_error_norm_m |
| --- | ---: | ---: |
| A | 2.3175 | 10.0148 |
| B | 2.3175 | 10.0147 |
| C | -15.3908 | 18.0593 |
| D | -15.5860 | 18.3596 |
| E | -11.0960 | 16.4697 |

## Current Code Pass

Changed in `paper_rl_cdo_controller.jl`:

- Removed duplicate reference feed-forward:
  - old position loop mixed `vel_ref` and `pos_dot_ref`;
  - old attitude loop mixed `rate_ref` and `att_dot_ref`;
  - `vel_ref` and `rate_ref` are already the first-order output references.
- Added deck guard:
  - estimates inertial vertical velocity from body-axis velocity and attitude;
  - predicts deck clearance over a short lookahead;
  - caps unsafe Z reference near the deck;
  - adds both vertical-acceleration and collective correction when predicted clearance is too small.
- Added A/B terminal homing:
  - blends final-window position/velocity/attitude references toward touchdown target;
  - generates body-axis velocity references from inertial terminal position error.
- Upgraded local dynamic inversion:
  - builds speed/pitch scheduled GenHel linearization points;
  - caches scheduled linearization matrices as generated `A_B_*_paper_sched.jld` files;
  - selects the nearest scheduled point online with fixed-trim fallback.
- Recalibrated actor-critic:
  - denser RBF basis;
  - lower actor/critic learning rates and tighter weight bounds.

Changed in `run_paper_rl_cdo_cases.jl`:

- Added command-line overrides for `ispa-*`, `deck-guard-*`, `cdo-*`, `rbf-width`, actor/critic limits, and dynamic inversion damping.
- Metadata now records deck-guard, terminal homing, scheduled linearization, RBF, and Case E surrogate parameters.

Changed in Python wrappers:

- Added `--method-arg key=value` pass-through.

## Known Blockers

- A-E numerical regression still needs to complete; Julia 1.12.6 is installed but first package load/precompile was slow.
- `julia` is not on `PATH`; use `C:\Users\changxiao\AppData\Local\Programs\Julia-1.12.6\bin\julia.exe` or add it to PATH.
- GitHub remote is configured, but the current Windows network cannot connect to `github.com:443`; push is pending network recovery.

## Case E Statement

Case E is a high-speed surrogate / GenHel-compatible adaptation.

Do not describe it as an exact highest-EI SCONE reproduction. The original SCONE ship-motion data, EI touchdown-point extraction code, and original highest-EI point are not available in this workspace.
