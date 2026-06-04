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

## First P0 Fix Pass

Changed in `paper_rl_cdo_controller.jl`:

- Removed duplicate reference feed-forward:
  - old position loop mixed `vel_ref` and `pos_dot_ref`;
  - old attitude loop mixed `rate_ref` and `att_dot_ref`;
  - `vel_ref` and `rate_ref` are already the first-order output references.
- Added deck guard:
  - estimates inertial vertical velocity from body-axis velocity and attitude;
  - predicts deck clearance over a short lookahead;
  - adds collective correction when predicted clearance is too small.

Changed in `run_paper_rl_cdo_cases.jl`:

- Added command-line overrides for `ispa-*`, `deck-guard-*`, `cdo-*`, `rbf-width`, actor/critic limits, and dynamic inversion damping.
- Metadata now records deck-guard and ISPA parameters.

Changed in Python wrappers:

- Added `--method-arg key=value` pass-through.

## Known Blockers

- A-E numerical regression still needs to be run in a Julia-enabled environment.
- This machine/session did not have `julia` on `PATH` during the first clean-up pass.
- A GitHub remote repository name is required before the first push.

## Case E Statement

Case E is a high-speed surrogate / GenHel-compatible adaptation.

Do not describe it as an exact highest-EI SCONE reproduction. The original SCONE ship-motion data, EI touchdown-point extraction code, and original highest-EI point are not available in this workspace.

