# SHMPC Reproduction Assumptions

This bundle is a method reproduction and current-repository adaptation of `paper/SHMPC.pdf`, not a byte-for-byte numerical replay of the original study.

## Paper Details Not Available In The Repository

- The original SCONE ship-motion data and EI-based touchdown-point extraction code are not available here.
- The paper does not provide the numerical `A_d`, `B_d`, and `C_d` matrices.
- The paper does not provide the exact solver package, tolerances, warm-start policy, or regularization.
- The paper uses a Puma SA 330 44-state model; this repository uses the available GenHel nonlinear model and its trim/linearization path.
- The paper control variables are rotor pitch quantities. In this bundle the SHMPC decision vector uses the mixed control coordinates `[theta_c, theta_s, theta_0, theta_T]` in degrees and maps them to GenHel plant percent controls.
- The paper's robustness terminal-error nondimensionalization is not fully specified, so this bundle reports dimensional terminal errors.

## Implementation Assumptions Used Here

- The nonlinear plant is the bundled `GenHel!` model.
- The prediction model is obtained from the current trim point, linearized with `linearize.jl`, discretized, converted to SHMPC output coordinates, and augmented with a constant affine term.
- The stage cost follows the paper's narrow structure: nonzero stage penalties are only `Z` and a very small `psi`; all 12 rigid-body outputs are emphasized mainly at terminal touchdown.
- Disturbances are applied only to the plant. They are not included in the SHMPC prediction model.
- Case C/D use CETI-like turbulence at reduced intensity `sigma_w = 1.0 m/s` because the paper's `3.0 m/s` setting maps to very large disturbances in the current GenHel mixed-control channel.
- Case D model mismatch is represented by `prediction_speed_scale = 1.12` while the nonlinear plant target speed remains unchanged.
- Case E is represented as a high-speed surrogate with `target_vx = 15.43 m/s`; the original highest-EI SCONE deck point is unavailable.
- Case E uses `deck_motion_scale = 1.0` and `sigma_w = 0.5 m/s`; attempts at `deck_motion_scale = 1.8` or stronger CETI caused infeasibility or nonlinear integration failure in the current plant.
- The current best Case E surrogate uses `horizon_steps = 75`, `input_weight = 0`, `delta_weight = 2`, and `input_full_range_time_s = 0.15`. This improves terminal X/Y error in the current GenHel setup but is less paper-faithful than `H_m=550` at `120 Hz` with a `0.25 s` actuator full-range assumption.
- Case E uses `terminal_clearance_m = 0.05` as a safety buffer against nonlinear plant/predictor mismatch while keeping a hard deck constraint.
