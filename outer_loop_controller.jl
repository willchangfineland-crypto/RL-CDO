"""
outer_loop_controller.jl

Outer-loop hover controller for GenHel/GenHel_DI with NED coordinates.

This file supports four baseline modes:
- `:pid_like_outerloop`
  historical hover baseline that outputs DI stick-like increments
  `[delta_lat, delta_lon, delta_col, delta_ped]`.
- `:accel_di_outerloop`
  horizontal accel-command dynamic inversion baseline with outer-loop command
  outputs `[phi_cmd, theta_cmd, vz_cmd, yawrate_cmd]`.
- `:lqi_outerloop`
  practical 10-state near-hover LQI baseline with position integrators and
  conservative command smoothing in the same outer-loop command space.
- `:indi_outerloop`
  hybrid outer-loop INDI baseline that incrementally updates
  `[phi_cmd, theta_cmd, vz_cmd, yawrate_cmd]` while leaving the existing
  rate-tracking DI inner loop untouched.

The LQI design here is intentionally controller-oriented rather than a
full-order helicopter reproduction:
- LQI adds x/y/z position integrators to reject steady disturbances in hover.
- Yaw integral is omitted in v1 to keep the first implementation conservative.
- Command effort, saturation, rate limiting, and low-pass filtering are
  emphasized to suppress bad outliers in a constrained hover box.
"""

using LinearAlgebra

const OL_M2FT = 3.28084
const OL_FT2M = 0.3048

const BASELINE_MODE_PID_LIKE = :pid_like_outerloop
const BASELINE_MODE_ACCEL_DI = :accel_di_outerloop
const BASELINE_MODE_LQI = :lqi_outerloop
const BASELINE_MODE_INDI = :indi_outerloop
const BASELINE_MODE_SHMPC = :shmpc_outerloop

const BASELINE_OUTPUT_INNER_DELTA = :inner_delta
const BASELINE_OUTPUT_OUTER_CMD = :outer_cmd
const BASELINE_OUTPUT_ABSOLUTE_PLANT_U = :absolute_plant_u

function normalize_baseline_mode(mode)
    mode_key = lowercase(strip(string(mode)))
    if mode_key in ("legacy_outerloop", "legacy", "pid_like_outerloop", "pid_like")
        return BASELINE_MODE_PID_LIKE
    elseif mode_key in ("accel_di_outerloop", "accel_di", "di_outerloop")
        return BASELINE_MODE_ACCEL_DI
    elseif mode_key in ("lqi_outerloop", "lqi")
        return BASELINE_MODE_LQI
    elseif mode_key in ("indi_outerloop", "indi")
        return BASELINE_MODE_INDI
    elseif mode_key in ("shmpc_outerloop", "shmpc", "shmpc_abs_u", "shmpc_direct")
        return BASELINE_MODE_SHMPC
    end
    error("Unknown baseline_mode: $(mode). Use pid_like_outerloop / accel_di_outerloop / lqi_outerloop / indi_outerloop / shmpc_outerloop.")
end

function baseline_output_semantics(mode)
    mode_sym = mode isa Symbol ? mode : normalize_baseline_mode(mode)
    if mode_sym == BASELINE_MODE_PID_LIKE
        return BASELINE_OUTPUT_INNER_DELTA
    elseif mode_sym == BASELINE_MODE_SHMPC
        return BASELINE_OUTPUT_ABSOLUTE_PLANT_U
    end
    return BASELINE_OUTPUT_OUTER_CMD
end

mutable struct OuterLoopControllerConfig
    mode::Symbol
    kp::Vector{Float64}              # legacy position error gain [1/s^2]
    kd::Vector{Float64}              # legacy relative velocity gain [1/s]
    ki::Vector{Float64}              # legacy position integral gain [1/s^3]
    int_e_max::Vector{Float64}       # legacy integral clamp [ft*s]
    a_cmd_max::Vector{Float64}       # legacy accel command clamp [ft/s^2]
    box_half_ft::Vector{Float64}     # legacy safety box half-size [ft]
    u_min::Vector{Float64}           # command lower bounds, in active command space
    u_max::Vector{Float64}           # command upper bounds, in active command space
    u_rate_limit::Vector{Float64}    # command slew-rate limit [command_unit/s]
    kp_psi::Float64                  # legacy yaw angle P gain -> yaw-rate command [1/s]
    kd_r::Float64                    # legacy yaw-rate damping gain [1]
    att_cmd_limit_rad::Float64       # legacy max |phi/theta command around trim| [rad]
    att_p_gain::Float64              # legacy attitude error -> p/q command gain [1/s]
    vz_cmd_horizon_s::Float64        # legacy accel-to-vz command horizon [s]
    vz_cmd_gain::Float64             # legacy (vz - vz_cmd) -> delta_col gain
    g_ft::Float64                    # gravity [ft/s^2] for legacy fallback mapping
    use_calibrated_accel_mapping::Bool
    strict_box_z::Bool
    calib_eps::Float64
    calib_regularization::Float64
    di_kp_xy::Vector{Float64}        # accel-DI horizontal gains [1/s^2], x/y in meters
    di_kd_xy::Vector{Float64}        # accel-DI horizontal damping [1/s]
    di_ki_xy::Vector{Float64}        # accel-DI horizontal integral gains [1/s^3]
    di_int_e_max_xy::Vector{Float64} # accel-DI horizontal integral clamp [m*s]
    di_acc_max_xy::Vector{Float64}   # accel-DI horizontal acceleration clamp [m/s^2]
    di_g_eff::Float64                # accel-DI effective gravity [m/s^2]
    di_tilt_max_rad::Float64         # accel-DI max commanded tilt delta [rad]
    di_use_trim_comp::Bool           # accel-DI add trim roll/pitch back
    di_accel_lpf_tau_s::Float64      # accel-DI horizontal accel LPF [s]
    di_kp_z::Float64                 # accel-DI vertical position gain
    di_kd_z::Float64                 # accel-DI vertical speed gain
    di_ki_z::Float64                 # accel-DI vertical integral gain
    di_int_e_max_z::Float64          # accel-DI vertical integral clamp [m*s]
    di_vz_max::Float64               # accel-DI vertical speed clamp [m/s]
    di_kp_psi::Float64               # accel-DI yaw hold proportional gain
    di_kd_r::Float64                 # accel-DI yaw-rate damping gain
    lqi_nominal_dt_s::Float64        # nominal design rate; tuned around 50 Hz
    lqi_g::Float64                   # gravity used in surrogate model [m/s^2]
    lqi_a_vxy::Float64               # surrogate horizontal velocity damping [1/s]
    lqi_a_vz::Float64                # surrogate vertical velocity damping [1/s]
    lqi_x_max::Vector{Float64}       # state normalization scales
    lqi_u_max_design::Vector{Float64}# input normalization scales for synthesis
    lqi_qn_diag::Vector{Float64}     # normalized Q diagonal
    lqi_rn_diag::Vector{Float64}     # normalized R diagonal
    lqi_int_limit::Vector{Float64}   # x/y/z position integral clamp [m*s]
    lqi_use_backcalc::Bool           # optional anti-windup back-calculation
    lqi_k_aw::Float64                # optional anti-windup gain
    lqi_lpf_tau::Vector{Float64}     # per-channel output LPF constants [s]
    lqi_use_trim_comp::Bool          # add trim roll/pitch to absolute commands
    indi_pos_kp::Vector{Float64}     # outer INDI position-error -> desired accel gain
    indi_vel_kd::Vector{Float64}     # outer INDI velocity-error -> desired accel gain
    indi_pos_ki::Vector{Float64}     # outer INDI position-integral -> desired accel gain
    indi_acc_limit::Vector{Float64}  # desired inertial acceleration clamp [m/s^2]
    indi_int_limit::Vector{Float64}  # x/y/z position-integrator clamp [m*s]
    indi_vel_lpf_tau_s::Float64      # inertial-velocity measurement LPF [s]
    indi_acc_lpf_tau_s::Float64      # acceleration-estimate LPF [s]
    indi_cmd_lpf_tau::Vector{Float64}# light command LPF before rate limits [s]
    indi_lambda_reg::Float64         # regularization for G_hat pseudo-inverse
    indi_k_indi::Vector{Float64}     # incremental outer-loop gain diag
    indi_k_psi::Float64              # conservative heading-hold gain [1/s]
    indi_yaw_damping::Float64        # mild yaw-rate damping gain
    indi_calib_delta_cmd::Vector{Float64} # [dphi, dtheta, dvz] perturbations
    indi_calib_duration_s::Float64   # per-trial calibration duration [s]
    indi_calib_ignore_s::Float64     # ignore initial transient window [s]
    indi_calib_window_s::Vector{Float64}  # averaging window [start, stop] [s]
    indi_g_hat_default::Matrix{Float64}   # identified/default closed-loop outer effectiveness
    indi_tau_xyz_s::Vector{Float64}       # identified dominant first-response lags [s]
    indi_xy_delay_steps::Vector{Int}      # command/acceleration sync delay for phi/theta [steps]
    indi_z_backcalc_gain::Float64         # vertical-channel anti-windup back-calculation gain
    indi_z_vz_limit_inner::Float64        # inner hybrid vertical-speed demand clamp [m/s]
    indi_hedge_xy::Vector{Float64}        # XY pseudo-control hedging gains
    indi_hedge_z::Float64                 # Z pseudo-control hedging gain
    indi_bias_rate_xy::Vector{Float64}    # slow trim-aware bias adaptation [x, y] [cmd/(m*s)]
    indi_bias_err_clip_xy::Vector{Float64}# bias adaptation position-error clip [m]
    indi_bias_cmd_limit_xy::Vector{Float64} # slow command-bias clamp [phi, theta] [rad]
    indi_split_xy::Bool                   # true => theta-INDI x + phi-hybrid y; false => legacy 2x2 XY INDI
    indi_theta_ax_gain::Float64           # dominant theta_c -> ax gain [m/s^2/rad]
    indi_x_delay_steps::Int               # theta-path sync delay for x channel [steps]
    indi_phi_guidance_kp::Float64         # lateral y->phi guidance P gain [rad/m]
    indi_phi_guidance_kd::Float64         # lateral y->phi guidance D gain [rad/(m/s)]
    indi_phi_guidance_ki::Float64         # lateral y integrator gain [rad/(m*s)]
    indi_phi_guidance_limit_rad::Float64  # lateral phi guidance clamp [rad]
    indi_x_mode::Symbol                   # diagnostic/patch mode for longitudinal command decomposition; :normal keeps x hedge disabled
    indi_theta_hedge_cap_frac::Float64    # optional cap on |theta_hedge| as fraction of x dynamic demand
    shmpc_config::Any                     # full SHMPC adapter configuration bundle
end

function default_outer_loop_config(; box_half_m=0.5, mode="pid_like_outerloop")
    box_half_ft = box_half_m * OL_M2FT
    return OuterLoopControllerConfig(
        normalize_baseline_mode(mode),
        [0.14, 0.14, 0.10],
        [0.38, 0.38, 0.28],
        [0.00, 0.00, 0.03],
        [20.0, 20.0, 40.0],
        [2.2, 2.2, 1.6],
        [box_half_ft, box_half_ft, box_half_ft],
        [-6.0 * pi / 180.0, -6.0 * pi / 180.0, -0.40, -10.0 * pi / 180.0],
        [6.0 * pi / 180.0, 6.0 * pi / 180.0, 0.40, 10.0 * pi / 180.0],
        [8.0 * pi / 180.0, 8.0 * pi / 180.0, 0.60, 15.0 * pi / 180.0],
        0.0,
        0.0,
        8.0 * pi / 180.0,
        2.4,
        0.5,
        0.08,
        32.17,
        false,
        false,
        0.5,
        1e-4,
        [0.90, 0.90],
        [1.80, 1.80],
        [0.00, 0.00],
        [1.0, 1.0],
        [2.5, 2.5],
        9.81,
        15.0 * pi / 180.0,
        true,
        0.20,
        0.30,
        0.35,
        0.02,
        1.0,
        0.30,
        1.20,
        0.35,
        0.02,
        9.81,
        0.8,
        1.2,
        [0.5, 0.5, 0.3, 0.4, 0.4, 0.25, 0.1745, 0.8, 0.8, 0.5],
        [0.1047, 0.1047, 0.4, 0.1745],
        [4.0, 4.0, 6.0, 1.5, 1.5, 2.5, 2.0, 0.35, 0.35, 0.8],
        [2.2, 2.2, 0.9, 0.8],
        [0.8, 0.8, 0.5],
        false,
        1.0,
        [0.22, 0.22, 0.18, 0.15],
        true,
        [0.42, 0.28, 0.35],
        [1.10, 0.85, 0.65],
        [0.030, 0.018, 0.03],
        [0.85, 0.55, 0.7],
        [0.30, 0.22, 0.18],
        0.06,
        0.08,
        [0.12, 0.12, 0.10, 0.12],
        0.25,
        [0.14, 0.07, 0.0],
        0.8,
        0.10,
        [2.0 * pi / 180.0, 2.0 * pi / 180.0, 0.08],
        0.80,
        0.10,
        [0.16, 0.36],
        [
            1.1931 -5.37335 0.0;
            2.31083 1.233 0.0;
            0.10346 0.462172 1.716
        ],
        [0.10, 0.10, 0.14],
        [5, 5],
        0.6,
        0.18,
        [0.45, 0.45],
        0.50,
        [0.0020, 0.0015],
        [0.40, 0.40],
        [1.5 * pi / 180.0, 1.5 * pi / 180.0],
        true,
        -8.9,
        3,
        0.18,
        0.40,
        0.012,
        2.0 * pi / 180.0,
        :normal,
        0.5,
        nothing,
    )
end

struct HeliStateNED
    p_ned::Vector{Float64}           # [x_N, y_E, z_D] [ft]
    v_ned::Vector{Float64}           # [vx_N, vy_E, vz_D] [ft/s]
    euler::Vector{Float64}           # [phi, theta, psi] [rad]
    rates::Vector{Float64}           # [p, q, r] [rad/s]
end

struct DeckStateNED
    p_ned::Vector{Float64}           # [x_N, y_E, z_D] [ft]
    v_ned::Vector{Float64}           # [vx_N, vy_E, vz_D] [ft/s]
    a_ned::Vector{Float64}           # [ax_N, ay_E, az_D] [ft/s^2]
    psi::Float64                     # heading reference [rad]
    psi_dot::Float64                 # yaw-rate reference [rad/s]
end

mutable struct OuterLoopController
    cfg::OuterLoopControllerConfig
    G_horiz::Matrix{Float64}
    g_col::Float64
    a0_ned::Vector{Float64}
    int_e_p::Vector{Float64}
    acc_cmd_xy_filt::Vector{Float64}
    prev_u::Vector{Float64}
    ped_gain::Float64
    trim_phi::Float64
    trim_theta::Float64
    calibrated::Bool
    lqi_gain::Matrix{Float64}
    lqi_gain_dt_s::Float64
    lqi_ctrb_rank::Int
    lqi_int_state::Vector{Float64}
    lqi_filter_state::Vector{Float64}
    indi_int_state::Vector{Float64}
    indi_vel_f::Vector{Float64}
    indi_prev_vel_f::Vector{Float64}
    indi_acc_raw::Vector{Float64}
    indi_acc_f::Vector{Float64}
    indi_cmd_filter_state::Vector{Float64}
    indi_G_hat::Matrix{Float64}
    indi_G_inv::Matrix{Float64}
    indi_calibrated::Bool
    indi_calibration_status::String
    indi_sign_sanity::Vector{Float64}
    indi_lag_estimate_s::Vector{Float64}
    indi_meas_ready::Bool
    indi_last_dt_s::Float64
    indi_warned_explosion::Bool
    indi_sanity_warning_count::Int
    indi_applied_cmd_hist::Matrix{Float64}
    indi_applied_cmd_hist_head::Int
    indi_applied_cmd_hist_count::Int
    indi_theta_dynamic_hist::Vector{Float64}
    indi_last_applied_cmd::Vector{Float64}
    indi_kvz_speed_ident::Float64
    indi_tau_vz_speed_ident::Float64
    indi_bias_state::Vector{Float64}
    last_u_raw::Vector{Float64}
    last_u_rate_limited::Vector{Float64}
    last_u_filtered::Vector{Float64}
    last_u_final::Vector{Float64}
    last_rate_limit_flags::Vector{Bool}
    last_saturation_flags::Vector{Bool}
    last_aw_freeze::Vector{Bool}
    last_outer_state::Vector{Float64}
    last_indi_e_pos::Vector{Float64}
    last_indi_e_vel::Vector{Float64}
    last_indi_a_des::Vector{Float64}
    last_indi_a_meas_raw::Vector{Float64}
    last_indi_a_meas_filtered::Vector{Float64}
    last_indi_delta_u_xyz::Vector{Float64}
    last_indi_xy_a_meas_sync::Vector{Float64}
    last_indi_xy_delta_u::Vector{Float64}
    last_indi_hedge_xy::Vector{Float64}
    last_indi_hedge_z::Float64
    last_indi_vz_c_raw::Float64
    last_indi_vz_c_proj::Float64
    last_indi_trim_ref::Vector{Float64}
    last_indi_xy_dynamic::Vector{Float64}
    last_indi_xy_total_raw::Vector{Float64}
    last_indi_xy_total_proj::Vector{Float64}
    last_indi_theta_x_des_accel::Float64
    last_indi_theta_x_meas_accel_sync::Float64
    last_indi_theta_x_delta_cmd::Float64
    last_indi_theta_x_dynamic_sync::Float64
    last_indi_theta_x_hedge::Float64
    last_indi_phi_y_guidance::Float64
    last_indi_x_delay_cmd::Float64
    last_indi_xy_gate::Vector{Bool}
    shmpc_runtime::Any
end

function OuterLoopController(cfg::OuterLoopControllerConfig=default_outer_loop_config())
    g_fallback = copy(cfg.indi_g_hat_default)
    ctl = OuterLoopController(
        cfg,
        Matrix{Float64}(I, 2, 2),
        1.0,
        zeros(3),
        zeros(3),
        zeros(2),
        zeros(4),
        1.0,
        0.0,
        0.0,
        false,
        zeros(4, 10),
        -1.0,
        0,
        zeros(3),
        zeros(4),
        zeros(3),
        zeros(3),
        zeros(3),
        zeros(3),
        zeros(3),
        zeros(4),
        copy(g_fallback),
        inv(g_fallback' * g_fallback .+ cfg.indi_lambda_reg .* Matrix{Float64}(I, 3, 3)) * g_fallback',
        false,
        "fallback",
        [sign(g_fallback[2, 1]), sign(g_fallback[1, 2]), sign(g_fallback[3, 3])],
        copy(cfg.indi_tau_xyz_s),
        false,
        0.0,
        false,
        0,
        zeros(4, 64),
        1,
        0,
        zeros(64),
        zeros(4),
        NaN,
        NaN,
        zeros(2),
        zeros(4),
        zeros(4),
        zeros(4),
        zeros(4),
        falses(4),
        falses(4),
        falses(3),
        zeros(10),
        zeros(3),
        zeros(3),
        zeros(3),
        zeros(3),
        zeros(3),
        zeros(3),
        zeros(2),
        zeros(2),
        zeros(2),
        0.0,
        0.0,
        0.0,
        zeros(2),
        zeros(2),
        zeros(2),
        zeros(2),
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        falses(2),
        nothing,
    )
    reset_controller_state!(ctl)
    return ctl
end

@inline function wrap_angle_pi(a::Real)
    return mod(a + pi, 2pi) - pi
end

@inline function controller_output_semantics(ctl::OuterLoopController)
    return baseline_output_semantics(ctl.cfg.mode)
end

function controller_reset_command(ctl::OuterLoopController)
    if ctl.cfg.mode == BASELINE_MODE_SHMPC
        if ctl.shmpc_runtime !== nothing
            return clamp.(copy(ctl.shmpc_runtime.model.u_trim), ctl.cfg.u_min, ctl.cfg.u_max)
        end
        return zeros(4)
    end
    if controller_output_semantics(ctl) == BASELINE_OUTPUT_OUTER_CMD
        phi_trim = if ctl.cfg.mode == BASELINE_MODE_ACCEL_DI
            ctl.cfg.di_use_trim_comp ? ctl.trim_phi : 0.0
        elseif ctl.cfg.mode == BASELINE_MODE_LQI
            ctl.cfg.lqi_use_trim_comp ? ctl.trim_phi : 0.0
        elseif ctl.cfg.mode == BASELINE_MODE_INDI
            ctl.trim_phi
        else
            0.0
        end
        theta_trim = if ctl.cfg.mode == BASELINE_MODE_ACCEL_DI
            ctl.cfg.di_use_trim_comp ? ctl.trim_theta : 0.0
        elseif ctl.cfg.mode == BASELINE_MODE_LQI
            ctl.cfg.lqi_use_trim_comp ? ctl.trim_theta : 0.0
        elseif ctl.cfg.mode == BASELINE_MODE_INDI
            ctl.trim_theta
        else
            0.0
        end
        return clamp.([phi_trim, theta_trim, 0.0, 0.0], ctl.cfg.u_min, ctl.cfg.u_max)
    end
    return zeros(4)
end

function set_pedal_gain!(ctl::OuterLoopController, ped_gain::Real)
    ctl.ped_gain = abs(float(ped_gain)) > 1e-6 ? float(ped_gain) : 1.0
    return ctl
end

function set_trim_attitude!(ctl::OuterLoopController, phi_trim::Real, theta_trim::Real)
    ctl.trim_phi = float(phi_trim)
    ctl.trim_theta = float(theta_trim)
    reset_cmd = controller_reset_command(ctl)
    ctl.prev_u .= reset_cmd
    ctl.lqi_filter_state .= reset_cmd
    ctl.indi_cmd_filter_state .= reset_cmd
    ctl.last_u_filtered .= reset_cmd
    ctl.last_u_final .= reset_cmd
    return ctl
end

function initialize_shmpc_runtime!(
    ctl::OuterLoopController;
    start_time_s::Real=0.0,
    ship_motion_state_fn::Function=t -> ShipDeckMotion.ship_motion_state(t),
    stage_reference_fn=nothing,
    terminal_reference_fn=nothing,
    deck_plane_fn=nothing,
)
    ctl.cfg.mode == BASELINE_MODE_SHMPC || error("initialize_shmpc_runtime! requires baseline mode shmpc_outerloop")
    ctl.cfg.shmpc_config === nothing && error("SHMPC mode requires cfg.shmpc_config")
    rt = shmpc_initialize_runtime(ctl.cfg.shmpc_config)
    shmpc_set_ship_motion_fn!(rt, ship_motion_state_fn)
    shmpc_set_reference_overrides!(
        rt;
        stage_reference_fn=stage_reference_fn,
        terminal_reference_fn=terminal_reference_fn,
        deck_plane_fn=deck_plane_fn,
    )
    shmpc_reset_runtime!(rt; start_time_s=start_time_s, u_init=rt.model.u_trim)
    ctl.shmpc_runtime = rt
    ctl.cfg.u_min .= rt.cfg.u_min
    ctl.cfg.u_max .= rt.cfg.u_max
    ctl.cfg.u_rate_limit .= (rt.cfg.u_max .- rt.cfg.u_min) ./ max(rt.cfg.input_full_range_time_s, 1.0e-6)
    prime_controller_command_state!(ctl, rt.model.u_trim)
    return rt
end

function reset_controller_state!(ctl::OuterLoopController)
    if ctl.cfg.mode == BASELINE_MODE_SHMPC && ctl.shmpc_runtime !== nothing
        shmpc_reset_runtime!(ctl.shmpc_runtime; start_time_s=0.0, u_init=ctl.shmpc_runtime.model.u_trim)
    end
    ctl.int_e_p .= 0.0
    ctl.acc_cmd_xy_filt .= 0.0
    ctl.lqi_int_state .= 0.0
    ctl.indi_int_state .= 0.0
    ctl.indi_bias_state .= 0.0
    ctl.indi_vel_f .= 0.0
    ctl.indi_prev_vel_f .= 0.0
    ctl.indi_acc_raw .= 0.0
    ctl.indi_acc_f .= 0.0
    ctl.indi_meas_ready = false
    ctl.indi_last_dt_s = 0.0
    ctl.indi_warned_explosion = false
    ctl.indi_sanity_warning_count = 0
    ctl.last_outer_state .= 0.0
    ctl.last_indi_e_pos .= 0.0
    ctl.last_indi_e_vel .= 0.0
    ctl.last_indi_a_des .= 0.0
    ctl.last_indi_a_meas_raw .= 0.0
    ctl.last_indi_a_meas_filtered .= 0.0
    ctl.last_indi_delta_u_xyz .= 0.0
    ctl.last_indi_xy_a_meas_sync .= 0.0
    ctl.last_indi_xy_delta_u .= 0.0
    ctl.last_indi_hedge_xy .= 0.0
    ctl.last_indi_hedge_z = 0.0
    ctl.last_indi_vz_c_raw = 0.0
    ctl.last_indi_vz_c_proj = 0.0
    ctl.last_indi_trim_ref .= [ctl.trim_phi, ctl.trim_theta]
    ctl.last_indi_xy_dynamic .= 0.0
    ctl.last_indi_xy_total_raw .= [ctl.trim_phi, ctl.trim_theta]
    ctl.last_indi_xy_total_proj .= [ctl.trim_phi, ctl.trim_theta]
    ctl.last_indi_theta_x_des_accel = 0.0
    ctl.last_indi_theta_x_meas_accel_sync = 0.0
    ctl.last_indi_theta_x_delta_cmd = 0.0
    ctl.last_indi_theta_x_dynamic_sync = 0.0
    ctl.last_indi_theta_x_hedge = 0.0
    ctl.last_indi_phi_y_guidance = 0.0
    ctl.last_indi_x_delay_cmd = 0.0
    ctl.last_indi_xy_gate .= false
    ctl.last_rate_limit_flags .= false
    ctl.last_saturation_flags .= false
    ctl.last_aw_freeze .= false
    reset_cmd = controller_reset_command(ctl)
    ctl.prev_u .= reset_cmd
    ctl.indi_last_applied_cmd .= reset_cmd
    ctl.indi_applied_cmd_hist .= reshape(repeat(reset_cmd, 64), 4, 64)
    ctl.indi_applied_cmd_hist_head = 1
    ctl.indi_applied_cmd_hist_count = size(ctl.indi_applied_cmd_hist, 2)
    ctl.indi_theta_dynamic_hist .= 0.0
    ctl.lqi_filter_state .= reset_cmd
    ctl.indi_cmd_filter_state .= reset_cmd
    ctl.last_u_raw .= reset_cmd
    ctl.last_u_rate_limited .= reset_cmd
    ctl.last_u_filtered .= reset_cmd
    ctl.last_u_final .= reset_cmd
    ctl.last_indi_vz_c_proj = reset_cmd[3]
    return ctl
end

function prime_controller_command_state!(ctl::OuterLoopController, u_cmd::AbstractVector{<:Real})
    u_vec = collect(float.(u_cmd))
    if ctl.cfg.mode == BASELINE_MODE_SHMPC && ctl.shmpc_runtime !== nothing
        ctl.shmpc_runtime.u_prev_abs .= u_vec
    end
    ctl.prev_u .= u_vec
    ctl.indi_last_applied_cmd .= u_vec
    ctl.indi_applied_cmd_hist .= reshape(repeat(u_vec, 64), 4, 64)
    ctl.indi_applied_cmd_hist_head = 1
    ctl.indi_applied_cmd_hist_count = size(ctl.indi_applied_cmd_hist, 2)
    ctl.indi_cmd_filter_state .= u_vec
    ctl.last_u_raw .= u_vec
    ctl.last_u_rate_limited .= u_vec
    ctl.last_u_filtered .= u_vec
    ctl.last_u_final .= u_vec
    ctl.last_rate_limit_flags .= false
    ctl.last_saturation_flags .= false
    ctl.last_indi_vz_c_proj = u_vec[3]
    return ctl
end

function apply_command_limits!(ctl::OuterLoopController, u_raw::AbstractVector{<:Real}, dt::Real)
    u_vec = collect(float.(u_raw))
    ctl.last_u_raw .= u_vec
    ctl.last_u_rate_limited .= u_vec
    ctl.last_u_filtered .= u_vec
    ctl.last_u_final .= u_vec
    ctl.last_rate_limit_flags .= false
    ctl.last_saturation_flags .= false
    ctl.last_aw_freeze .= false
    ctl.prev_u .= u_vec
    return u_vec
end

function deck_state_from_point(
    p_ned::AbstractVector{<:Real};
    v_ned=zeros(3),
    a_ned=zeros(3),
    psi=0.0,
    psi_dot=0.0,
)
    return DeckStateNED(
        collect(float.(p_ned)),
        collect(float.(v_ned)),
        collect(float.(a_ned)),
        float(psi),
        float(psi_dot),
    )
end

function inertial_velocity_from_body_state(x::AbstractVector{<:Real})
    u = float(x[1]); v = float(x[2]); w = float(x[3])
    phi = float(x[7]); theta = float(x[8]); psi = float(x[9])

    vx = u * cos(theta) * cos(psi) +
         v * (sin(phi) * sin(theta) * cos(psi) - cos(phi) * sin(psi)) +
         w * (cos(phi) * sin(theta) * cos(psi) + sin(phi) * sin(psi))

    vy = u * cos(theta) * sin(psi) +
         v * (sin(phi) * sin(theta) * sin(psi) + cos(phi) * cos(psi)) +
         w * (cos(phi) * sin(theta) * sin(psi) - sin(phi) * cos(psi))

    vz = -u * sin(theta) +
         v * sin(phi) * cos(theta) +
         w * cos(phi) * cos(theta)

    return [vx, vy, vz]
end

function heli_state_from_genhel_state(x::AbstractVector{<:Real})
    return HeliStateNED(
        [float(x[10]), float(x[11]), float(x[12])],
        inertial_velocity_from_body_state(x),
        [float(x[7]), float(x[8]), float(x[9])],
        [float(x[4]), float(x[5]), float(x[6])],
    )
end

function apply_box_safety(
    a_cmd::AbstractVector{<:Real},
    e_p::AbstractVector{<:Real},
    e_v::AbstractVector{<:Real},
    dt::Real,
    box_half_ft::AbstractVector{<:Real},
)
    a_safe = collect(float.(a_cmd))
    dt2 = float(dt)^2
    if dt2 <= 0.0
        return a_safe
    end

    for i in 1:3
        box = float(box_half_ft[i])
        ei = float(e_p[i])
        vi = float(e_v[i])
        ai = float(a_safe[i])

        if ei > box
            a_safe[i] = min(ai, 0.0)
            continue
        elseif ei < -box
            a_safe[i] = max(ai, 0.0)
            continue
        end

        e_next = ei + vi * dt + 0.5 * ai * dt2
        if e_next > box
            a_max = (box - ei - vi * dt) * 2.0 / dt2
            a_safe[i] = min(ai, a_max)
        elseif e_next < -box
            a_min = (-box - ei - vi * dt) * 2.0 / dt2
            a_safe[i] = max(ai, a_min)
        else
            a_safe[i] = ai
        end
    end
    return a_safe
end

function filtered_accel_cmd_xy!(
    ctl::OuterLoopController,
    a_cmd_xy::AbstractVector{<:Real},
    dt::Real,
)
    a_vec = collect(float.(a_cmd_xy))
    ctl.acc_cmd_xy_filt .= a_vec
    return copy(ctl.acc_cmd_xy_filt)
end

function regularized_right_pinv(G::AbstractMatrix{<:Real}, lambda_reg::Real)
    Gm = Matrix{Float64}(float.(G))
    λ = max(float(lambda_reg), 1e-8)
    return inv(Gm' * Gm .+ λ .* Matrix{Float64}(I, size(Gm, 2), size(Gm, 2))) * Gm'
end

function delayed_indi_applied_command(ctl::OuterLoopController, delay_steps::Int)
    if ctl.indi_applied_cmd_hist_count <= 0
        return copy(ctl.indi_last_applied_cmd)
    end
    hist_len = size(ctl.indi_applied_cmd_hist, 2)
    eff_delay = clamp(Int(delay_steps), 0, ctl.indi_applied_cmd_hist_count - 1)
    idx = mod1(ctl.indi_applied_cmd_hist_head - eff_delay, hist_len)
    return copy(view(ctl.indi_applied_cmd_hist, :, idx))
end

function delayed_indi_theta_dynamic(ctl::OuterLoopController, delay_steps::Int)
    if ctl.indi_applied_cmd_hist_count <= 0
        return 0.0
    end
    hist_len = length(ctl.indi_theta_dynamic_hist)
    eff_delay = clamp(Int(delay_steps), 0, ctl.indi_applied_cmd_hist_count - 1)
    idx = mod1(ctl.indi_applied_cmd_hist_head - eff_delay, hist_len)
    return float(ctl.indi_theta_dynamic_hist[idx])
end

function record_indi_applied_command!(ctl::OuterLoopController, u_applied::AbstractVector{<:Real})
    ctl.cfg.mode == BASELINE_MODE_INDI || return ctl
    u_vec = collect(float.(u_applied))
    hist_len = size(ctl.indi_applied_cmd_hist, 2)
    next_idx = mod1(ctl.indi_applied_cmd_hist_head + 1, hist_len)
    ctl.indi_applied_cmd_hist[:, next_idx] .= u_vec
    ctl.indi_theta_dynamic_hist[next_idx] = u_vec[2] - ctl.trim_theta - ctl.indi_bias_state[2]
    ctl.indi_applied_cmd_hist_head = next_idx
    ctl.indi_applied_cmd_hist_count = min(ctl.indi_applied_cmd_hist_count + 1, hist_len)
    ctl.indi_last_applied_cmd .= u_vec
    ctl.prev_u .= u_vec
    ctl.last_indi_vz_c_proj = u_vec[3]
    return ctl
end

function fallback_outer_indi_effectiveness()
    return [
        1.1931 -5.37335 0.0;
        2.31083 1.233 0.0;
        0.10346 0.462172 1.716
    ]
end

function set_indi_effectiveness!(
    ctl::OuterLoopController,
    G_hat::AbstractMatrix{<:Real};
    status::AbstractString="calibrated",
    sign_sanity::AbstractVector{<:Real}=[0.0, 0.0, 0.0],
    lag_estimate_s::AbstractVector{<:Real}=fill(NaN, 3),
)
    Gm = Matrix{Float64}(float.(G_hat))
    if size(Gm) != (3, 3) || any(!isfinite, Gm)
        Gm = copy(ctl.cfg.indi_g_hat_default)
        status = "fallback"
    end
    ctl.indi_G_hat .= Gm
    ctl.indi_G_inv .= 0.0
    ctl.indi_G_inv[1:2, 1:2] .= regularized_right_pinv(Gm[1:2, 1:2], ctl.cfg.indi_lambda_reg)
    ctl.indi_calibrated = !startswith(String(status), "fallback")
    ctl.indi_calibration_status = String(status)
    ctl.indi_sign_sanity .= collect(float.(sign_sanity))
    ctl.indi_lag_estimate_s .= collect(float.(lag_estimate_s))
    return ctl
end

function update_indi_measurements!(
    ctl::OuterLoopController,
    heli::HeliStateNED,
    dt_val::Float64,
)
    v_raw = collect(float.(heli.v_ned)) .* OL_FT2M
    if any(!isfinite, v_raw) || dt_val <= 1e-6
        ctl.indi_meas_ready = false
        ctl.indi_last_dt_s = dt_val
        return false
    end

    if !ctl.indi_meas_ready
        ctl.indi_vel_f .= v_raw
        ctl.indi_prev_vel_f .= v_raw
        ctl.indi_acc_raw .= 0.0
        ctl.indi_acc_f .= 0.0
        ctl.indi_meas_ready = true
        ctl.indi_last_dt_s = dt_val
        return false
    end

    αv = clamp(dt_val / (max(ctl.cfg.indi_vel_lpf_tau_s, 0.0) + dt_val), 0.0, 1.0)
    αa = clamp(dt_val / (max(ctl.cfg.indi_acc_lpf_tau_s, 0.0) + dt_val), 0.0, 1.0)
    vel_prev = copy(ctl.indi_vel_f)
    ctl.indi_vel_f .+= αv .* (v_raw .- ctl.indi_vel_f)
    ctl.indi_prev_vel_f .= vel_prev
    ctl.indi_acc_raw .= (ctl.indi_vel_f .- vel_prev) ./ dt_val
    if any(!isfinite, ctl.indi_acc_raw)
        ctl.indi_acc_raw .= 0.0
        ctl.indi_last_dt_s = dt_val
        return false
    end
    ctl.indi_acc_f .+= αa .* (ctl.indi_acc_raw .- ctl.indi_acc_f)
    ctl.indi_last_dt_s = dt_val
    return all(isfinite, ctl.indi_acc_f)
end

function lqi_design_matrices(cfg::OuterLoopControllerConfig)
    nx = 10
    nu = 4
    A = zeros(nx, nx)
    B = zeros(nx, nu)

    A[1, 4] = 1.0
    A[2, 5] = 1.0
    A[3, 6] = 1.0
    A[4, 4] = -cfg.lqi_a_vxy
    A[5, 5] = -cfg.lqi_a_vxy
    A[6, 6] = -cfg.lqi_a_vz
    A[8, 1] = 1.0
    A[9, 2] = 1.0
    A[10, 3] = 1.0

    # Sign convention follows the existing hover baseline:
    # - e_x/e_y/e_z = ref - actual in the deck/inertial NED frame, with z positive down.
    # - positive phi_c is the existing right-wing-down roll command.
    # - positive theta_c is the existing nose-up pitch command.
    # - positive yawrate_c follows the existing inner-loop yaw-rate command sign.
    B[4, 2] = cfg.lqi_g
    B[5, 1] = -cfg.lqi_g
    B[6, 3] = cfg.lqi_a_vz
    B[7, 4] = -1.0

    Q = Diagonal(cfg.lqi_qn_diag ./ (cfg.lqi_x_max .^ 2))
    R = Diagonal(cfg.lqi_rn_diag ./ (cfg.lqi_u_max_design .^ 2))
    return A, B, Q, R
end

function ensure_lqi_gain!(ctl::OuterLoopController, dt::Real)
    dt_val = max(float(dt), 1e-6)
    if ctl.lqi_gain_dt_s > 0.0 && abs(ctl.lqi_gain_dt_s - dt_val) <= 1e-12
        return ctl.lqi_gain
    end

    A, B, Q, R = lqi_design_matrices(ctl.cfg)
    nx, nu = size(B)
    sysc = ss(A, B, Matrix{Float64}(I, nx, nx), zeros(nx, nu))
    sysd = c2d(sysc, dt_val)
    Ad = Matrix(sysd.A)
    Bd = Matrix(sysd.B)
    ctl.lqi_ctrb_rank = rank(ctrb(Ad, Bd))
    if ctl.lqi_ctrb_rank < nx
        @warn "lqi_outerloop surrogate model controllability rank is $(ctl.lqi_ctrb_rank)/$(nx); hover gain may be weak."
    end

    try
        ctl.lqi_gain .= Matrix(lqr(Discrete, Ad, Bd, Q, R))
    catch err
        error("Failed to solve LQI Riccati equation for dt=$(round(dt_val, digits=6)) s: $(err)")
    end
    ctl.lqi_gain_dt_s = dt_val
    return ctl.lqi_gain
end

function lqi_error_terms(
    heli::HeliStateNED,
    deck::DeckStateNED,
)
    pos_err_m = (deck.p_ned .- heli.p_ned) .* OL_FT2M
    vel_err_mps = (deck.v_ned .- heli.v_ned) .* OL_FT2M
    yaw_err = wrap_angle_pi(deck.psi - heli.euler[3])
    return pos_err_m, vel_err_mps, yaw_err
end

function update_pid_like_outerloop!(
    ctl::OuterLoopController,
    heli::HeliStateNED,
    deck::DeckStateNED,
    dt_val::Float64;
    enforce_box::Bool=true,
)
    e_p = heli.p_ned .- deck.p_ned
    e_v = heli.v_ned .- deck.v_ned

    ctl.int_e_p .+= e_p .* dt_val
    ctl.int_e_p .= clamp.(ctl.int_e_p, -ctl.cfg.int_e_max, ctl.cfg.int_e_max)

    a_ref = deck.a_ned
    a_cmd = a_ref .- ctl.cfg.kd .* e_v .- ctl.cfg.kp .* e_p .- ctl.cfg.ki .* ctl.int_e_p
    a_cmd = clamp.(a_cmd, -ctl.cfg.a_cmd_max, ctl.cfg.a_cmd_max)

    if enforce_box
        a_cmd = apply_box_safety(a_cmd, e_p, e_v, dt_val, ctl.cfg.box_half_ft)
        if ctl.cfg.strict_box_z
            i = 3
            low_z = (-ctl.cfg.box_half_ft[i] - e_p[i] - e_v[i] * dt_val) * 2.0 / (dt_val^2)
            high_z = (ctl.cfg.box_half_ft[i] - e_p[i] - e_v[i] * dt_val) * 2.0 / (dt_val^2)
            if low_z > high_z
                mid = 0.5 * (low_z + high_z)
                low_z = mid
                high_z = mid
            end
            a_cmd[i] = clamp(a_cmd[i], low_z, high_z)
        end
        a_cmd = clamp.(a_cmd, -ctl.cfg.a_cmd_max, ctl.cfg.a_cmd_max)
    end

    a_xy_cmd = a_cmd[1:2] .- ctl.a0_ned[1:2]

    if ctl.cfg.use_calibrated_accel_mapping
        u_h = pinv(ctl.G_horiz) * a_xy_cmd
        delta_lat = u_h[1]
        delta_lon = u_h[2]
        delta_col = (a_cmd[3] - ctl.a0_ned[3]) / ctl.g_col
    else
        psi = heli.euler[3]
        cpsi = cos(psi)
        spsi = sin(psi)
        a_forward = cpsi * a_cmd[1] + spsi * a_cmd[2]
        a_right = -spsi * a_cmd[1] + cpsi * a_cmd[2]

        phi_tilde = clamp(a_right / ctl.cfg.g_ft, -ctl.cfg.att_cmd_limit_rad, ctl.cfg.att_cmd_limit_rad)
        theta_tilde = clamp(-a_forward / ctl.cfg.g_ft, -ctl.cfg.att_cmd_limit_rad, ctl.cfg.att_cmd_limit_rad)
        phi_cmd = ctl.trim_phi + phi_tilde
        theta_cmd = ctl.trim_theta + theta_tilde

        p_cmd = ctl.cfg.att_p_gain * (phi_cmd - heli.euler[1])
        q_cmd = ctl.cfg.att_p_gain * (theta_cmd - heli.euler[2])
        lat_gain = isdefined(@__MODULE__, :k_lat) ? max(abs(float(k_lat)), 1e-6) : 1.0
        lon_gain = isdefined(@__MODULE__, :k_lon) ? max(abs(float(k_lon)), 1e-6) : 1.0
        delta_lat = p_cmd / lat_gain
        delta_lon = q_cmd / lon_gain

        vz_cmd = deck.v_ned[3] + a_cmd[3] * ctl.cfg.vz_cmd_horizon_s
        delta_col = ctl.cfg.vz_cmd_gain * (heli.v_ned[3] - vz_cmd)
    end

    psi_err = wrap_angle_pi(heli.euler[3] - deck.psi)
    r_err = deck.psi_dot - heli.rates[3]
    r_cmd = deck.psi_dot - ctl.cfg.kp_psi * psi_err + ctl.cfg.kd_r * r_err
    delta_ped = r_cmd / ctl.ped_gain
    ctl.last_outer_state .= 0.0
    return [delta_lat, delta_lon, delta_col, delta_ped]
end

function update_accel_di_outerloop!(
    ctl::OuterLoopController,
    heli::HeliStateNED,
    deck::DeckStateNED,
    dt_val::Float64,
)
    pos_err_m, vel_err_mps, yaw_err = lqi_error_terms(heli, deck)

    ctl.int_e_p[1:2] .+= pos_err_m[1:2] .* dt_val
    ctl.int_e_p[1:2] .= clamp.(ctl.int_e_p[1:2], -ctl.cfg.di_int_e_max_xy, ctl.cfg.di_int_e_max_xy)

    a_cmd_xy_raw = ctl.cfg.di_kp_xy .* pos_err_m[1:2] .+
                   ctl.cfg.di_kd_xy .* vel_err_mps[1:2] .+
                   ctl.cfg.di_ki_xy .* ctl.int_e_p[1:2]
    a_cmd_xy = filtered_accel_cmd_xy!(ctl, a_cmd_xy_raw, dt_val)

    psi = heli.euler[3]
    cpsi = cos(psi)
    spsi = sin(psi)
    g_eff = max(abs(float(ctl.cfg.di_g_eff)), 1e-6)
    tan_tilt_max = tan(max(float(ctl.cfg.di_tilt_max_rad), 0.0))
    theta_tilde = -(cpsi * a_cmd_xy[1] + spsi * a_cmd_xy[2]) / g_eff
    phi_tilde = (cpsi * a_cmd_xy[2] - spsi * a_cmd_xy[1]) / g_eff

    theta_delta = atan(clamp(theta_tilde, -tan_tilt_max, tan_tilt_max))
    phi_delta = atan(clamp(phi_tilde, -tan_tilt_max, tan_tilt_max))
    phi_trim = ctl.cfg.di_use_trim_comp ? ctl.trim_phi : 0.0
    theta_trim = ctl.cfg.di_use_trim_comp ? ctl.trim_theta : 0.0
    phi_cmd = phi_trim + phi_delta
    theta_cmd = theta_trim + theta_delta

    ctl.int_e_p[3] += pos_err_m[3] * dt_val
    ctl.int_e_p[3] = clamp(ctl.int_e_p[3], -ctl.cfg.di_int_e_max_z, ctl.cfg.di_int_e_max_z)
    vz_cmd_raw = ctl.cfg.di_kp_z * pos_err_m[3] +
                 ctl.cfg.di_kd_z * vel_err_mps[3] +
                 ctl.cfg.di_ki_z * ctl.int_e_p[3]
    vz_cmd = clamp(vz_cmd_raw, -ctl.cfg.di_vz_max, ctl.cfg.di_vz_max)

    yawrate_cmd_raw = ctl.cfg.di_kp_psi * yaw_err - ctl.cfg.di_kd_r * heli.rates[3]
    yawrate_cmd = yawrate_cmd_raw

    ctl.last_outer_state .= [pos_err_m; vel_err_mps; yaw_err; ctl.int_e_p[1:3]]
    return [phi_cmd, theta_cmd, vz_cmd, yawrate_cmd]
end

function update_lqi_outerloop!(
    ctl::OuterLoopController,
    heli::HeliStateNED,
    deck::DeckStateNED,
    dt_val::Float64,
)
    ensure_lqi_gain!(ctl, dt_val)
    pos_err_m, vel_err_mps, yaw_err = lqi_error_terms(heli, deck)

    x_o = [
        pos_err_m[1], pos_err_m[2], pos_err_m[3],
        vel_err_mps[1], vel_err_mps[2], vel_err_mps[3],
        yaw_err,
        ctl.lqi_int_state[1], ctl.lqi_int_state[2], ctl.lqi_int_state[3],
    ]
    ctl.last_outer_state .= x_o

    u_dev = -(ctl.lqi_gain * x_o)
    phi_bias = ctl.cfg.lqi_use_trim_comp ? ctl.trim_phi : 0.0
    theta_bias = ctl.cfg.lqi_use_trim_comp ? ctl.trim_theta : 0.0
    u_raw = [
        phi_bias + u_dev[1],
        theta_bias + u_dev[2],
        u_dev[3],
        u_dev[4],
    ]
    ctl.last_u_raw .= u_raw

    ctl.last_u_rate_limited .= u_raw
    ctl.last_rate_limit_flags .= false

    ctl.lqi_filter_state .= u_raw
    ctl.last_u_filtered .= u_raw

    u_cmd = copy(u_raw)
    ctl.last_u_final .= u_cmd
    ctl.last_saturation_flags .= false
    ctl.last_aw_freeze .= false

    ctl.lqi_int_state .+= dt_val .* pos_err_m
    ctl.lqi_int_state .= clamp.(ctl.lqi_int_state, -ctl.cfg.lqi_int_limit, ctl.cfg.lqi_int_limit)
    ctl.prev_u .= u_cmd
    return u_cmd
end

function update_indi_outerloop!(
    ctl::OuterLoopController,
    heli::HeliStateNED,
    deck::DeckStateNED,
    dt_val::Float64,
)
    pos_err_m, vel_err_mps, yaw_err = lqi_error_terms(heli, deck)
    ctl.last_indi_e_pos .= pos_err_m
    ctl.last_indi_e_vel .= vel_err_mps
    ctl.last_outer_state .= [pos_err_m; vel_err_mps; yaw_err; ctl.indi_int_state]
    indi_int_state_prev = copy(ctl.indi_int_state)
    indi_bias_state_prev = copy(ctl.indi_bias_state)

    trim_ref_xy = [ctl.trim_phi, ctl.trim_theta]
    ctl.last_indi_trim_ref .= trim_ref_xy

    a_des = ctl.cfg.indi_pos_kp .* pos_err_m .+
            ctl.cfg.indi_vel_kd .* vel_err_mps .+
            ctl.cfg.indi_pos_ki .* ctl.indi_int_state
    a_des = clamp.(a_des, -ctl.cfg.indi_acc_limit, ctl.cfg.indi_acc_limit)
    ctl.last_indi_a_des .= a_des
    ctl.last_indi_theta_x_des_accel = a_des[1]
    ctl.last_indi_theta_x_meas_accel_sync = 0.0
    ctl.last_indi_theta_x_delta_cmd = 0.0
    ctl.last_indi_theta_x_dynamic_sync = 0.0
    ctl.last_indi_theta_x_hedge = 0.0
    ctl.last_indi_phi_y_guidance = 0.0
    ctl.last_indi_x_delay_cmd = 0.0
    ctl.last_indi_xy_gate .= false

    have_accel = update_indi_measurements!(ctl, heli, dt_val)
    ctl.last_indi_a_meas_raw .= ctl.indi_acc_raw
    ctl.last_indi_a_meas_filtered .= ctl.indi_acc_f
    ctl.last_aw_freeze .= false

    if !have_accel || any(!isfinite, ctl.indi_G_inv[1:2, 1:2])
        hold_cmd = copy(ctl.indi_last_applied_cmd)
        ctl.last_u_raw .= hold_cmd
        ctl.last_u_rate_limited .= hold_cmd
        ctl.last_u_filtered .= hold_cmd
        ctl.last_u_final .= hold_cmd
        ctl.last_rate_limit_flags .= false
        ctl.last_saturation_flags .= false
        ctl.last_indi_delta_u_xyz .= 0.0
        ctl.last_indi_xy_a_meas_sync .= 0.0
        ctl.last_indi_xy_delta_u .= 0.0
        ctl.last_indi_hedge_xy .= 0.0
        ctl.last_indi_hedge_z = 0.0
        ctl.last_indi_vz_c_raw = hold_cmd[3]
        ctl.last_indi_xy_dynamic .= hold_cmd[1:2] .- trim_ref_xy .- ctl.indi_bias_state
        ctl.last_indi_xy_total_raw .= hold_cmd[1:2]
        ctl.last_indi_xy_total_proj .= hold_cmd[1:2]
        return hold_cmd
    end

    if !ctl.cfg.indi_split_xy
        u_sync_phi = delayed_indi_applied_command(ctl, ctl.cfg.indi_xy_delay_steps[1])[1]
        u_sync_theta = delayed_indi_applied_command(ctl, ctl.cfg.indi_xy_delay_steps[2])[2]
        u_xy_sync = [u_sync_phi, u_sync_theta]
        u_xy_dynamic_sync = u_xy_sync .- trim_ref_xy .- ctl.indi_bias_state
        a_meas_xy_sync = copy(ctl.indi_acc_f[1:2])
        ctl.last_indi_xy_a_meas_sync .= a_meas_xy_sync

        delta_u_xy = Diagonal(ctl.cfg.indi_k_indi[1:2]) * (ctl.indi_G_inv[1:2, 1:2] * (a_des[1:2] .- a_meas_xy_sync))
        du_sanity_xy = max.(2.0 .* ctl.cfg.u_rate_limit[1:2] .* dt_val, ctl.cfg.indi_calib_delta_cmd[1:2])
        warn_sanity_xy = abs.(delta_u_xy) .> (3.0 .* du_sanity_xy .+ 1e-9)
        if any(abs.(delta_u_xy) .> du_sanity_xy .+ 1e-9)
            if any(warn_sanity_xy) && !ctl.indi_warned_explosion
                @warn "indi_outerloop incremental command exceeded sanity threshold; clamping before projection."
                ctl.indi_warned_explosion = true
            end
            ctl.indi_sanity_warning_count += any(warn_sanity_xy) ? 1 : 0
            delta_u_xy = clamp.(delta_u_xy, -du_sanity_xy, du_sanity_xy)
        end
        ctl.last_indi_xy_delta_u .= delta_u_xy

        last_dynamic_raw = ctl.last_u_raw[1:2] .- trim_ref_xy .- ctl.indi_bias_state
        last_dynamic_applied = ctl.indi_last_applied_cmd[1:2] .- trim_ref_xy .- ctl.indi_bias_state
        hedge_xy = ctl.cfg.indi_hedge_xy .* (last_dynamic_raw .- last_dynamic_applied)
        u_xy_dynamic = u_xy_dynamic_sync .+ delta_u_xy .- hedge_xy
        u_xy_raw = trim_ref_xy .+ ctl.indi_bias_state .+ u_xy_dynamic
        ctl.last_indi_hedge_xy .= hedge_xy
        ctl.last_indi_xy_dynamic .= u_xy_dynamic

        hedge_z = ctl.cfg.indi_hedge_z * (ctl.last_u_raw[3] - ctl.indi_last_applied_cmd[3])
        vz_unsat = ctl.cfg.indi_pos_kp[3] * pos_err_m[3] +
                   ctl.cfg.indi_vel_kd[3] * vel_err_mps[3] +
                   ctl.cfg.indi_pos_ki[3] * ctl.indi_int_state[3]
        vz_c_raw = clamp(vz_unsat - hedge_z, -ctl.cfg.indi_z_vz_limit_inner, ctl.cfg.indi_z_vz_limit_inner)
        ctl.last_indi_hedge_z = hedge_z
        ctl.last_indi_vz_c_raw = vz_c_raw
        ctl.last_indi_delta_u_xyz .= [delta_u_xy[1], delta_u_xy[2], vz_c_raw - ctl.indi_last_applied_cmd[3]]

        u_raw = [
            u_xy_raw[1],
            u_xy_raw[2],
            vz_c_raw,
            ctl.cfg.indi_k_psi * yaw_err - ctl.cfg.indi_yaw_damping * heli.rates[3],
        ]
        ctl.last_u_raw .= u_raw
        ctl.last_indi_xy_total_raw .= u_raw[1:2]

        α_cmd = clamp.(dt_val ./ (ctl.cfg.indi_cmd_lpf_tau .+ dt_val), 0.0, 1.0)
        ctl.indi_cmd_filter_state .+= α_cmd .* (u_raw .- ctl.indi_cmd_filter_state)
        ctl.last_u_filtered .= ctl.indi_cmd_filter_state

        du_max = ctl.cfg.u_rate_limit .* dt_val
        u_rate_limited = clamp.(ctl.indi_cmd_filter_state, ctl.prev_u .- du_max, ctl.prev_u .+ du_max)
        u_cmd = clamp.(u_rate_limited, ctl.cfg.u_min, ctl.cfg.u_max)
        ctl.last_u_rate_limited .= u_rate_limited
        ctl.last_u_final .= u_cmd
        ctl.last_rate_limit_flags .= abs.(u_rate_limited .- ctl.indi_cmd_filter_state) .> 1e-9
        ctl.last_saturation_flags .= abs.(u_cmd .- u_rate_limited) .> 1e-9
        ctl.last_indi_xy_total_proj .= u_cmd[1:2]

        prev_xy_projection_err = abs.(ctl.last_u_raw[1:2] .- ctl.indi_last_applied_cmd[1:2])
        prev_z_projection_active = abs(ctl.last_u_raw[3] - ctl.indi_last_applied_cmd[3]) > 1e-6
        severe_xy_projection = prev_xy_projection_err .> max.(2.0 .* ctl.cfg.u_rate_limit[1:2] .* dt_val, fill(0.35 * pi / 180.0, 2))
        freeze_x = severe_xy_projection[1] || ctl.last_rate_limit_flags[1] || ctl.last_saturation_flags[1]
        freeze_y = severe_xy_projection[2] || ctl.last_rate_limit_flags[2] || ctl.last_saturation_flags[2]
        freeze_z = prev_z_projection_active || ctl.last_rate_limit_flags[3] || ctl.last_saturation_flags[3]
        ctl.last_aw_freeze .= [freeze_x, freeze_y, freeze_z]
        ctl.last_indi_xy_gate .= [freeze_x, freeze_y]
        if !freeze_x
            ctl.indi_int_state[1] += dt_val * pos_err_m[1]
        end
        if !freeze_y
            ctl.indi_int_state[2] += dt_val * pos_err_m[2]
        end
        z_backcalc = ctl.cfg.indi_z_backcalc_gain * (ctl.indi_last_applied_cmd[3] - ctl.last_u_raw[3])
        ctl.indi_int_state[3] += dt_val * (pos_err_m[3] + z_backcalc)
        ctl.indi_int_state .= clamp.(ctl.indi_int_state, -ctl.cfg.indi_int_limit, ctl.cfg.indi_int_limit)

        phi_bias_sign = sign(ctl.indi_G_inv[1, 2])
        theta_bias_sign = sign(ctl.indi_G_inv[2, 1])
        phi_bias_sign = abs(phi_bias_sign) > 1e-6 ? phi_bias_sign : 1.0
        theta_bias_sign = abs(theta_bias_sign) > 1e-6 ? theta_bias_sign : -1.0
        mild_xy_scale = 1.0 .- clamp.(prev_xy_projection_err ./ max.(4.0 .* ctl.cfg.u_rate_limit[1:2] .* dt_val, fill(1e-6, 2)), 0.0, 1.0)
        phi_bias_rate_scale = (ctl.last_saturation_flags[1] || severe_xy_projection[1]) ? 0.0 : mild_xy_scale[1]
        theta_bias_rate_scale = (ctl.last_saturation_flags[2] || severe_xy_projection[2]) ? 0.0 : mild_xy_scale[2]
        phi_bias_dot = ctl.cfg.indi_bias_rate_xy[2] * phi_bias_sign * clamp(pos_err_m[2], -ctl.cfg.indi_bias_err_clip_xy[2], ctl.cfg.indi_bias_err_clip_xy[2])
        theta_bias_dot = ctl.cfg.indi_bias_rate_xy[1] * theta_bias_sign * clamp(pos_err_m[1], -ctl.cfg.indi_bias_err_clip_xy[1], ctl.cfg.indi_bias_err_clip_xy[1])
        ctl.indi_cmd_filter_state .= u_raw
        ctl.last_u_filtered .= u_raw
        u_cmd = copy(u_raw)
        ctl.last_u_rate_limited .= u_raw
        ctl.last_u_final .= u_cmd
        ctl.last_rate_limit_flags .= false
        ctl.last_saturation_flags .= false
        ctl.last_indi_xy_total_proj .= u_cmd[1:2]
        ctl.last_aw_freeze .= false
        ctl.last_indi_xy_gate .= false
        ctl.indi_int_state .= indi_int_state_prev
        ctl.indi_int_state[1] += dt_val * pos_err_m[1]
        ctl.indi_int_state[2] += dt_val * pos_err_m[2]
        ctl.indi_int_state[3] += dt_val * (pos_err_m[3] + z_backcalc)
        ctl.indi_int_state .= clamp.(ctl.indi_int_state, -ctl.cfg.indi_int_limit, ctl.cfg.indi_int_limit)
        ctl.indi_bias_state .= indi_bias_state_prev
        ctl.indi_bias_state[1] += dt_val * phi_bias_dot
        ctl.indi_bias_state[2] += dt_val * theta_bias_dot
        ctl.indi_bias_state .= clamp.(ctl.indi_bias_state, -ctl.cfg.indi_bias_cmd_limit_xy, ctl.cfg.indi_bias_cmd_limit_xy)
        ctl.last_outer_state .= [pos_err_m; vel_err_mps; yaw_err; ctl.indi_int_state]
        return u_cmd
    end

    theta_sync = delayed_indi_applied_command(ctl, ctl.cfg.indi_x_delay_steps)[2]
    ctl.last_indi_x_delay_cmd = theta_sync
    ax_meas_sync = ctl.indi_acc_f[1]
    ctl.last_indi_theta_x_meas_accel_sync = ax_meas_sync
    ctl.last_indi_xy_a_meas_sync .= [ax_meas_sync, ctl.indi_acc_f[2]]

    g_theta_ax = abs(ctl.cfg.indi_theta_ax_gain) > 1e-6 ? ctl.cfg.indi_theta_ax_gain : -8.9
    delta_theta = ctl.cfg.indi_k_indi[1] * (a_des[1] - ax_meas_sync) / g_theta_ax
    du_sanity_theta = max(2.0 * ctl.cfg.u_rate_limit[2] * dt_val, ctl.cfg.indi_calib_delta_cmd[2])
    if abs(delta_theta) > du_sanity_theta + 1e-9
        warn_theta = abs(delta_theta) > 3.0 * du_sanity_theta + 1e-9
        if warn_theta && !ctl.indi_warned_explosion
            @warn "indi_outerloop split-channel theta increment exceeded sanity threshold; clamping before projection."
            ctl.indi_warned_explosion = true
        end
        ctl.indi_sanity_warning_count += warn_theta ? 1 : 0
        delta_theta = clamp(delta_theta, -du_sanity_theta, du_sanity_theta)
    end
    ctl.last_indi_theta_x_delta_cmd = delta_theta

    theta_bias_used = ctl.cfg.indi_x_mode in (:freeze_bias, :trim_plus_dynamic_sync) ? 0.0 : ctl.indi_bias_state[2]
    theta_dynamic_sync = if ctl.cfg.indi_x_mode == :freeze_dynamic_sync
        0.0
    elseif ctl.cfg.indi_x_mode == :dynamic_only_sync
        delayed_indi_theta_dynamic(ctl, ctl.cfg.indi_x_delay_steps)
    else
        theta_sync - trim_ref_xy[2] - theta_bias_used
    end
    theta_hedge = ctl.cfg.indi_x_mode in (:normal, :freeze_hedge) ? 0.0 :
        ctl.cfg.indi_hedge_xy[2] * (
            (ctl.last_u_raw[2] - trim_ref_xy[2] - theta_bias_used) -
            (ctl.indi_last_applied_cmd[2] - trim_ref_xy[2] - theta_bias_used)
        )
    if ctl.cfg.indi_x_mode == :capped_hedge || ctl.cfg.indi_x_mode == :dynamic_only_sync_capped_hedge
        hedge_cap = ctl.cfg.indi_theta_hedge_cap_frac * max(abs(theta_dynamic_sync + delta_theta), 1e-6)
        theta_hedge = clamp(theta_hedge, -hedge_cap, hedge_cap)
    end
    ctl.last_indi_theta_x_dynamic_sync = theta_dynamic_sync
    ctl.last_indi_theta_x_hedge = theta_hedge
    theta_dynamic = theta_dynamic_sync + delta_theta - theta_hedge

    phi_guidance = ctl.cfg.indi_phi_guidance_kp * pos_err_m[2] +
                   ctl.cfg.indi_phi_guidance_kd * vel_err_mps[2] +
                   ctl.cfg.indi_phi_guidance_ki * ctl.indi_int_state[2]
    phi_guidance = clamp(phi_guidance, -ctl.cfg.indi_phi_guidance_limit_rad, ctl.cfg.indi_phi_guidance_limit_rad)
    ctl.last_indi_phi_y_guidance = phi_guidance
    phi_hedge = ctl.cfg.indi_hedge_xy[1] * (ctl.last_u_raw[1] - ctl.indi_last_applied_cmd[1])
    phi_total_raw = trim_ref_xy[1] + ctl.indi_bias_state[1] + phi_guidance - phi_hedge
    theta_total_raw = if ctl.cfg.indi_x_mode == :trim_plus_dynamic_sync
        trim_ref_xy[2] + theta_dynamic_sync
    elseif ctl.cfg.indi_x_mode == :trim_plus_bias
        trim_ref_xy[2] + ctl.indi_bias_state[2]
    else
        trim_ref_xy[2] + theta_bias_used + theta_dynamic
    end
    ctl.last_indi_hedge_xy .= [phi_hedge, theta_hedge]
    ctl.last_indi_xy_dynamic .= [phi_guidance, theta_dynamic]

    hedge_z = ctl.cfg.indi_hedge_z * (ctl.last_u_raw[3] - ctl.indi_last_applied_cmd[3])
    moving_deck_active = norm(deck.v_ned) > 1e-9
    vz_ff = moving_deck_active ? deck.v_ned[3] * OL_FT2M : 0.0
    vz_limit_eff = moving_deck_active ?
        max(ctl.cfg.indi_z_vz_limit_inner, abs(vz_ff) + 0.6) :
        ctl.cfg.indi_z_vz_limit_inner
    z_rate_limit_eff = moving_deck_active ?
        max(ctl.cfg.u_rate_limit[3], 6.0) :
        ctl.cfg.u_rate_limit[3]
    z_cmd_limit_eff = moving_deck_active ?
        max(ctl.cfg.u_max[3], vz_limit_eff) :
        ctl.cfg.u_max[3]
    vz_unsat = vz_ff +
               ctl.cfg.indi_pos_kp[3] * pos_err_m[3] +
               ctl.cfg.indi_vel_kd[3] * vel_err_mps[3] +
               ctl.cfg.indi_pos_ki[3] * ctl.indi_int_state[3]
    vz_c_raw = clamp(vz_unsat - hedge_z, -vz_limit_eff, vz_limit_eff)
    ctl.last_indi_hedge_z = hedge_z
    ctl.last_indi_vz_c_raw = vz_c_raw
    ctl.last_indi_delta_u_xyz .= [phi_guidance, delta_theta, vz_c_raw - ctl.indi_last_applied_cmd[3]]
    ctl.last_indi_xy_delta_u .= [phi_guidance, delta_theta]

    u_raw = [
        phi_total_raw,
        theta_total_raw,
        vz_c_raw,
        ctl.cfg.indi_k_psi * yaw_err - ctl.cfg.indi_yaw_damping * heli.rates[3],
    ]
    ctl.last_u_raw .= u_raw
    ctl.last_indi_xy_total_raw .= u_raw[1:2]

    α_cmd = clamp.(dt_val ./ (ctl.cfg.indi_cmd_lpf_tau .+ dt_val), 0.0, 1.0)
    ctl.indi_cmd_filter_state .+= α_cmd .* (u_raw .- ctl.indi_cmd_filter_state)
    ctl.last_u_filtered .= ctl.indi_cmd_filter_state

    du_max = ctl.cfg.u_rate_limit .* dt_val
    du_max[3] = z_rate_limit_eff * dt_val
    u_rate_limited = clamp.(ctl.indi_cmd_filter_state, ctl.prev_u .- du_max, ctl.prev_u .+ du_max)
    u_min_eff = copy(ctl.cfg.u_min)
    u_max_eff = copy(ctl.cfg.u_max)
    u_min_eff[3] = -z_cmd_limit_eff
    u_max_eff[3] = z_cmd_limit_eff
    u_cmd = clamp.(u_rate_limited, u_min_eff, u_max_eff)
    ctl.last_u_rate_limited .= u_rate_limited
    ctl.last_u_final .= u_cmd
    ctl.last_rate_limit_flags .= abs.(u_rate_limited .- ctl.indi_cmd_filter_state) .> 1e-9
    ctl.last_saturation_flags .= abs.(u_cmd .- u_rate_limited) .> 1e-9
    ctl.last_indi_xy_total_proj .= u_cmd[1:2]

    theta_proj_err = abs(ctl.last_u_raw[2] - ctl.indi_last_applied_cmd[2])
    phi_proj_err = abs(ctl.last_u_raw[1] - ctl.indi_last_applied_cmd[1])
    severe_theta_projection = theta_proj_err > max(2.0 * ctl.cfg.u_rate_limit[2] * dt_val, 0.35 * pi / 180.0)
    severe_phi_projection = phi_proj_err > max(2.0 * ctl.cfg.u_rate_limit[1] * dt_val, 0.35 * pi / 180.0)
    freeze_x = severe_theta_projection || ctl.last_rate_limit_flags[2] || ctl.last_saturation_flags[2]
    freeze_y = severe_phi_projection || ctl.last_rate_limit_flags[1] || ctl.last_saturation_flags[1]
    freeze_z = abs(ctl.last_u_raw[3] - ctl.indi_last_applied_cmd[3]) > 1e-6 || ctl.last_rate_limit_flags[3] || ctl.last_saturation_flags[3]
    ctl.last_aw_freeze .= [freeze_x, freeze_y, freeze_z]
    ctl.last_indi_xy_gate .= [freeze_x, freeze_y]

    if !freeze_x
        ctl.indi_int_state[1] += dt_val * pos_err_m[1]
    end
    if !freeze_y
        ctl.indi_int_state[2] += dt_val * pos_err_m[2]
    end
    z_backcalc = ctl.cfg.indi_z_backcalc_gain * (ctl.indi_last_applied_cmd[3] - ctl.last_u_raw[3])
    ctl.indi_int_state[3] += dt_val * (pos_err_m[3] + z_backcalc)
    ctl.indi_int_state .= clamp.(ctl.indi_int_state, -ctl.cfg.indi_int_limit, ctl.cfg.indi_int_limit)

    theta_bias_sign = sign(g_theta_ax)
    phi_bias_sign = sign(ctl.indi_G_hat[2, 1])
    theta_bias_sign = abs(theta_bias_sign) > 1e-6 ? theta_bias_sign : -1.0
    phi_bias_sign = abs(phi_bias_sign) > 1e-6 ? phi_bias_sign : 1.0
    theta_bias_scale = (severe_theta_projection || ctl.last_rate_limit_flags[2] || ctl.last_saturation_flags[2]) ? 0.5 : 1.0
    phi_bias_scale = ctl.last_saturation_flags[1] ? 0.0 : ((severe_phi_projection || ctl.last_rate_limit_flags[1]) ? 0.5 : 1.0)
    theta_bias_dot = ctl.cfg.indi_bias_rate_xy[1] * theta_bias_sign * clamp(pos_err_m[1], -ctl.cfg.indi_bias_err_clip_xy[1], ctl.cfg.indi_bias_err_clip_xy[1])
    phi_bias_dot = ctl.cfg.indi_bias_rate_xy[2] * phi_bias_sign * clamp(pos_err_m[2], -ctl.cfg.indi_bias_err_clip_xy[2], ctl.cfg.indi_bias_err_clip_xy[2])
    ctl.indi_cmd_filter_state .= u_raw
    ctl.last_u_filtered .= u_raw
    u_cmd = copy(u_raw)
    ctl.last_u_rate_limited .= u_raw
    ctl.last_u_final .= u_cmd
    ctl.last_rate_limit_flags .= false
    ctl.last_saturation_flags .= false
    ctl.last_indi_xy_total_proj .= u_cmd[1:2]
    ctl.last_aw_freeze .= false
    ctl.last_indi_xy_gate .= false
    ctl.indi_int_state .= indi_int_state_prev
    ctl.indi_int_state[1] += dt_val * pos_err_m[1]
    ctl.indi_int_state[2] += dt_val * pos_err_m[2]
    ctl.indi_int_state[3] += dt_val * (pos_err_m[3] + z_backcalc)
    ctl.indi_int_state .= clamp.(ctl.indi_int_state, -ctl.cfg.indi_int_limit, ctl.cfg.indi_int_limit)
    ctl.indi_bias_state .= indi_bias_state_prev
    if ctl.cfg.indi_x_mode != :freeze_bias
        ctl.indi_bias_state[2] += dt_val * theta_bias_dot
    end
    ctl.indi_bias_state[1] += dt_val * phi_bias_dot
    ctl.indi_bias_state .= clamp.(ctl.indi_bias_state, -ctl.cfg.indi_bias_cmd_limit_xy, ctl.cfg.indi_bias_cmd_limit_xy)

    ctl.last_outer_state .= [pos_err_m; vel_err_mps; yaw_err; ctl.indi_int_state]
    return u_cmd
end

"""
    calibrate_with_response!(ctl, response_fn; eps=ctl.cfg.calib_eps)

Calibrate local control effectiveness around hover/trim.

`response_fn(u_delta)` must return NED acceleration `[aN, aE, aD]` in ft/s^2
for a constant control increment command `u_delta = [lat, lon, col, ped]`.
"""
function calibrate_with_response!(
    ctl::OuterLoopController,
    response_fn::Function;
    eps=ctl.cfg.calib_eps,
)
    eps = abs(float(eps))
    if eps <= 1e-9
        error("calibration eps must be > 0")
    end

    u0 = zeros(4)
    a0 = collect(float.(response_fn(u0)))

    G = zeros(2, 2)
    for (j, idx) in enumerate((1, 2))
        up = zeros(4); up[idx] = eps
        um = zeros(4); um[idx] = -eps
        ap = collect(float.(response_fn(up)))
        am = collect(float.(response_fn(um)))
        G[:, j] .= (ap[1:2] .- am[1:2]) ./ (2.0 * eps)
    end

    if abs(det(G)) < ctl.cfg.calib_regularization
        G .+= ctl.cfg.calib_regularization .* Matrix{Float64}(I, 2, 2)
    end

    upc = zeros(4); upc[3] = eps
    umc = zeros(4); umc[3] = -eps
    apc = collect(float.(response_fn(upc)))
    amc = collect(float.(response_fn(umc)))
    g_col = (apc[3] - amc[3]) / (2.0 * eps)
    if abs(g_col) < ctl.cfg.calib_regularization
        g_col = sign(g_col) == 0 ? ctl.cfg.calib_regularization : sign(g_col) * ctl.cfg.calib_regularization
    end

    ctl.G_horiz .= G
    ctl.g_col = g_col
    ctl.a0_ned .= a0
    ctl.calibrated = true
    return (G_horiz=copy(G), g_col=g_col, a0_ned=copy(a0))
end

function update_shmpc_outerloop!(
    ctl::OuterLoopController,
    heli::HeliStateNED,
    deck::DeckStateNED,
    dt::Real;
    x_full_state=nothing,
    t_now::Real=0.0,
)
    rt = ctl.shmpc_runtime
    rt === nothing && error("SHMPC runtime is not initialized")
    x_full_state === nothing && error("SHMPC baseline requires x_full_state")

    u_cmd, result = shmpc_solve_command!(rt, x_full_state, t_now; advance_step=true)
    y_now = rt.last_output_now
    y_term = rt.last_terminal_reference
    ctl.last_outer_state .= [
        y_now[4] - y_term[4],
        y_now[5] - y_term[5],
        y_now[6] - y_term[6],
        y_now[1] - y_term[1],
        y_now[2] - y_term[2],
        y_now[3] - y_term[3],
        y_now[10] - y_term[10],
        y_now[11] - y_term[11],
        y_now[12] - y_term[12],
        float(result.horizon_steps),
    ]
    ctl.last_aw_freeze .= false
    return apply_command_limits!(ctl, u_cmd, dt)
end

"""
    update!(ctl, heli, deck, dt; enforce_box=true)

Compute the baseline command for the active mode.

For `pid_like_outerloop` the output is DI stick-like increments
`[delta_lat, delta_lon, delta_col, delta_ped]`.

For `accel_di_outerloop`, `lqi_outerloop`, and `indi_outerloop` the output is the outer-loop
command vector `[phi_cmd, theta_cmd, vz_cmd, yawrate_cmd]`.
"""
function update!(
    ctl::OuterLoopController,
    heli::HeliStateNED,
    deck::DeckStateNED,
    dt::Real;
    enforce_box::Bool=true,
    x_full_state=nothing,
    t_now::Real=0.0,
)
    dt_val = max(float(dt), 1e-6)
    if any(!isfinite, heli.p_ned) || any(!isfinite, heli.v_ned) || any(!isfinite, heli.euler) || any(!isfinite, heli.rates)
        return copy(ctl.prev_u)
    end

    if ctl.cfg.mode == BASELINE_MODE_SHMPC
        u_cmd = update_shmpc_outerloop!(ctl, heli, deck, dt_val; x_full_state=x_full_state, t_now=t_now)
        return any(!isfinite, u_cmd) ? copy(ctl.prev_u) : u_cmd
    elseif ctl.cfg.mode == BASELINE_MODE_LQI
        u_cmd = update_lqi_outerloop!(ctl, heli, deck, dt_val)
        return any(!isfinite, u_cmd) ? copy(ctl.prev_u) : u_cmd
    elseif ctl.cfg.mode == BASELINE_MODE_INDI
        u_cmd = update_indi_outerloop!(ctl, heli, deck, dt_val)
        return any(!isfinite, u_cmd) ? copy(ctl.prev_u) : u_cmd
    end

    u_raw = if ctl.cfg.mode == BASELINE_MODE_ACCEL_DI
        update_accel_di_outerloop!(ctl, heli, deck, dt_val)
    else
        update_pid_like_outerloop!(ctl, heli, deck, dt_val; enforce_box=enforce_box)
    end
    if any(!isfinite, u_raw)
        return copy(ctl.prev_u)
    end

    return apply_command_limits!(ctl, u_raw, dt_val)
end
