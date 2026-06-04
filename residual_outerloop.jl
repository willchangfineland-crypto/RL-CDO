const CONTROL_MODE_BASELINE_ONLY = :baseline_only
const CONTROL_MODE_TD3_ONLY = :td3_only
const CONTROL_MODE_RESIDUAL_TD3 = :residual_td3

const MIXER_MODE_STATE_DEPENDENT = :state_dependent
const MIXER_MODE_FIXED = :fixed
const MIXER_MODE_ADDITIVE = :additive

const OBS_BASE_DIM = 12

struct ResidualMixerConfig
    residual_scale::Vector{Float64}
    channel_beta_limit::Vector{Float64}
    beta_min::Float64
    beta_max::Float64
    beta_switch_radius::Float64
    beta_sigmoid_k::Float64
    mixer_mode::Symbol
    fixed_beta::Float64
    headroom_low::Float64
    headroom_high::Float64
end

struct ResidualObservationConfig
    include_u_base::Bool
    include_prev_cmd::Bool
    include_beta::Bool
    include_prev_residual::Bool
    include_bias_estimate::Bool
    include_safety_margin::Bool
    include_shield_flag::Bool
    include_hold_progress::Bool
    include_time_remaining::Bool
end

struct HoverRewardConfig
    w_pos::Float64
    w_vel::Float64
    w_att::Float64
    w_yaw::Float64
    w_rate::Float64
    w_rl::Float64
    w_smooth::Float64
    w_idle::Float64
    w_tail::Float64
    w_progress::Float64
    w_progress_in_tube::Float64
    idle_pos_thresh_m::Float64
    idle_vel_thresh_mps::Float64
    idle_att_thresh_rad::Float64
    tail_start_frac::Float64
    bonus_near_1::Float64
    bonus_near_2::Float64
    bonus_near_3::Float64
    near_1_radius::Float64
    near_2_radius::Float64
    near_3_radius::Float64
    hold_bonus_base::Float64
    hold_bonus_ramp::Float64
    hold_ramp_steps::Int
    success_bonus::Float64
    crash_penalty::Float64
    bounds_penalty::Float64
end

struct HoverSuccessConfig
    pos_thresh_m::Float64
    vel_thresh_mps::Float64
    att_thresh_rad::Float64
    hold_steps::Int
end

struct SafetyGovernorConfig
    enabled::Bool
    channel_limit::Vector{Float64}
    rate_limit::Vector{Float64}
    beta_pos_err_thresh_m::Float64
    beta_att_err_thresh_rad::Float64
    beta_safe_max::Float64
    intervention_tol::Float64
    intervention_fail_mag::Float64
    intervention_fail_steps::Int
end

struct HoverCostConfig
    penalty_weight::Float64
    position_violation_thresh_m::Float64
    attitude_violation_thresh_rad::Float64
    descent_violation_mps::Float64
end

struct HoverFailureConfig
    safe_box_half_m::Vector{Float64}
    att_limit_rad::Float64
    yaw_limit_rad::Float64
    altitude_limit_m::Float64
    vertical_speed_limit_mps::Float64
end

function normalize_control_mode(mode)
    mode_key = lowercase(strip(string(mode)))
    if mode_key == "baseline_only"
        return CONTROL_MODE_BASELINE_ONLY
    elseif mode_key == "td3_only" || mode_key == "sac_only" || mode_key == "ppo_only"
        return CONTROL_MODE_TD3_ONLY
    elseif mode_key in (
        "residual_td3",
        "hybrid_residual_td3",
        "residual_sac",
        "hybrid_residual_sac",
        "residual_ppo",
        "hybrid_residual_ppo",
    )
        return CONTROL_MODE_RESIDUAL_TD3
    end
    error("Unknown control_mode: $(mode). Use baseline_only / ppo_only / residual_ppo.")
end

function normalize_mixer_mode(mode)
    mode_key = lowercase(strip(string(mode)))
    if mode_key in ("state_dependent", "state", "sigmoid")
        return MIXER_MODE_STATE_DEPENDENT
    elseif mode_key == "fixed"
        return MIXER_MODE_FIXED
    elseif mode_key in ("additive", "none", "no_mixer")
        return MIXER_MODE_ADDITIVE
    end
    error("Unknown mixer_mode: $(mode). Use state_dependent / fixed / additive.")
end

function residual_obs_extra_dim(cfg::ResidualObservationConfig)
    extra = 0
    extra += cfg.include_u_base ? 4 : 0
    extra += cfg.include_prev_cmd ? 4 : 0
    extra += cfg.include_beta ? 1 : 0
    extra += cfg.include_prev_residual ? 4 : 0
    extra += cfg.include_bias_estimate ? 3 : 0
    extra += cfg.include_safety_margin ? 1 : 0
    extra += cfg.include_shield_flag ? 1 : 0
    extra += cfg.include_hold_progress ? 1 : 0
    extra += cfg.include_time_remaining ? 1 : 0
    return extra
end

function obs_dim_for_mode(
    mode,
    obs_cfg::ResidualObservationConfig=ResidualObservationConfig(true, true, true, false, false, false, false, false, false),
)
    normalize_control_mode(mode)
    return OBS_BASE_DIM + residual_obs_extra_dim(obs_cfg)
end

function build_hover_baseline_controller(;
    baseline_mode="pid_like_outerloop",
    kp=[0.14, 0.14, 0.10],
    kd=[0.38, 0.38, 0.28],
    ki=[0.00, 0.00, 0.03],
    int_e_max=[20.0, 20.0, 40.0],
    a_cmd_max=[2.2, 2.2, 1.6],
    box_half_m=[0.5, 0.5, 0.5],
    u_min=[-0.35, -0.35, -0.30, -1.40],
    u_max=[0.35, 0.35, 0.30, 1.40],
    u_rate_limit=[0.75, 0.75, 0.60, 4.50],
    kp_psi=1.6,
    kd_r=0.5,
    att_cmd_limit_deg=8.0,
    att_p_gain=2.4,
    vz_cmd_horizon_s=0.5,
    vz_cmd_gain=0.08,
    use_calibrated_accel_mapping=false,
    strict_box_z=true,
    calib_eps=0.5,
    calib_regularization=1e-4,
    di_kp_xy=[0.90, 0.90],
    di_kd_xy=[1.80, 1.80],
    di_ki_xy=[0.00, 0.00],
    di_int_e_max_xy=[1.0, 1.0],
    di_acc_max_xy=[2.5, 2.5],
    di_g_eff=9.81,
    di_tilt_max_deg=15.0,
    di_use_trim_comp=true,
    di_accel_lpf_tau_s=0.20,
    di_kp_z=0.30,
    di_kd_z=0.35,
    di_ki_z=0.02,
    di_int_e_max_z=1.0,
    di_vz_max=0.30,
    di_kp_psi=1.20,
    di_kd_r=0.35,
    lqi_nominal_dt_s=0.02,
    lqi_g=9.81,
    lqi_a_vxy=0.8,
    lqi_a_vz=1.2,
    lqi_x_max=[0.5, 0.5, 0.3, 0.4, 0.4, 0.25, 0.1745, 0.8, 0.8, 0.5],
    lqi_u_max_design=[0.1047, 0.1047, 0.4, 0.1745],
    lqi_qn_diag=[4.0, 4.0, 6.0, 1.5, 1.5, 2.5, 2.0, 0.35, 0.35, 0.8],
    lqi_rn_diag=[2.2, 2.2, 0.9, 0.8],
    lqi_int_limit=[0.8, 0.8, 0.5],
    lqi_use_backcalc=false,
    lqi_k_aw=1.0,
    lqi_lpf_tau=[0.22, 0.22, 0.18, 0.15],
    indi_pos_kp=[0.48, 0.30, 0.55],
    indi_vel_kd=[1.20, 0.90, 1.10],
    indi_pos_ki=[0.035, 0.020, 0.06],
    indi_acc_limit=[0.85, 0.55, 0.7],
    indi_int_limit=[0.30, 0.22, 0.18],
    indi_vel_lpf_tau_s=0.06,
    indi_acc_lpf_tau_s=0.08,
    indi_cmd_lpf_tau=[0.12, 0.12, 0.10, 0.12],
    indi_lambda_reg=0.25,
    indi_k_indi=[0.16, 0.07, 0.0],
    indi_k_psi=3.6,
    indi_yaw_damping=0.05,
    indi_calib_delta_cmd=[2.0 * pi / 180.0, 2.0 * pi / 180.0, 0.08],
    indi_calib_duration_s=0.80,
    indi_calib_ignore_s=0.10,
    indi_calib_window_s=[0.16, 0.36],
    indi_g_hat_default=[1.1931, -5.37335, 0.0, 2.31083, 1.233, 0.0, 0.10346, 0.462172, 1.716],
    indi_tau_xyz_s=[0.10, 0.10, 0.14],
    indi_xy_delay_steps=[5, 5],
    indi_z_backcalc_gain=0.0,
    indi_z_vz_limit_inner=0.4,
    indi_hedge_xy=[0.45, 0.45],
    indi_hedge_z=0.0,
    indi_bias_rate_xy=[0.0020, 0.0015],
    indi_bias_err_clip_xy=[0.40, 0.40],
    indi_bias_cmd_limit_xy=[1.5 * pi / 180.0, 1.0 * pi / 180.0],
    indi_split_xy=true,
    indi_theta_ax_gain=-8.9,
    indi_x_delay_steps=3,
    indi_phi_guidance_kp=0.20,
    indi_phi_guidance_kd=0.45,
    indi_phi_guidance_ki=0.014,
    indi_phi_guidance_limit_deg=2.3,
    shmpc_config=nothing,
)
    cfg = default_outer_loop_config(box_half_m=0.5, mode=baseline_mode)
    cfg.mode = normalize_baseline_mode(baseline_mode)
    cfg.kp .= collect(float.(kp))
    cfg.kd .= collect(float.(kd))
    cfg.ki .= collect(float.(ki))
    cfg.int_e_max .= collect(float.(int_e_max))
    cfg.a_cmd_max .= collect(float.(a_cmd_max))
    cfg.box_half_ft .= collect(float.(box_half_m)) .* OL_M2FT
    cfg.u_min .= collect(float.(u_min))
    cfg.u_max .= collect(float.(u_max))
    cfg.u_rate_limit .= collect(float.(u_rate_limit))
    cfg.kp_psi = float(kp_psi)
    cfg.kd_r = float(kd_r)
    cfg.att_cmd_limit_rad = float(att_cmd_limit_deg) * pi / 180.0
    cfg.att_p_gain = float(att_p_gain)
    cfg.vz_cmd_horizon_s = float(vz_cmd_horizon_s)
    cfg.vz_cmd_gain = float(vz_cmd_gain)
    cfg.strict_box_z = Bool(strict_box_z)
    cfg.use_calibrated_accel_mapping = cfg.mode == BASELINE_MODE_PID_LIKE ? Bool(use_calibrated_accel_mapping) : false
    cfg.calib_eps = float(calib_eps)
    cfg.calib_regularization = float(calib_regularization)
    cfg.di_kp_xy .= collect(float.(di_kp_xy))
    cfg.di_kd_xy .= collect(float.(di_kd_xy))
    cfg.di_ki_xy .= collect(float.(di_ki_xy))
    cfg.di_int_e_max_xy .= collect(float.(di_int_e_max_xy))
    cfg.di_acc_max_xy .= collect(float.(di_acc_max_xy))
    cfg.di_g_eff = float(di_g_eff)
    cfg.di_tilt_max_rad = float(di_tilt_max_deg) * pi / 180.0
    cfg.di_use_trim_comp = Bool(di_use_trim_comp)
    cfg.di_accel_lpf_tau_s = float(di_accel_lpf_tau_s)
    cfg.di_kp_z = float(di_kp_z)
    cfg.di_kd_z = float(di_kd_z)
    cfg.di_ki_z = float(di_ki_z)
    cfg.di_int_e_max_z = float(di_int_e_max_z)
    cfg.di_vz_max = float(di_vz_max)
    cfg.di_kp_psi = float(di_kp_psi)
    cfg.di_kd_r = float(di_kd_r)
    cfg.lqi_nominal_dt_s = float(lqi_nominal_dt_s)
    cfg.lqi_g = float(lqi_g)
    cfg.lqi_a_vxy = float(lqi_a_vxy)
    cfg.lqi_a_vz = float(lqi_a_vz)
    cfg.lqi_x_max .= collect(float.(lqi_x_max))
    cfg.lqi_u_max_design .= collect(float.(lqi_u_max_design))
    cfg.lqi_qn_diag .= collect(float.(lqi_qn_diag))
    cfg.lqi_rn_diag .= collect(float.(lqi_rn_diag))
    cfg.lqi_int_limit .= collect(float.(lqi_int_limit))
    cfg.lqi_use_backcalc = Bool(lqi_use_backcalc)
    cfg.lqi_k_aw = float(lqi_k_aw)
    cfg.lqi_lpf_tau .= collect(float.(lqi_lpf_tau))
    cfg.indi_pos_kp .= collect(float.(indi_pos_kp))
    cfg.indi_vel_kd .= collect(float.(indi_vel_kd))
    cfg.indi_pos_ki .= collect(float.(indi_pos_ki))
    cfg.indi_acc_limit .= collect(float.(indi_acc_limit))
    cfg.indi_int_limit .= collect(float.(indi_int_limit))
    cfg.indi_vel_lpf_tau_s = float(indi_vel_lpf_tau_s)
    cfg.indi_acc_lpf_tau_s = float(indi_acc_lpf_tau_s)
    cfg.indi_cmd_lpf_tau .= collect(float.(indi_cmd_lpf_tau))
    cfg.indi_lambda_reg = float(indi_lambda_reg)
    cfg.indi_k_indi .= collect(float.(indi_k_indi))
    cfg.indi_k_psi = float(indi_k_psi)
    cfg.indi_yaw_damping = float(indi_yaw_damping)
    cfg.indi_calib_delta_cmd .= collect(float.(indi_calib_delta_cmd))
    cfg.indi_calib_duration_s = float(indi_calib_duration_s)
    cfg.indi_calib_ignore_s = float(indi_calib_ignore_s)
    cfg.indi_calib_window_s .= collect(float.(indi_calib_window_s))
    g_vals = collect(float.(indi_g_hat_default))
    length(g_vals) == 9 || error("indi_g_hat_default must contain 9 values, got $(g_vals)")
    cfg.indi_g_hat_default .= [
        g_vals[1] g_vals[2] g_vals[3];
        g_vals[4] g_vals[5] g_vals[6];
        g_vals[7] g_vals[8] g_vals[9];
    ]
    cfg.indi_tau_xyz_s .= collect(float.(indi_tau_xyz_s))
    cfg.indi_xy_delay_steps .= collect(Int.(indi_xy_delay_steps))
    cfg.indi_z_backcalc_gain = float(indi_z_backcalc_gain)
    cfg.indi_z_vz_limit_inner = float(indi_z_vz_limit_inner)
    cfg.indi_hedge_xy .= collect(float.(indi_hedge_xy))
    cfg.indi_hedge_z = float(indi_hedge_z)
    cfg.indi_bias_rate_xy .= collect(float.(indi_bias_rate_xy))
    cfg.indi_bias_err_clip_xy .= collect(float.(indi_bias_err_clip_xy))
    cfg.indi_bias_cmd_limit_xy .= collect(float.(indi_bias_cmd_limit_xy))
    cfg.indi_split_xy = Bool(indi_split_xy)
    cfg.indi_theta_ax_gain = float(indi_theta_ax_gain)
    cfg.indi_x_delay_steps = Int(round(float(indi_x_delay_steps)))
    cfg.indi_phi_guidance_kp = float(indi_phi_guidance_kp)
    cfg.indi_phi_guidance_kd = float(indi_phi_guidance_kd)
    cfg.indi_phi_guidance_ki = float(indi_phi_guidance_ki)
    cfg.indi_phi_guidance_limit_rad = float(indi_phi_guidance_limit_deg) * pi / 180.0
    cfg.shmpc_config = shmpc_config
    if cfg.mode == BASELINE_MODE_SHMPC && shmpc_config !== nothing
        cfg.u_min .= collect(float.(shmpc_config.u_min))
        cfg.u_max .= collect(float.(shmpc_config.u_max))
        cfg.u_rate_limit .= (cfg.u_max .- cfg.u_min) ./ max(float(shmpc_config.input_full_range_time_s), 1.0e-6)
    end
    return OuterLoopController(cfg)
end

function reset_outer_controller!(ctl::OuterLoopController)
    reset_controller_state!(ctl)
    return ctl
end

function mixer_error_norm(pos_err_m::AbstractVector{<:Real}, vel_err_mps::AbstractVector{<:Real})
    return norm(pos_err_m) + 0.35 * norm(vel_err_mps)
end

function beta_upper_bound(cfg::ResidualMixerConfig)
    return cfg.mixer_mode == MIXER_MODE_ADDITIVE ? 1.0 : cfg.beta_max
end

function compute_beta(cfg::ResidualMixerConfig, pos_err_m::AbstractVector{<:Real}, vel_err_mps::AbstractVector{<:Real})
    err_norm = mixer_error_norm(pos_err_m, vel_err_mps)
    beta_upper = beta_upper_bound(cfg)
    if cfg.mixer_mode == MIXER_MODE_FIXED
        beta = clamp(cfg.fixed_beta, cfg.beta_min, beta_upper)
        return beta, err_norm
    elseif cfg.mixer_mode == MIXER_MODE_ADDITIVE
        return 1.0, err_norm
    end
    s = 1.0 / (1.0 + exp(-cfg.beta_sigmoid_k * (cfg.beta_switch_radius - err_norm)))
    beta = clamp(cfg.beta_min + (beta_upper - cfg.beta_min) * s, cfg.beta_min, beta_upper)
    return beta, err_norm
end

function map_residual_action(cfg::ResidualMixerConfig, action_norm::AbstractVector{<:Real})
    action_clamped = clamp.(collect(float.(action_norm)), -1.0, 1.0)
    return cfg.residual_scale .* action_clamped
end

function command_headroom_ratio(
    u_cmd::AbstractVector{<:Real},
    u_lower::AbstractVector{<:Real},
    u_upper::AbstractVector{<:Real},
)
    ratios = Float64[]
    for idx in eachindex(u_cmd)
        cmd = float(u_cmd[idx])
        lower = float(u_lower[idx])
        upper = float(u_upper[idx])
        if cmd >= 0.0
            denom = max(abs(upper), 1e-6)
            ratio = clamp((upper - cmd) / denom, 0.0, 1.0)
        else
            denom = max(abs(lower), 1e-6)
            ratio = clamp((cmd - lower) / denom, 0.0, 1.0)
        end
        push!(ratios, ratio)
    end
    return isempty(ratios) ? 1.0 : minimum(ratios)
end

function compute_beta_headroom(
    cfg::ResidualMixerConfig,
    u_base::AbstractVector{<:Real},
    u_lower::AbstractVector{<:Real},
    u_upper::AbstractVector{<:Real},
)
    ratio = command_headroom_ratio(u_base, u_lower, u_upper)
    beta_upper = beta_upper_bound(cfg)
    if cfg.headroom_high <= cfg.headroom_low
        return beta_upper, ratio
    end
    alpha = clamp((ratio - cfg.headroom_low) / (cfg.headroom_high - cfg.headroom_low), 0.0, 1.0)
    beta = cfg.beta_min + (beta_upper - cfg.beta_min) * alpha
    return clamp(beta, cfg.beta_min, beta_upper), ratio
end

function effective_residual_beta_vector(
    cfg::ResidualMixerConfig,
    beta_scalar::Real,
    u_base::AbstractVector{<:Real},
    delta_u_rl::AbstractVector{<:Real},
    u_limit::AbstractVector{<:Real},
)
    beta_vec = fill(clamp(float(beta_scalar), 0.0, beta_upper_bound(cfg)), length(delta_u_rl))
    beta_vec .= min.(beta_vec, cfg.channel_beta_limit)
    for idx in eachindex(beta_vec)
        delta_mag = abs(float(delta_u_rl[idx]))
        headroom = 0.5 * max(0.0, float(u_limit[idx]) - abs(float(u_base[idx])))
        if delta_mag > 1e-9
            beta_vec[idx] = min(beta_vec[idx], headroom / delta_mag)
        elseif headroom <= 0.0
            beta_vec[idx] = 0.0
        end
        beta_vec[idx] = clamp(beta_vec[idx], 0.0, beta_upper_bound(cfg))
    end
    return beta_vec
end

function hover_success_satisfied(cfg::HoverSuccessConfig, pos_err_norm::Real, vel_err_norm::Real, att_err_norm::Real)
    return (
        float(pos_err_norm) <= cfg.pos_thresh_m &&
        float(vel_err_norm) <= cfg.vel_thresh_mps &&
        float(att_err_norm) <= cfg.att_thresh_rad
    )
end

function clamp_beta_for_safety(
    cfg::SafetyGovernorConfig,
    beta::Real,
    pos_err_norm::Real,
    att_err_norm::Real,
)
    beta_raw = float(beta)
    if !cfg.enabled
        return beta_raw, false
    end
    if pos_err_norm > cfg.beta_pos_err_thresh_m || att_err_norm > cfg.beta_att_err_thresh_rad
        beta_safe = min(beta_raw, cfg.beta_safe_max)
        return beta_safe, beta_safe < beta_raw - cfg.intervention_tol
    end
    return beta_raw, false
end

function normalized_safety_margin(
    cfg::SafetyGovernorConfig,
    pos_err_norm::Real,
    att_err_norm::Real,
)
    if !cfg.enabled
        return 1.0
    end
    pos_margin = cfg.beta_pos_err_thresh_m <= 0 ? 1.0 :
        (cfg.beta_pos_err_thresh_m - float(pos_err_norm)) / cfg.beta_pos_err_thresh_m
    att_margin = cfg.beta_att_err_thresh_rad <= 0 ? 1.0 :
        (cfg.beta_att_err_thresh_rad - float(att_err_norm)) / cfg.beta_att_err_thresh_rad
    return clamp(min(pos_margin, att_margin), 0.0, 1.0)
end

function compute_beta_safety(
    cfg::SafetyGovernorConfig,
    beta_upper::Real,
    pos_err_norm::Real,
    att_err_norm::Real,
    shield_memory::Real=0.0,
)
    beta_cap = max(float(beta_upper), 0.0)
    if !cfg.enabled
        return beta_cap, 1.0
    end
    margin = normalized_safety_margin(cfg, pos_err_norm, att_err_norm)
    shield_factor = clamp(1.0 - float(shield_memory), 0.0, 1.0)
    effective_margin = min(margin, shield_factor)
    beta_floor = min(cfg.beta_safe_max, beta_cap)
    beta_safe = beta_floor + (beta_cap - beta_floor) * effective_margin
    return clamp(beta_safe, beta_floor, beta_cap), effective_margin
end

function project_command_with_limits(
    u_raw::AbstractVector{<:Real},
    u_prev::AbstractVector{<:Real},
    u_lower::AbstractVector{<:Real},
    u_upper::AbstractVector{<:Real},
    rate_limit::AbstractVector{<:Real},
    dt::Real,
)
    dt_val = max(float(dt), 1e-6)
    u_vec = collect(float.(u_raw))
    prev_vec = collect(float.(u_prev))
    lower_vec = collect(float.(u_lower))
    upper_vec = collect(float.(u_upper))
    rate_vec = collect(float.(rate_limit))
    du_max = rate_vec .* dt_val
    u_rate_limited = clamp.(u_vec, prev_vec .- du_max, prev_vec .+ du_max)
    return clamp.(u_rate_limited, lower_vec, upper_vec)
end

function apply_safety_governor(
    cfg::SafetyGovernorConfig,
    u_raw::AbstractVector{<:Real},
    u_prev::AbstractVector{<:Real},
    u_lower::AbstractVector{<:Real},
    u_upper::AbstractVector{<:Real},
    base_rate_limit::AbstractVector{<:Real},
    dt::Real,
)
    u_vec = collect(float.(u_raw))
    if !cfg.enabled
        return u_vec, false, 0.0, zeros(length(u_vec))
    end

    shield_lower = max.(collect(float.(u_lower)), -abs.(cfg.channel_limit))
    shield_upper = min.(collect(float.(u_upper)), abs.(cfg.channel_limit))
    shield_rate = min.(abs.(cfg.rate_limit), abs.(collect(float.(base_rate_limit))))
    u_safe = project_command_with_limits(u_vec, u_prev, shield_lower, shield_upper, shield_rate, dt)
    delta = u_safe .- u_vec
    intervention_mag = norm(delta)
    intervened = maximum(abs.(delta)) > cfg.intervention_tol
    return u_safe, intervened, intervention_mag, delta
end
