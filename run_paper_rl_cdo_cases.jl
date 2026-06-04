const PAPER_RLCDO_INVOCATION_DIR = pwd()

if pwd() != @__DIR__
    cd(@__DIR__)
end

using LinearAlgebra
using Printf

include("run_shmpc_modified_cases.jl")
include("paper_rl_cdo_controller.jl")

const PAPER_RLCDO_OUTPUT_DIR = joinpath(@__DIR__, "outputs", "paper_rl_cdo_cases")

function paper_split_args(args::Vector{String})
    method_overrides = Dict{String, String}()
    mod_args = String[]
    for arg in args
        startswith(arg, "--") || error("Unknown argument format: $(arg)")
        parts = split(arg[3:end], "="; limit=2)
        length(parts) == 2 || error("Expected --key=value, got $(arg)")
        key, value = parts
        if key in (
            "variant",
            "theta-blend",
            "ispa-eta",
            "ispa-predict-steps",
            "ispa-margin-scale",
            "ispa-min-margin",
            "deck-guard-margin-m",
            "deck-guard-lookahead-s",
            "deck-guard-collective-gain",
            "deck-guard-sink-gain",
            "deck-guard-accel-gain",
            "deck-guard-sink-accel-gain",
            "deck-guard-accel-limit-mps2",
            "terminal-deck-guard-m",
            "deck-guard-ref-z-gain",
            "terminal-homing-window-s",
            "terminal-homing-pos-gain",
            "terminal-homing-vel-limit-mps",
            "terminal-att-homing-gain",
            "sat-smooth-k",
            "actor-lr",
            "critic-lr",
            "rbf-width",
            "actor-limit-pos",
            "actor-limit-att",
            "weight-limit",
            "cdo-prediction-feedback-gain",
            "cdo-lead-gain",
            "cdo-follow-gain",
            "cdo-disturbance-limit-pos",
            "cdo-disturbance-limit-att",
            "dynamic-inversion-damping",
            "theta-rate-scale",
            "enable-scheduled-linearization",
        )
            method_overrides[key] = value
        else
            push!(mod_args, arg)
        end
    end
    if !any(startswith(arg, "--output-dir=") for arg in mod_args)
        push!(mod_args, "--output-dir=$(PAPER_RLCDO_OUTPUT_DIR)")
    end
    return mod_args, method_overrides
end

function paper_config_from_overrides(overrides::Dict{String, String})
    variant_name = get(overrides, "variant", "full")
    cfg = PaperRLCDOConfig(variant_name=variant_name)
    for (key, value) in overrides
        if key == "variant"
            continue
        elseif key == "theta-blend"
            cfg.theta_blend = parse(Float64, value)
        elseif key == "ispa-eta"
            cfg.ispa_eta = parse(Float64, value)
        elseif key == "ispa-predict-steps"
            cfg.ispa_predict_steps = parse(Float64, value)
        elseif key == "ispa-margin-scale"
            cfg.ispa_margin_scale = parse(Float64, value)
        elseif key == "ispa-min-margin"
            cfg.ispa_min_margin = parse(Float64, value)
        elseif key == "deck-guard-margin-m"
            cfg.deck_guard_margin_m = parse(Float64, value)
        elseif key == "deck-guard-lookahead-s"
            cfg.deck_guard_lookahead_s = parse(Float64, value)
        elseif key == "deck-guard-collective-gain"
            cfg.deck_guard_collective_gain = parse(Float64, value)
        elseif key == "deck-guard-sink-gain"
            cfg.deck_guard_sink_gain = parse(Float64, value)
        elseif key == "deck-guard-accel-gain"
            cfg.deck_guard_accel_gain = parse(Float64, value)
        elseif key == "deck-guard-sink-accel-gain"
            cfg.deck_guard_sink_accel_gain = parse(Float64, value)
        elseif key == "deck-guard-accel-limit-mps2"
            cfg.deck_guard_accel_limit_mps2 = parse(Float64, value)
        elseif key == "terminal-deck-guard-m"
            cfg.terminal_deck_guard_m = parse(Float64, value)
        elseif key == "deck-guard-ref-z-gain"
            cfg.deck_guard_ref_z_gain = parse(Float64, value)
        elseif key == "terminal-homing-window-s"
            cfg.terminal_homing_window_s = parse(Float64, value)
        elseif key == "terminal-homing-pos-gain"
            cfg.terminal_homing_pos_gain = parse(Float64, value)
        elseif key == "terminal-homing-vel-limit-mps"
            cfg.terminal_homing_vel_limit_mps = parse(Float64, value)
        elseif key == "terminal-att-homing-gain"
            cfg.terminal_att_homing_gain = parse(Float64, value)
        elseif key == "sat-smooth-k"
            cfg.sat_smooth_k = parse(Float64, value)
        elseif key == "actor-lr"
            cfg.actor_lr = parse(Float64, value)
        elseif key == "critic-lr"
            cfg.critic_lr = parse(Float64, value)
        elseif key == "rbf-width"
            cfg.rbf_width = parse(Float64, value)
        elseif key == "actor-limit-pos"
            cfg.actor_limit_pos = parse(Float64, value)
        elseif key == "actor-limit-att"
            cfg.actor_limit_att = parse(Float64, value)
        elseif key == "weight-limit"
            cfg.weight_limit = parse(Float64, value)
        elseif key == "cdo-prediction-feedback-gain"
            cfg.cdo_prediction_feedback_gain = parse(Float64, value)
        elseif key == "cdo-lead-gain"
            cfg.cdo_lead_gain = parse(Float64, value)
        elseif key == "cdo-follow-gain"
            cfg.cdo_follow_gain = parse(Float64, value)
        elseif key == "cdo-disturbance-limit-pos"
            cfg.cdo_disturbance_limit_pos = parse(Float64, value)
        elseif key == "cdo-disturbance-limit-att"
            cfg.cdo_disturbance_limit_att = parse(Float64, value)
        elseif key == "dynamic-inversion-damping"
            cfg.dynamic_inversion_damping = parse(Float64, value)
        elseif key == "theta-rate-scale"
            cfg.theta_rate_scale = parse(Float64, value)
        elseif key == "enable-scheduled-linearization"
            cfg.enable_scheduled_linearization = parse(Bool, value)
        else
            error("Unknown paper RL-CDO override --$(key)")
        end
    end
    return cfg, paper_variant_config(variant_name)
end

function paper_finite_mean(v::AbstractVector{<:Real})
    vals = [float(x) for x in v if isfinite(float(x))]
    return isempty(vals) ? NaN : sum(vals) / length(vals)
end

function paper_finite_max(v::AbstractVector{<:Real})
    vals = [float(x) for x in v if isfinite(float(x))]
    return isempty(vals) ? NaN : maximum(vals)
end

function paper_terminal_norms(err::Dict)
    vel = norm([err["U_mps"], err["V_mps"], err["W_mps"]])
    pos = norm([err["X_m"], err["Y_m"], err["Z_m"]])
    rate = norm([err["P_degps"], err["Q_degps"], err["R_degps"]])
    att = norm([err["phi_deg"], err["theta_deg"], err["psi_deg"]])
    return vel, pos, rate, att
end

function paper_read_metadata_value(path::AbstractString, key::AbstractString)
    isfile(path) || return NaN
    prefix = string(key, " = ")
    for line in eachline(path)
        if startswith(strip(line), prefix)
            txt = strip(line)[length(prefix)+1:end]
            try
                return parse(Float64, txt)
            catch
                return txt
            end
        end
    end
    return NaN
end

function run_paper_rl_cdo_case(mod_cfg::ModifiedCaseConfig, paper_cfg::PaperRLCDOConfig, variant::PaperRLCDOVariant)
    mkpath(mod_cfg.output_dir)
    base_cfg = modified_base_config(mod_cfg)
    model = modified_build_model(base_cfg)
    modified_setup_disturbance(base_cfg, model)
    lin = paper_build_linear_model(base_cfg, model, paper_cfg)

    N_app = getfield(base_cfg, :horizon_steps)
    N_td = max(mod_cfg.touchdown_steps, 0)
    N_total = N_app + N_td
    dt = getfield(base_cfg, :dt_s)
    times = collect(0.0:dt:(N_total * dt))
    nx = length(model.x_trim)

    state_hist = zeros(nx, N_total + 1)
    target_hist = zeros(12, N_total + 1)
    safe_ref_hist = fill(NaN, 12, N_total + 1)
    pred_ref_hist = fill(NaN, 12, N_total + 1)
    theta_cmd_hist = zeros(4, N_total + 1)
    theta_uncon_hist = fill(NaN, 4, N_total + 1)
    theta_raw_hist = fill(NaN, 4, N_total + 1)
    theta_smooth_hist = fill(NaN, 4, N_total + 1)
    sat_delta_hist = fill(NaN, 4, N_total + 1)
    u_pct_hist = zeros(4, N_total + 1)
    plane_hist = fill(NaN, N_total + 1)
    phase_hist = fill("not_run", N_total + 1)
    status_hist = fill("not_run", N_total + 1)
    completed_hist = falses(N_total + 1)
    z1_pos_norm = fill(NaN, N_total + 1)
    z2_pos_norm = fill(NaN, N_total + 1)
    z1_att_norm = fill(NaN, N_total + 1)
    z2_att_norm = fill(NaN, N_total + 1)
    actor_pos_norm = fill(NaN, N_total + 1)
    actor_att_norm = fill(NaN, N_total + 1)
    cdo_pos_norm = fill(NaN, N_total + 1)
    cdo_att_norm = fill(NaN, N_total + 1)
    pred_err_pos_norm = fill(NaN, N_total + 1)
    pred_err_att_norm = fill(NaN, N_total + 1)
    command_rate_degps = fill(NaN, N_total + 1)
    compute_time_s = fill(NaN, N_total + 1)
    input_saturation_ratio_hist = fill(0.0, N_total + 1)
    input_saturation_active_hist = falses(N_total + 1)
    hard_clamp_active_hist = falses(N_total + 1)
    terminal_homing_alpha_hist = fill(NaN, N_total + 1)
    scheduled_trim_speed_kts_hist = fill(NaN, N_total + 1)
    scheduled_trim_phi_deg_hist = fill(NaN, N_total + 1)
    scheduled_trim_theta_deg_hist = fill(NaN, N_total + 1)

    x_abs = initial_state_abs(base_cfg, model)
    xdot = vec(GenHel!(zeros(nx), x_abs, model.u_trim_pct, 0.0))
    theta_prev_deg = copy(model.theta_trim_deg)
    controller = paper_initialize_state(paper_cfg, variant)
    failed_reason = "time_limit"
    completed_steps = 0
    fdyn = (dx, x, u, t) -> vec(GenHel!(dx, x, u, t))

    state_hist[:, 1] .= x_abs
    target_hist[:, 1] .= touchdown_reference_abs_si(base_cfg, 0.0)
    safe_ref_hist[:, 1] .= target_hist[:, 1]
    pred_ref_hist[:, 1] .= target_hist[:, 1]
    theta_cmd_hist[:, 1] .= theta_prev_deg
    theta_uncon_hist[:, 1] .= theta_prev_deg
    theta_raw_hist[:, 1] .= theta_prev_deg
    theta_smooth_hist[:, 1] .= theta_prev_deg
    sat_delta_hist[:, 1] .= zeros(4)
    u_pct_hist[:, 1] .= model.u_trim_pct
    plane_hist[1] = modified_deck_upper_bound_abs_z_m(base_cfg, mod_cfg, 0.0, 1, max(N_app, 1), :approach)
    phase_hist[1] = "approach_init"
    status_hist[1] = "initial"
    completed_hist[1] = true
    z1_pos_norm[1] = 0.0
    z2_pos_norm[1] = 0.0
    z1_att_norm[1] = 0.0
    z2_att_norm[1] = 0.0
    actor_pos_norm[1] = 0.0
    actor_att_norm[1] = 0.0
    cdo_pos_norm[1] = 0.0
    cdo_att_norm[1] = 0.0
    pred_err_pos_norm[1] = 0.0
    pred_err_att_norm[1] = 0.0
    command_rate_degps[1] = 0.0
    compute_time_s[1] = 0.0

    for k in 1:N_total
        t_now = times[k]
        phase = k <= N_app ? :approach : :touchdown
        H = phase == :approach ? max(1, N_app - k + 1) : max(1, N_total - k + 1)
        y_now_abs = shmpc_output_from_state_si(x_abs)
        raw_ref = modified_reference_target_abs_si(base_cfg, mod_cfg, t_now + dt, 1, H, phase)
        terminal_ref = touchdown_reference_abs_si(base_cfg, times[end])
        bounds = case_bounds(base_cfg, H, t_now)
        for kk in 1:H
            z_bound = modified_deck_upper_bound_abs_z_m(base_cfg, mod_cfg, t_now + kk * dt, kk, H, phase)
            bounds.y_max[6, kk] = min(bounds.y_max[6, kk], z_bound)
        end

        theta_cmd_deg, diag = paper_command!(
            controller,
            lin,
            x_abs,
            theta_prev_deg,
            raw_ref,
            terminal_ref,
            N_total - k + 1,
            bounds,
            base_cfg,
            t_now,
            dt,
            phase,
        )
        u_pct = pct_from_theta(theta_cmd_deg, model.theta_to_pct, model.theta_bias_deg)

        theta_cmd_hist[:, k] .= theta_cmd_deg
        theta_uncon_hist[:, k] .= diag.theta_uncon_deg
        theta_raw_hist[:, k] .= diag.theta_raw_deg
        theta_smooth_hist[:, k] .= diag.theta_smooth_deg
        sat_delta_hist[:, k] .= diag.sat_delta_deg
        u_pct_hist[:, k] .= u_pct
        target_hist[:, k] .= touchdown_reference_abs_si(base_cfg, t_now)
        safe_ref_hist[:, k] .= diag.safe_ref
        pred_ref_hist[:, k] .= diag.predicted_ref
        plane_hist[k] = modified_deck_upper_bound_abs_z_m(base_cfg, mod_cfg, t_now, 1, H, phase)
        phase_hist[k] = string(phase)
        status_hist[k] = "paper_rl_cdo"
        completed_hist[k] = true
        z1_pos_norm[k] = diag.z1_pos_norm
        z2_pos_norm[k] = diag.z2_pos_norm
        z1_att_norm[k] = diag.z1_att_norm
        z2_att_norm[k] = diag.z2_att_norm
        actor_pos_norm[k] = diag.actor_pos_norm
        actor_att_norm[k] = diag.actor_att_norm
        cdo_pos_norm[k] = diag.cdo_pos_norm
        cdo_att_norm[k] = diag.cdo_att_norm
        pred_err_pos_norm[k] = diag.pred_err_pos_norm
        pred_err_att_norm[k] = diag.pred_err_att_norm
        command_rate_degps[k] = diag.command_rate_degps
        compute_time_s[k] = diag.compute_time_s
        input_saturation_ratio_hist[k] = diag.input_saturation_ratio
        input_saturation_active_hist[k] = diag.input_saturation_active
        hard_clamp_active_hist[k] = diag.hard_clamp_active
        terminal_homing_alpha_hist[k] = diag.terminal_homing_alpha
        scheduled_trim_speed_kts_hist[k] = diag.scheduled_trim_speed_kts
        scheduled_trim_phi_deg_hist[k] = diag.scheduled_trim_phi_deg
        scheduled_trim_theta_deg_hist[k] = diag.scheduled_trim_theta_deg

        local x_next
        local xdot_next
        try
            x_next, xdot_next = rk4(fdyn, _t -> u_pct, t_now, dt, xdot, x_abs, zeros(4))
        catch
            failed_reason = "integration_error"
            state_hist[:, k + 1] .= x_abs
            phase_hist[k + 1] = string(phase)
            status_hist[k + 1] = "aborted_integration_error"
            completed_steps = k
            break
        end
        if any(!isfinite, x_next)
            failed_reason = "non_finite_state"
            state_hist[:, k + 1] .= x_abs
            phase_hist[k + 1] = string(phase)
            status_hist[k + 1] = "aborted_non_finite"
            completed_steps = k
            break
        end

        x_abs .= x_next
        xdot .= xdot_next
        theta_prev_deg .= theta_cmd_deg
        completed_steps = k

        state_hist[:, k + 1] .= x_abs
        target_hist[:, k + 1] .= touchdown_reference_abs_si(base_cfg, times[k + 1])
        safe_ref_hist[:, k + 1] .= diag.safe_ref
        pred_ref_hist[:, k + 1] .= diag.predicted_ref
        theta_cmd_hist[:, k + 1] .= theta_cmd_deg
        theta_uncon_hist[:, k + 1] .= diag.theta_uncon_deg
        theta_raw_hist[:, k + 1] .= diag.theta_raw_deg
        theta_smooth_hist[:, k + 1] .= diag.theta_smooth_deg
        sat_delta_hist[:, k + 1] .= diag.sat_delta_deg
        u_pct_hist[:, k + 1] .= u_pct
        plane_hist[k + 1] = modified_deck_upper_bound_abs_z_m(base_cfg, mod_cfg, times[k + 1], H, H, phase)
        phase_hist[k + 1] = string(phase)
        status_hist[k + 1] = "paper_rl_cdo"
        completed_hist[k + 1] = true
        z1_pos_norm[k + 1] = z1_pos_norm[k]
        z2_pos_norm[k + 1] = z2_pos_norm[k]
        z1_att_norm[k + 1] = z1_att_norm[k]
        z2_att_norm[k + 1] = z2_att_norm[k]
        actor_pos_norm[k + 1] = actor_pos_norm[k]
        actor_att_norm[k + 1] = actor_att_norm[k]
        cdo_pos_norm[k + 1] = cdo_pos_norm[k]
        cdo_att_norm[k + 1] = cdo_att_norm[k]
        pred_err_pos_norm[k + 1] = pred_err_pos_norm[k]
        pred_err_att_norm[k + 1] = pred_err_att_norm[k]
        command_rate_degps[k + 1] = command_rate_degps[k]
        compute_time_s[k + 1] = compute_time_s[k]
        input_saturation_ratio_hist[k + 1] = input_saturation_ratio_hist[k]
        input_saturation_active_hist[k + 1] = input_saturation_active_hist[k]
        hard_clamp_active_hist[k + 1] = hard_clamp_active_hist[k]
        terminal_homing_alpha_hist[k + 1] = terminal_homing_alpha_hist[k]
        scheduled_trim_speed_kts_hist[k + 1] = scheduled_trim_speed_kts_hist[k]
        scheduled_trim_phi_deg_hist[k + 1] = scheduled_trim_phi_deg_hist[k]
        scheduled_trim_theta_deg_hist[k + 1] = scheduled_trim_theta_deg_hist[k]
    end

    final_index = min(completed_steps + 1, length(times))
    approach_index = min(N_app + 1, final_index)
    final_output_abs = shmpc_output_from_state_si(state_hist[:, final_index])
    touchdown_target_abs = touchdown_reference_abs_si(base_cfg, times[final_index])
    term_err = terminal_error_map(final_output_abs, touchdown_target_abs)
    approach_output_abs = shmpc_output_from_state_si(state_hist[:, approach_index])
    approach_target_abs = touchdown_reference_abs_si(base_cfg, N_app * dt)
    approach_term_err = terminal_error_map(approach_output_abs, approach_target_abs)
    deck_margin = plane_hist .- [shmpc_output_from_state_si(state_hist[:, i])[6] for i in eachindex(times)]
    finite_margin = deck_margin[isfinite.(deck_margin)]
    if completed_steps == N_total
        failed_reason = "completed"
    end

    return (
        cfg=base_cfg,
        modified_cfg=mod_cfg,
        paper_cfg=paper_cfg,
        variant=variant,
        lin=lin,
        time_s=times,
        state_hist=state_hist,
        target_hist=target_hist,
        safe_ref_hist=safe_ref_hist,
        pred_ref_hist=pred_ref_hist,
        theta_cmd_hist=theta_cmd_hist,
        theta_uncon_hist=theta_uncon_hist,
        theta_raw_hist=theta_raw_hist,
        theta_smooth_hist=theta_smooth_hist,
        sat_delta_hist=sat_delta_hist,
        u_pct_hist=u_pct_hist,
        deck_plane_upper_z_m=plane_hist,
        deck_margin_m=deck_margin,
        phase_hist=phase_hist,
        status_hist=status_hist,
        z1_pos_norm=z1_pos_norm,
        z2_pos_norm=z2_pos_norm,
        z1_att_norm=z1_att_norm,
        z2_att_norm=z2_att_norm,
        actor_pos_norm=actor_pos_norm,
        actor_att_norm=actor_att_norm,
        cdo_pos_norm=cdo_pos_norm,
        cdo_att_norm=cdo_att_norm,
        pred_err_pos_norm=pred_err_pos_norm,
        pred_err_att_norm=pred_err_att_norm,
        command_rate_degps=command_rate_degps,
        compute_time_s=compute_time_s,
        input_saturation_ratio_hist=input_saturation_ratio_hist,
        input_saturation_active_hist=input_saturation_active_hist,
        hard_clamp_active_hist=hard_clamp_active_hist,
        terminal_homing_alpha_hist=terminal_homing_alpha_hist,
        scheduled_trim_speed_kts_hist=scheduled_trim_speed_kts_hist,
        scheduled_trim_phi_deg_hist=scheduled_trim_phi_deg_hist,
        scheduled_trim_theta_deg_hist=scheduled_trim_theta_deg_hist,
        terminal_errors=term_err,
        approach_terminal_errors=approach_term_err,
        failed_reason=failed_reason,
        final_index=final_index,
        approach_index=approach_index,
        completed_steps=completed_steps,
        total_steps=max(completed_steps, 1),
        min_deck_margin_m=isempty(finite_margin) ? NaN : minimum(finite_margin),
    )
end

function write_paper_rl_cdo_csv(result)
    cfg = result.cfg
    case_key = lowercase(cfg.case_name)
    path = joinpath(result.modified_cfg.output_dir, "case_$(case_key)_timeseries.csv")
    mkpath(dirname(path))
    open(path, "w") do io
        header = [
            "time_s",
            "heli_U_mps", "heli_V_mps", "heli_W_mps",
            "heli_X_m", "heli_Y_m", "heli_Z_m",
            "heli_P_radps", "heli_Q_radps", "heli_R_radps",
            "heli_phi_rad", "heli_theta_rad", "heli_psi_rad",
            "target_U_mps", "target_V_mps", "target_W_mps",
            "target_X_m", "target_Y_m", "target_Z_m",
            "target_P_radps", "target_Q_radps", "target_R_radps",
            "target_phi_rad", "target_theta_rad", "target_psi_rad",
            "safe_U_mps", "safe_V_mps", "safe_W_mps",
            "safe_X_m", "safe_Y_m", "safe_Z_m",
            "safe_P_radps", "safe_Q_radps", "safe_R_radps",
            "safe_phi_rad", "safe_theta_rad", "safe_psi_rad",
            "theta_c_deg", "theta_s_deg", "theta_0_deg", "theta_T_deg",
            "theta_uncon_c_deg", "theta_uncon_s_deg", "theta_uncon_0_deg", "theta_uncon_T_deg",
            "theta_raw_c_deg", "theta_raw_s_deg", "theta_raw_0_deg", "theta_raw_T_deg",
            "theta_smooth_c_deg", "theta_smooth_s_deg", "theta_smooth_0_deg", "theta_smooth_T_deg",
            "sat_delta_c_deg", "sat_delta_s_deg", "sat_delta_0_deg", "sat_delta_T_deg",
            "u_lat_pct", "u_lon_pct", "u_col_pct", "u_ped_pct",
            "deck_plane_upper_z_m", "deck_margin_m",
            "z1_pos_norm", "z2_pos_norm", "z1_att_norm", "z2_att_norm",
            "actor_pos_norm", "actor_att_norm", "cdo_pos_norm", "cdo_att_norm",
            "pred_err_pos_norm", "pred_err_att_norm",
            "command_rate_degps", "compute_time_s",
            "terminal_homing_alpha", "scheduled_trim_speed_kts", "scheduled_trim_phi_deg", "scheduled_trim_theta_deg",
            "input_saturation_ratio",
            "input_saturation_active", "hard_clamp_active", "phase", "controller_status",
        ]
        println(io, join(header, ","))
        for i in eachindex(result.time_s)
            x = result.state_hist[:, i]
            y_abs = shmpc_output_from_state_si(x)
            y_tgt = result.target_hist[:, i]
            y_safe = result.safe_ref_hist[:, i]
            row_num = [
                result.time_s[i],
                y_abs[1], y_abs[2], y_abs[3],
                y_abs[4], y_abs[5], y_abs[6],
                y_abs[7], y_abs[8], y_abs[9],
                y_abs[10], y_abs[11], y_abs[12],
                y_tgt[1], y_tgt[2], y_tgt[3],
                y_tgt[4], y_tgt[5], y_tgt[6],
                y_tgt[7], y_tgt[8], y_tgt[9],
                y_tgt[10], y_tgt[11], y_tgt[12],
                y_safe[1], y_safe[2], y_safe[3],
                y_safe[4], y_safe[5], y_safe[6],
                y_safe[7], y_safe[8], y_safe[9],
                y_safe[10], y_safe[11], y_safe[12],
                result.theta_cmd_hist[1, i], result.theta_cmd_hist[2, i], result.theta_cmd_hist[3, i], result.theta_cmd_hist[4, i],
                result.theta_uncon_hist[1, i], result.theta_uncon_hist[2, i], result.theta_uncon_hist[3, i], result.theta_uncon_hist[4, i],
                result.theta_raw_hist[1, i], result.theta_raw_hist[2, i], result.theta_raw_hist[3, i], result.theta_raw_hist[4, i],
                result.theta_smooth_hist[1, i], result.theta_smooth_hist[2, i], result.theta_smooth_hist[3, i], result.theta_smooth_hist[4, i],
                result.sat_delta_hist[1, i], result.sat_delta_hist[2, i], result.sat_delta_hist[3, i], result.sat_delta_hist[4, i],
                result.u_pct_hist[1, i], result.u_pct_hist[2, i], result.u_pct_hist[3, i], result.u_pct_hist[4, i],
                result.deck_plane_upper_z_m[i],
                result.deck_margin_m[i],
                result.z1_pos_norm[i], result.z2_pos_norm[i], result.z1_att_norm[i], result.z2_att_norm[i],
                result.actor_pos_norm[i], result.actor_att_norm[i], result.cdo_pos_norm[i], result.cdo_att_norm[i],
                result.pred_err_pos_norm[i], result.pred_err_att_norm[i],
                result.command_rate_degps[i], result.compute_time_s[i],
                result.terminal_homing_alpha_hist[i],
                result.scheduled_trim_speed_kts_hist[i],
                result.scheduled_trim_phi_deg_hist[i],
                result.scheduled_trim_theta_deg_hist[i],
                result.input_saturation_ratio_hist[i],
            ]
            num_txt = join(map(v -> @sprintf("%.9f", float(v)), row_num), ",")
            str_txt = join([
                string(result.input_saturation_active_hist[i]),
                string(result.hard_clamp_active_hist[i]),
                result.phase_hist[i],
                result.status_hist[i],
            ], ",")
            println(io, string(num_txt, ",", str_txt))
        end
    end
    return path
end

function write_paper_rl_cdo_metadata(result)
    cfg = result.cfg
    mod_cfg = result.modified_cfg
    paper_cfg = result.paper_cfg
    variant = result.variant
    case_key = lowercase(cfg.case_name)
    path = joinpath(mod_cfg.output_dir, "case_$(case_key)_metadata.txt")
    mkpath(dirname(path))
    vel_norm, pos_norm, rate_norm, att_norm = paper_terminal_norms(result.terminal_errors)
    active_window = 1:max(result.completed_steps, 1)
    sat_ratio = count(result.input_saturation_active_hist[active_window]) / max(length(active_window), 1)
    hard_ratio = count(result.hard_clamp_active_hist[active_window]) / max(length(active_window), 1)
    prev_meta = joinpath(@__DIR__, "outputs", "new_method_ablation", "full", "case_$(case_key)_metadata.txt")
    prev_margin = paper_read_metadata_value(prev_meta, "min_deck_margin_m")
    prev_pos = paper_read_metadata_value(prev_meta, "final_position_error_norm_m")
    prev_sat = paper_read_metadata_value(prev_meta, "input_saturation_ratio")
    open(path, "w") do io
        println(io, "Independent paper RL-CDO controller for GenHel deck landing Case $(cfg.case_name)")
        println(io, "controller_file = paper_rl_cdo_controller.jl")
        println(io, "runner_file = run_paper_rl_cdo_cases.jl")
        println(io, "uses_shmpc_solver = false")
        println(io, "uses_shmpc_nominal_theta = false")
        println(io, "uses_exact_paper_equations = partial")
        println(io, "uses_local_linearized_f_g_approximation = true")
        println(io, "local_linearization_source = speed/attitude scheduled linearize(GenHel!, x_trim, u_trim_pct, trim_xdot, 0.0) with fixed-trim fallback")
        println(io, "trim_speed_ftps = $(result.lin.trim_speed_ftps)")
        println(io, "trim_speed_kts = $(result.lin.trim_speed_kts)")
        println(io, "scheduled_linearization_enabled = $(paper_cfg.enable_scheduled_linearization)")
        println(io, "scheduled_linearization_points = $(length(result.lin.schedule_points))")
        println(io, "state_mapping = GenHel x[1:12]=[U,V,W,P,Q,R,phi,theta,psi,X,Y,Z], output y=[U,V,W,X,Y,Z,P,Q,R,phi,theta,psi]")
        println(io, "input_mapping = theta_deg=[theta_c,theta_s,theta_0,theta_T] -> pct_from_theta(theta_deg, theta_to_pct, theta_bias_deg)")
        println(io, "equivalent_position_loop = local linearized acceleration rows A[1:3,:], B_theta[1:3,:]")
        println(io, "equivalent_attitude_loop = local linearized angular acceleration rows A[4:6,:], B_theta[4:6,:]")
        println(io, "variant = $(variant.name)")
        println(io, "enable_ispa = $(variant.enable_ispa)")
        println(io, "enable_cdo = $(variant.enable_cdo)")
        println(io, "basic_cdo = $(variant.basic_cdo)")
        println(io, "enable_actor_critic = $(variant.enable_actor_critic)")
        println(io, "enable_saturation_smoothing = $(variant.enable_saturation_smoothing)")
        println(io, "ispa_formula_source = paper Section 3, equations 17-25 implemented with 3-point backward difference and second-order Taylor prediction")
        println(io, "saturation_formula_source = paper Section 3.2, asymmetric erf smooth saturation approximation with Delta(v)=smooth_sat(v)-hard_sat(v)")
        println(io, "actor_critic_formula_source = paper equations 56-59 and 107-110 implemented with bounded RBF actor/critic weights")
        println(io, "cdo_formula_source = paper equations 67 and 116; basic_cdo removes prediction-error feedback following Ref [21] comparison")
        println(io, "backstepping_formula_source = paper equations 82 and 130 mapped to local linear f/g acceleration inversion")
        println(io, "dt_s = $(getfield(cfg, :dt_s))")
        println(io, "approach_horizon_steps = $(getfield(cfg, :horizon_steps))")
        println(io, "touchdown_steps = $(mod_cfg.touchdown_steps)")
        println(io, "theta_blend = $(paper_cfg.theta_blend)")
        println(io, "theta_rate_scale = $(paper_cfg.theta_rate_scale)")
        println(io, "ispa_eta = $(paper_cfg.ispa_eta)")
        println(io, "ispa_predict_steps = $(paper_cfg.ispa_predict_steps)")
        println(io, "ispa_margin_scale = $(paper_cfg.ispa_margin_scale)")
        println(io, "ispa_min_margin = $(paper_cfg.ispa_min_margin)")
        println(io, "deck_guard_margin_m = $(paper_cfg.deck_guard_margin_m)")
        println(io, "deck_guard_lookahead_s = $(paper_cfg.deck_guard_lookahead_s)")
        println(io, "deck_guard_collective_gain = $(paper_cfg.deck_guard_collective_gain)")
        println(io, "deck_guard_sink_gain = $(paper_cfg.deck_guard_sink_gain)")
        println(io, "deck_guard_accel_gain = $(paper_cfg.deck_guard_accel_gain)")
        println(io, "deck_guard_sink_accel_gain = $(paper_cfg.deck_guard_sink_accel_gain)")
        println(io, "deck_guard_accel_limit_mps2 = $(paper_cfg.deck_guard_accel_limit_mps2)")
        println(io, "terminal_deck_guard_m = $(paper_cfg.terminal_deck_guard_m)")
        println(io, "deck_guard_ref_z_gain = $(paper_cfg.deck_guard_ref_z_gain)")
        println(io, "terminal_homing_window_s = $(paper_cfg.terminal_homing_window_s)")
        println(io, "terminal_homing_pos_gain = $(paper_cfg.terminal_homing_pos_gain)")
        println(io, "terminal_homing_vel_limit_mps = $(paper_cfg.terminal_homing_vel_limit_mps)")
        println(io, "terminal_att_homing_gain = $(paper_cfg.terminal_att_homing_gain)")
        println(io, "sat_smooth_k = $(paper_cfg.sat_smooth_k)")
        println(io, "actor_lr = $(paper_cfg.actor_lr)")
        println(io, "critic_lr = $(paper_cfg.critic_lr)")
        println(io, "rbf_width = $(paper_cfg.rbf_width)")
        println(io, "rbf_basis_count = $(size(paper_rbf_centers(), 2))")
        println(io, "case_e_surrogate_statement = Case E is a GenHel-compatible high-speed surrogate, not a strict highest-EI SCONE reproduction.")
        println(io, "failed_reason = $(result.failed_reason)")
        println(io, "completed_steps = $(result.completed_steps)")
        println(io, "min_deck_margin_m = $(result.min_deck_margin_m)")
        println(io, "final_velocity_error_norm_mps = $(vel_norm)")
        println(io, "final_position_error_norm_m = $(pos_norm)")
        println(io, "final_rate_error_norm_degps = $(rate_norm)")
        println(io, "final_attitude_error_norm_deg = $(att_norm)")
        println(io, "input_saturation_ratio = $(sat_ratio)")
        println(io, "hard_clamp_ratio = $(hard_ratio)")
        println(io, "max_command_rate_degps = $(paper_finite_max(result.command_rate_degps))")
        println(io, "mean_command_rate_degps = $(paper_finite_mean(result.command_rate_degps))")
        println(io, "mean_compute_time_s = $(paper_finite_mean(result.compute_time_s))")
        println(io, "mean_cdo_pos_norm = $(paper_finite_mean(result.cdo_pos_norm))")
        println(io, "mean_cdo_att_norm = $(paper_finite_mean(result.cdo_att_norm))")
        println(io, "previous_layer_full_min_deck_margin_m = $(prev_margin)")
        println(io, "previous_layer_full_final_position_error_norm_m = $(prev_pos)")
        println(io, "previous_layer_full_input_saturation_ratio = $(prev_sat)")
        if prev_margin isa Number && isfinite(prev_margin)
            println(io, "delta_vs_previous_min_deck_margin_m = $(result.min_deck_margin_m - prev_margin)")
        end
        if prev_pos isa Number && isfinite(prev_pos)
            println(io, "delta_vs_previous_final_position_error_norm_m = $(pos_norm - prev_pos)")
        end
        if prev_sat isa Number && isfinite(prev_sat)
            println(io, "delta_vs_previous_input_saturation_ratio = $(sat_ratio - prev_sat)")
        end
        println(io, "final_terminal_errors:")
        for key in ("U_mps", "V_mps", "W_mps", "X_m", "Y_m", "Z_m", "P_degps", "Q_degps", "R_degps", "phi_deg", "theta_deg", "psi_deg")
            println(io, "  $(key) = $(result.terminal_errors[key])")
        end
    end
    return path
end

function main_paper_rl_cdo(args::Vector{String})
    mod_args, overrides = paper_split_args(args)
    paper_cfg, variant = paper_config_from_overrides(overrides)
    for mod_cfg in modified_cases_from_args(mod_args)
        println("running_paper_rl_cdo_case=$(mod_cfg.case_name) variant=$(variant.name)")
        result = run_paper_rl_cdo_case(mod_cfg, paper_cfg, variant)
        csv_path = write_paper_rl_cdo_csv(result)
        meta_path = write_paper_rl_cdo_metadata(result)
        println("case=$(mod_cfg.case_name) variant=$(variant.name) csv=$(csv_path)")
        println("case=$(mod_cfg.case_name) variant=$(variant.name) metadata=$(meta_path)")
        println("case=$(mod_cfg.case_name) variant=$(variant.name) final_reason=$(result.failed_reason)")
        println("case=$(mod_cfg.case_name) variant=$(variant.name) min_deck_margin_m=$(result.min_deck_margin_m)")
        println("case=$(mod_cfg.case_name) variant=$(variant.name) terminal_X_m=$(result.terminal_errors["X_m"])")
        println("case=$(mod_cfg.case_name) variant=$(variant.name) terminal_Y_m=$(result.terminal_errors["Y_m"])")
        println("case=$(mod_cfg.case_name) variant=$(variant.name) terminal_Z_m=$(result.terminal_errors["Z_m"])")
    end
end

if lowercase(basename(PROGRAM_FILE)) == lowercase(basename(@__FILE__))
    main_paper_rl_cdo(ARGS)
end
