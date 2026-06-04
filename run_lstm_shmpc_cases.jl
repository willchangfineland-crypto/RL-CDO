if pwd() != @__DIR__
    cd(@__DIR__)
end

using Printf
using Statistics

include("run_shmpc_case_cde.jl")
include("lstm_shmpc_bridge.jl")

const LSTM_SHMPC_OUTPUT_ROOT = joinpath(@__DIR__, "outputs", "lstm_shmpc")

function lstm_all_case_names(include_e::Bool)
    return include_e ? ["A", "B", "C", "D", "E"] : ["A", "B", "C", "D"]
end

function parse_case_selector(value::AbstractString, include_e::Bool)
    key = lowercase(strip(value))
    if key == "all"
        return lstm_all_case_names(include_e)
    end
    names = [uppercase(strip(x)) for x in split(value, ",") if !isempty(strip(x))]
    isempty(names) && error("No valid case names provided")
    return names
end

function parse_mode_selector(value::AbstractString)
    key = lowercase(strip(value))
    if key == "all"
        return ["baseline_bridge", "baseline_preview", "lstm_shmpc_v1"]
    elseif key in ("baseline_bridge", "baseline_preview", "lstm_shmpc_v1", "lstm_shmpc_v1v2")
        return [key]
    end
    error("Unknown mode $(value). Use baseline_bridge, baseline_preview, lstm_shmpc_v1, lstm_shmpc_v1v2, or all.")
end

function lstm_make_case_cfg(case_name::AbstractString)
    key = uppercase(strip(case_name))
    if key in ("A", "B")
        return default_case_config(key)
    elseif key in ("C", "D", "E")
        return default_cde_config(key)
    end
    error("Unknown case $(case_name)")
end

function lstm_apply_weight_overrides!(cfg, overrides::Dict{String, Float64})
    for (key, value) in overrides
        if key == "terminal_weight"
            cfg.terminal_weight = value
        elseif key == "input_weight"
            cfg.input_weight = value
        elseif key == "delta_weight"
            cfg.delta_weight = value
        end
    end
    return cfg
end

function parse_lstm_args(args::Vector{String})
    integration_config_path = joinpath(@__DIR__, "configs", "lstm_shmpc_integration.json")
    output_root = LSTM_SHMPC_OUTPUT_ROOT
    checkpoint_path = ""
    cases = ["A", "B", "C", "D"]
    modes = ["baseline_bridge"]
    include_e = false
    predictor_overrides = Dict{Symbol, Any}()
    weight_overrides = Dict{String, Float64}()
    for arg in args
        startswith(arg, "--") || error("Expected --key=value or --flag, got $(arg)")
        if arg == "--include-e"
            include_e = true
            cases = lstm_all_case_names(true)
            continue
        end
        parts = split(arg[3:end], "="; limit=2)
        length(parts) == 2 || error("Expected --key=value, got $(arg)")
        key, value = parts
        if key == "case"
            cases = parse_case_selector(value, include_e)
        elseif key == "mode"
            modes = parse_mode_selector(value)
        elseif key == "integration-config"
            integration_config_path = abspath(value)
        elseif key == "checkpoint"
            checkpoint_path = abspath(value)
        elseif key == "output-root"
            output_root = abspath(value)
        elseif key == "terminal-weight"
            weight_overrides["terminal_weight"] = parse(Float64, value)
        elseif key == "input-weight"
            weight_overrides["input_weight"] = parse(Float64, value)
        elseif key == "delta-weight"
            weight_overrides["delta_weight"] = parse(Float64, value)
        elseif key == "history-steps"
            predictor_overrides[:history_steps] = parse(Int, value)
        elseif key == "predictor-horizon-steps"
            predictor_overrides[:predictor_horizon_steps] = parse(Int, value)
        elseif key == "mc-samples"
            predictor_overrides[:mc_samples] = parse(Int, value)
        elseif key == "reference-blend"
            predictor_overrides[:reference_blend] = parse(Float64, value)
        elseif key == "temporal-smoothing-alpha"
            predictor_overrides[:temporal_smoothing_alpha] = parse(Float64, value)
        elseif key == "residual-reference-gain"
            predictor_overrides[:residual_reference_gain] = parse(Float64, value)
        elseif key == "residual-terminal-gain"
            predictor_overrides[:residual_terminal_gain] = parse(Float64, value)
        elseif key == "adaptive-deck-margin-gain"
            predictor_overrides[:adaptive_deck_margin_gain] = parse(Float64, value)
        elseif key == "deck-terminal-std-threshold"
            predictor_overrides[:deck_terminal_std_threshold] = parse(Float64, value)
        elseif key == "residual-terminal-std-threshold"
            predictor_overrides[:residual_terminal_std_threshold] = parse(Float64, value)
        elseif key == "recent-residual-rms-threshold"
            predictor_overrides[:recent_residual_rms_threshold] = parse(Float64, value)
        else
            error("Unknown argument --$(key)")
        end
    end
    predictor_cfg = lstm_shmpc_load_predictor_config(integration_config_path; predictor_overrides...)
    if !isempty(checkpoint_path)
        predictor_cfg.checkpoint_path = checkpoint_path
    end
    return cases, modes, output_root, predictor_cfg, weight_overrides
end

function lstm_setup_environment!(cfg::CaseABConfig, model::CaseABModel)
    global CETI_INPUT_FN = t -> zeros(4)
    global EXTERNAL_WIND_NED_FN = (t, x) -> zeros(3)
    global GE_ENABLED = false
    global GE_GROUND_Z_NED = 0.0
    global GE_MIN_H_OVER_R = 0.5
    global GE_MIN_SCALE = 0.2
    return nothing
end

function lstm_setup_environment!(cfg::CDEConfig, model::CDEModel)
    global CETI_INPUT_FN = cfg.enable_ceti ? build_ceti_pct_fn(cfg, model) : (t -> zeros(4))
    global EXTERNAL_WIND_NED_FN = (t, x) -> zeros(3)
    global GE_ENABLED = false
    global GE_GROUND_Z_NED = 0.0
    global GE_MIN_H_OVER_R = 0.5
    global GE_MIN_SCALE = 0.2
    return nothing
end

function lstm_build_case_model(cfg::CaseABConfig)
    return build_case_model(cfg)
end

function lstm_build_case_model(cfg::CDEConfig)
    return build_cde_model(cfg)
end

function lstm_run_case(cfg, predictor_cfg::LSTMSHMPCPredictorConfig)
    mkpath(cfg.output_dir)
    model = lstm_build_case_model(cfg)
    lstm_setup_environment!(cfg, model)

    rt_cfg = deepcopy(predictor_cfg)
    rt = lstm_shmpc_initialize_bridge(rt_cfg)
    lstm_shmpc_reset!(rt)

    N = cfg.horizon_steps
    times = collect(0.0:cfg.dt_s:(N * cfg.dt_s))
    nx = length(model.x_trim)
    state_hist = zeros(nx, N + 1)
    target_hist = zeros(12, N + 1)
    plane_hist = fill(NaN, N + 1)
    deck_margin_hist = fill(NaN, N + 1)
    theta_cmd_hist = zeros(4, N + 1)
    u_pct_hist = zeros(4, N + 1)
    solver_status = fill("not_run", N + 1)
    solver_feasible = falses(N + 1)
    solver_obj = fill(NaN, N + 1)
    solver_time_s = fill(NaN, N + 1)
    solver_violation = fill(NaN, N + 1)
    predictor_deck_used = falses(N + 1)
    predictor_residual_used = falses(N + 1)
    predictor_fallback_used = falses(N + 1)
    predictor_gate_reason = fill("initial", N + 1)
    predictor_deck_terminal_std = fill(NaN, N + 1)
    predictor_residual_terminal_std = fill(NaN, N + 1)
    predictor_recent_residual_rms = fill(NaN, N + 1)
    predictor_adaptive_margin_extra_m = fill(0.0, N + 1)
    predictor_preview_horizon_steps = zeros(Int, N + 1)

    x_abs = initial_state_abs(cfg, model)
    xdot = zeros(nx)
    xdot .= vec(GenHel!(zeros(nx), x_abs, model.u_trim_pct, 0.0))
    theta_prev_deg = copy(model.theta_trim_deg)
    last_theta_cmd_deg = copy(model.theta_trim_deg)
    last_u_pct = copy(model.u_trim_pct)
    last_result = nothing
    failed_reason = "time_limit"

    state_hist[:, 1] .= x_abs
    target_hist[:, 1] .= target_output_abs_si(cfg, 0.0)
    theta_cmd_hist[:, 1] .= last_theta_cmd_deg
    u_pct_hist[:, 1] .= last_u_pct
    solver_status[1] = "initial"
    solver_feasible[1] = true
    predictor_gate_reason[1] = rt.last_gate_reason

    fdyn = (dx, x, u, t) -> vec(GenHel!(dx, x, u, t))
    for k in 1:N
        t_now = times[k]
        H = max(1, N - k + 1)
        y_now_abs = shmpc_output_from_state_si(x_abs)
        lstm_shmpc_append_observation!(rt, cfg, t_now, y_now_abs, theta_prev_deg)
        ref, bounds, info = lstm_shmpc_reference_and_bounds(cfg, y_now_abs, model.theta_trim_deg, t_now, H, rt)
        result = shmpc_solve!(model.cache, [collect(float.(x_abs)); 1.0], theta_prev_deg, ref, bounds)
        theta_cmd_deg = result.feasible ? collect(float.(result.u_sequence[:, 1])) : copy(theta_prev_deg)
        u_pct = pct_from_theta(theta_cmd_deg, model.theta_to_pct, model.theta_bias_deg)

        solver_status[k] = result.termination_status
        solver_feasible[k] = result.feasible
        solver_obj[k] = result.objective_value
        solver_time_s[k] = result.solve_time_s
        solver_violation[k] = result.max_constraint_violation
        theta_cmd_hist[:, k] .= theta_cmd_deg
        u_pct_hist[:, k] .= u_pct
        target_hist[:, k] .= target_output_abs_si(cfg, t_now)
        plane_hist[k] = isfinite(bounds.y_max[6, 1]) ? bounds.y_max[6, 1] : NaN
        deck_margin_hist[k] = isfinite(plane_hist[k]) ? plane_hist[k] - y_now_abs[6] : NaN
        predictor_deck_used[k] = info.deck_used
        predictor_residual_used[k] = info.residual_used
        predictor_fallback_used[k] = info.fallback_used
        predictor_gate_reason[k] = info.gate_reason
        predictor_deck_terminal_std[k] = info.deck_terminal_std
        predictor_residual_terminal_std[k] = info.residual_terminal_std
        predictor_recent_residual_rms[k] = info.recent_residual_rms
        predictor_adaptive_margin_extra_m[k] = info.adaptive_margin_extra_m
        predictor_preview_horizon_steps[k] = info.preview_horizon_steps

        finp_step = _t -> u_pct
        x_next = nothing
        xdot_next = nothing
        integration_ok = true
        try
            x_next, xdot_next = rk4(fdyn, finp_step, t_now, cfg.dt_s, xdot, x_abs, zeros(4))
        catch
            integration_ok = false
            failed_reason = "integration_error"
        end
        if !integration_ok || x_next === nothing || xdot_next === nothing || any(!isfinite, x_next)
            if integration_ok
                failed_reason = "non_finite_state"
            end
            last_theta_cmd_deg = theta_cmd_deg
            last_u_pct = u_pct
            last_result = result
            state_hist[:, k + 1] .= x_abs
            target_hist[:, k + 1] .= target_output_abs_si(cfg, times[k + 1])
            plane_hist[k + 1] = plane_hist[k]
            deck_margin_hist[k + 1] = deck_margin_hist[k]
            theta_cmd_hist[:, k + 1] .= theta_cmd_deg
            u_pct_hist[:, k + 1] .= u_pct
            solver_status[k + 1] = "aborted_non_finite"
            predictor_deck_used[k + 1] = predictor_deck_used[k]
            predictor_residual_used[k + 1] = predictor_residual_used[k]
            predictor_fallback_used[k + 1] = predictor_fallback_used[k]
            predictor_gate_reason[k + 1] = predictor_gate_reason[k]
            predictor_deck_terminal_std[k + 1] = predictor_deck_terminal_std[k]
            predictor_residual_terminal_std[k + 1] = predictor_residual_terminal_std[k]
            predictor_recent_residual_rms[k + 1] = predictor_recent_residual_rms[k]
            predictor_adaptive_margin_extra_m[k + 1] = predictor_adaptive_margin_extra_m[k]
            predictor_preview_horizon_steps[k + 1] = predictor_preview_horizon_steps[k]
            break
        end

        x_abs .= x_next
        xdot .= xdot_next
        theta_prev_deg .= theta_cmd_deg
        last_theta_cmd_deg = theta_cmd_deg
        last_u_pct = u_pct
        last_result = result

        state_hist[:, k + 1] .= x_abs
        target_hist[:, k + 1] .= target_output_abs_si(cfg, times[k + 1])
        plane_hist[k + 1] = plane_hist[k]
        theta_cmd_hist[:, k + 1] .= theta_cmd_deg
        u_pct_hist[:, k + 1] .= u_pct
        solver_status[k + 1] = result.termination_status
        solver_feasible[k + 1] = result.feasible
        solver_obj[k + 1] = result.objective_value
        solver_time_s[k + 1] = result.solve_time_s
        solver_violation[k + 1] = result.max_constraint_violation
        predictor_deck_used[k + 1] = predictor_deck_used[k]
        predictor_residual_used[k + 1] = predictor_residual_used[k]
        predictor_fallback_used[k + 1] = predictor_fallback_used[k]
        predictor_gate_reason[k + 1] = predictor_gate_reason[k]
        predictor_deck_terminal_std[k + 1] = predictor_deck_terminal_std[k]
        predictor_residual_terminal_std[k + 1] = predictor_residual_terminal_std[k]
        predictor_recent_residual_rms[k + 1] = predictor_recent_residual_rms[k]
        predictor_adaptive_margin_extra_m[k + 1] = predictor_adaptive_margin_extra_m[k]
        predictor_preview_horizon_steps[k + 1] = predictor_preview_horizon_steps[k]
    end

    for i in eachindex(times)
        if isnan(deck_margin_hist[i])
            y_abs = shmpc_output_from_state_si(state_hist[:, i])
            deck_margin_hist[i] = isfinite(plane_hist[i]) ? plane_hist[i] - y_abs[6] : NaN
        end
    end

    final_output_abs = shmpc_output_from_state_si(state_hist[:, end])
    touchdown_target_abs = touchdown_reference_abs_si(cfg, N * cfg.dt_s)
    term_err = terminal_error_map(final_output_abs, touchdown_target_abs)
    finite_margin = deck_margin_hist[isfinite.(deck_margin_hist)]
    finite_solver_time = solver_time_s[isfinite.(solver_time_s)]
    feasible_steps = count(solver_feasible[2:end])
    total_steps = max(length(solver_feasible) - 1, 1)
    constraint_violation_count = count(v -> isfinite(v) && v > 1.0e-6, solver_violation[2:end])
    success = feasible_steps == total_steps &&
              constraint_violation_count == 0 &&
              (isempty(finite_margin) || minimum(finite_margin) >= -1.0e-6)

    return (
        cfg=cfg,
        model=model,
        mode=rt_cfg.mode,
        predictor_cfg=rt_cfg,
        predictor_checkpoint_loaded=rt.checkpoint_loaded,
        time_s=times,
        state_hist=state_hist,
        target_hist=target_hist,
        deck_plane_upper_z_m=plane_hist,
        deck_margin_m=deck_margin_hist,
        theta_cmd_hist=theta_cmd_hist,
        u_pct_hist=u_pct_hist,
        solver_status=solver_status,
        solver_feasible=solver_feasible,
        solver_obj=solver_obj,
        solver_time_s=solver_time_s,
        solver_violation=solver_violation,
        predictor_deck_used=predictor_deck_used,
        predictor_residual_used=predictor_residual_used,
        predictor_fallback_used=predictor_fallback_used,
        predictor_gate_reason=predictor_gate_reason,
        predictor_deck_terminal_std=predictor_deck_terminal_std,
        predictor_residual_terminal_std=predictor_residual_terminal_std,
        predictor_recent_residual_rms=predictor_recent_residual_rms,
        predictor_adaptive_margin_extra_m=predictor_adaptive_margin_extra_m,
        predictor_preview_horizon_steps=predictor_preview_horizon_steps,
        terminal_errors=term_err,
        failed_reason=failed_reason,
        final_result=last_result,
        feasible_steps=feasible_steps,
        total_steps=total_steps,
        feasible_fraction=feasible_steps / total_steps,
        min_deck_margin_m=isempty(finite_margin) ? NaN : minimum(finite_margin),
        median_solver_time_s=isempty(finite_solver_time) ? NaN : median(finite_solver_time),
        worst_solver_time_s=isempty(finite_solver_time) ? NaN : maximum(finite_solver_time),
        constraint_violation_count=constraint_violation_count,
        success=success,
        predictor_fallback_count=rt.fallback_count,
        predictor_deck_fallback_count=rt.deck_fallback_count,
        predictor_residual_fallback_count=rt.residual_fallback_count,
    )
end

function write_lstm_case_csv(result)
    cfg = result.cfg
    case_key = lowercase(cfg.case_name)
    path = joinpath(cfg.output_dir, "case_$(case_key)_timeseries.csv")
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
            "theta_c_deg", "theta_s_deg", "theta_0_deg", "theta_T_deg",
            "u_lat_pct", "u_lon_pct", "u_col_pct", "u_ped_pct",
            "beta0_deg", "betac_deg", "betas_deg", "betad_deg",
            "zeta0_deg", "zetac_deg", "zetas_deg", "zetad_deg",
            "deck_plane_upper_z_m",
            "deck_margin_m",
            "solver_status", "solver_feasible", "solver_objective", "solver_time_s", "solver_violation",
            "predictor_deck_used", "predictor_residual_used", "predictor_fallback_used",
            "predictor_gate_reason", "predictor_deck_terminal_std", "predictor_residual_terminal_std",
            "predictor_recent_residual_rms", "predictor_adaptive_margin_extra_m", "predictor_preview_horizon_steps",
        ]
        println(io, join(header, ","))
        for i in eachindex(result.time_s)
            x = result.state_hist[:, i]
            y_abs = shmpc_output_from_state_si(x)
            y_tgt = result.target_hist[:, i]
            rotor = rotor_modal_angles_deg(x)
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
                result.theta_cmd_hist[1, i],
                result.theta_cmd_hist[2, i],
                result.theta_cmd_hist[3, i],
                result.theta_cmd_hist[4, i],
                result.u_pct_hist[1, i],
                result.u_pct_hist[2, i],
                result.u_pct_hist[3, i],
                result.u_pct_hist[4, i],
                rotor.beta0,
                rotor.betac,
                rotor.betas,
                rotor.betad,
                rotor.zeta0,
                rotor.zetac,
                rotor.zetas,
                rotor.zetad,
                result.deck_plane_upper_z_m[i],
                result.deck_margin_m[i],
            ]
            num_txt = join(map(v -> @sprintf("%.9f", float(v)), row_num), ",")
            str_txt = join([
                result.solver_status[i],
                string(result.solver_feasible[i]),
                @sprintf("%.9f", float(result.solver_obj[i])),
                @sprintf("%.9f", float(result.solver_time_s[i])),
                @sprintf("%.9f", float(result.solver_violation[i])),
                string(result.predictor_deck_used[i]),
                string(result.predictor_residual_used[i]),
                string(result.predictor_fallback_used[i]),
                result.predictor_gate_reason[i],
                @sprintf("%.9f", float(result.predictor_deck_terminal_std[i])),
                @sprintf("%.9f", float(result.predictor_residual_terminal_std[i])),
                @sprintf("%.9f", float(result.predictor_recent_residual_rms[i])),
                @sprintf("%.9f", float(result.predictor_adaptive_margin_extra_m[i])),
                string(result.predictor_preview_horizon_steps[i]),
            ], ",")
            println(io, string(num_txt, ",", str_txt))
        end
    end
    return path
end

function write_lstm_case_metadata(result)
    cfg = result.cfg
    case_key = lowercase(cfg.case_name)
    path = joinpath(cfg.output_dir, "case_$(case_key)_metadata.txt")
    mkpath(dirname(path))
    open(path, "w") do io
        theta_trim_txt = join([@sprintf("%.6f", x) for x in result.model.theta_trim_deg], ", ")
        u_trim_txt = join([@sprintf("%.6f", x) for x in result.model.u_trim_pct], ", ")
        println(io, "LSTM-SHMPC Case $(cfg.case_name) reproduction")
        println(io, "mode = $(result.mode)")
        println(io, "dt_s = $(cfg.dt_s)")
        println(io, "horizon_steps = $(cfg.horizon_steps)")
        println(io, "maneuver_time_s = $(cfg.dt_s * cfg.horizon_steps)")
        println(io, "target_vx_ms = $(cfg.target_vx_ms)")
        if hasproperty(cfg, :prediction_speed_scale)
            println(io, "prediction_speed_scale = $(cfg.prediction_speed_scale)")
        end
        if hasproperty(cfg, :deck_motion_scale)
            println(io, "deck_motion_scale = $(cfg.deck_motion_scale)")
        end
        println(io, "constrained = $(getproperty(cfg, :constrained))")
        if hasproperty(cfg, :enable_ceti)
            println(io, "enable_ceti = $(cfg.enable_ceti)")
            println(io, "ceti_sigma_w_ms = $(cfg.ceti_sigma_w_ms)")
            println(io, "ceti_seed = $(cfg.ceti_seed)")
        end
        println(io, "stage_z_weight = $(cfg.stage_z_weight)")
        println(io, "stage_psi_weight = $(cfg.stage_psi_weight)")
        println(io, "terminal_weight = $(cfg.terminal_weight)")
        println(io, "input_weight = $(cfg.input_weight)")
        println(io, "delta_weight = $(cfg.delta_weight)")
        println(io, "touchdown_plane_offset_m = $(cfg.touchdown_plane_offset_m)")
        println(io, "initial_clearance_m = $(cfg.initial_clearance_m)")
        println(io, "terminal_clearance_m = $(cfg.terminal_clearance_m)")
        println(io, "predictor_checkpoint_path = $(result.predictor_cfg.checkpoint_path)")
        println(io, "predictor_checkpoint_loaded = $(result.predictor_checkpoint_loaded)")
        println(io, "predictor_history_steps = $(result.predictor_cfg.history_steps)")
        println(io, "predictor_horizon_steps = $(result.predictor_cfg.predictor_horizon_steps)")
        println(io, "predictor_mc_samples = $(result.predictor_cfg.mc_samples)")
        println(io, "baseline_preview_delay_steps = $(result.predictor_cfg.baseline_preview_delay_steps)")
        println(io, "baseline_preview_horizon_steps = $(result.predictor_cfg.baseline_preview_horizon_steps)")
        println(io, "baseline_preview_noise_scale = $(result.predictor_cfg.baseline_preview_noise_scale)")
        println(io, "baseline_preview_seed = $(result.predictor_cfg.baseline_preview_seed)")
        println(io, "baseline_preview_heave_bias_m = $(result.predictor_cfg.baseline_preview_heave_bias_m)")
        println(io, "baseline_preview_pitch_bias_rad = $(result.predictor_cfg.baseline_preview_pitch_bias_rad)")
        println(io, "baseline_preview_roll_bias_rad = $(result.predictor_cfg.baseline_preview_roll_bias_rad)")
        println(io, "reference_blend = $(result.predictor_cfg.reference_blend)")
        println(io, "temporal_smoothing_alpha = $(result.predictor_cfg.temporal_smoothing_alpha)")
        println(io, "residual_reference_gain = $(result.predictor_cfg.residual_reference_gain)")
        println(io, "residual_terminal_gain = $(result.predictor_cfg.residual_terminal_gain)")
        println(io, "adaptive_deck_margin_gain = $(result.predictor_cfg.adaptive_deck_margin_gain)")
        println(io, "deck_terminal_std_threshold = $(result.predictor_cfg.deck_terminal_std_threshold)")
        println(io, "residual_terminal_std_threshold = $(result.predictor_cfg.residual_terminal_std_threshold)")
        println(io, "recent_residual_rms_threshold = $(result.predictor_cfg.recent_residual_rms_threshold)")
        println(io, "failed_reason = $(result.failed_reason)")
        println(io, "success = $(result.success)")
        println(io, "feasible_steps = $(result.feasible_steps)")
        println(io, "total_steps = $(result.total_steps)")
        println(io, "feasible_fraction = $(result.feasible_fraction)")
        println(io, "min_deck_margin_m = $(result.min_deck_margin_m)")
        println(io, "constraint_violation_count = $(result.constraint_violation_count)")
        println(io, "median_solver_time_s = $(result.median_solver_time_s)")
        println(io, "worst_solver_time_s = $(result.worst_solver_time_s)")
        println(io, "predictor_fallback_count = $(result.predictor_fallback_count)")
        println(io, "predictor_deck_fallback_count = $(result.predictor_deck_fallback_count)")
        println(io, "predictor_residual_fallback_count = $(result.predictor_residual_fallback_count)")
        println(io, "theta_trim_deg = $(theta_trim_txt)")
        println(io, "u_trim_pct = $(u_trim_txt)")
        println(io, "terminal_errors:")
        for key in ("U_mps", "V_mps", "W_mps", "X_m", "Y_m", "Z_m", "P_degps", "Q_degps", "R_degps", "phi_deg", "theta_deg", "psi_deg")
            println(io, "  $(key) = $(result.terminal_errors[key])")
        end
        println(io, "assumption_1 = The LSTM deck head only augments target and deck preview; it does not replace the SHMPC QP, terminal set, tube, or RPI core.")
        println(io, "assumption_2 = The main benchmark uses a degraded external preview model with delay, bias, finite horizon, and smooth deterministic noise to approximate a more realistic upstream ship-motion predictor.")
        println(io, "assumption_3 = The residual head is optional and only biases reference or conservative deck margin at runtime.")
        println(io, "assumption_4 = The predictor time base is aligned with the rollout dt_s; no free-running predictor clock is introduced here.")
    end
    return path
end

function main(args::Vector{String})
    cases, modes, output_root, predictor_cfg, weight_overrides = parse_lstm_args(args)
    for mode in modes
        println("running_mode=$(mode)")
        for case_name in cases
            cfg = lstm_make_case_cfg(case_name)
            lstm_apply_weight_overrides!(cfg, weight_overrides)
            cfg.output_dir = joinpath(output_root, mode)
            run_predictor_cfg = deepcopy(predictor_cfg)
            run_predictor_cfg.mode = mode
            if mode == "baseline_bridge" || mode == "baseline_preview"
                run_predictor_cfg.enabled = false
            else
                run_predictor_cfg.enabled = true
            end
            result = lstm_run_case(cfg, run_predictor_cfg)
            csv_path = write_lstm_case_csv(result)
            meta_path = write_lstm_case_metadata(result)
            println("case=$(cfg.case_name) mode=$(mode) csv=$(csv_path)")
            println("case=$(cfg.case_name) mode=$(mode) metadata=$(meta_path)")
            println("case=$(cfg.case_name) mode=$(mode) success=$(result.success)")
            println("case=$(cfg.case_name) mode=$(mode) feasible_fraction=$(result.feasible_fraction)")
            println("case=$(cfg.case_name) mode=$(mode) min_deck_margin_m=$(result.min_deck_margin_m)")
            println("case=$(cfg.case_name) mode=$(mode) terminal_X_m=$(result.terminal_errors["X_m"])")
            println("case=$(cfg.case_name) mode=$(mode) terminal_Y_m=$(result.terminal_errors["Y_m"])")
            println("case=$(cfg.case_name) mode=$(mode) terminal_Z_m=$(result.terminal_errors["Z_m"])")
        end
    end
end

if lowercase(basename(PROGRAM_FILE)) == lowercase(basename(@__FILE__))
    main(ARGS)
end
