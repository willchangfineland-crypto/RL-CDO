const NEW_METHOD_INVOCATION_DIR = pwd()

if pwd() != @__DIR__
    cd(@__DIR__)
end

using LinearAlgebra
using Printf

include("run_shmpc_modified_cases.jl")
include("new_method_controller.jl")

const NEW_METHOD_OUTPUT_DIR = joinpath(@__DIR__, "outputs", "new_method_cases")

function new_method_split_args(args::Vector{String})
    method_overrides = Dict{String, String}()
    modified_args = String[]
    for arg in args
        startswith(arg, "--") || error("Unknown argument format: $(arg)")
        parts = split(arg[3:end], "="; limit=2)
        length(parts) == 2 || error("Expected --key=value, got $(arg)")
        key, value = parts
        if key in (
            "variant",
            "tracking-gain-scale",
            "disturbance-gain-scale",
            "actor-limit-deg",
            "actor-lr",
            "critic-lr",
            "safe-ref-alpha",
            "approach-safe-z-margin-m",
            "touchdown-safe-z-margin-m",
        )
            method_overrides[key] = value
        else
            push!(modified_args, arg)
        end
    end
    if !any(startswith(arg, "--output-dir=") for arg in modified_args)
        push!(modified_args, "--output-dir=$(NEW_METHOD_OUTPUT_DIR)")
    end
    return modified_args, method_overrides
end

function new_method_config_from_overrides(overrides::Dict{String, String})
    variant_name = get(overrides, "variant", "full")
    cfg = NewMethodConfig(variant_name=variant_name)
    for (key, value) in overrides
        if key == "variant"
            continue
        elseif key == "tracking-gain-scale"
            cfg.tracking_gain_scale = parse(Float64, value)
        elseif key == "disturbance-gain-scale"
            cfg.disturbance_gain_scale = parse(Float64, value)
        elseif key == "actor-limit-deg"
            cfg.actor_limit_deg = parse(Float64, value)
        elseif key == "actor-lr"
            cfg.actor_lr = parse(Float64, value)
        elseif key == "critic-lr"
            cfg.critic_lr = parse(Float64, value)
        elseif key == "safe-ref-alpha"
            cfg.safe_ref_alpha = parse(Float64, value)
        elseif key == "approach-safe-z-margin-m"
            cfg.approach_safe_z_margin_m = parse(Float64, value)
        elseif key == "touchdown-safe-z-margin-m"
            cfg.touchdown_safe_z_margin_m = parse(Float64, value)
        else
            error("Unknown new-method override --$(key)")
        end
    end
    return cfg, new_method_variant_config(variant_name)
end

function new_method_finite_mean(v::AbstractVector{<:Real})
    vals = [float(x) for x in v if isfinite(float(x))]
    return isempty(vals) ? NaN : sum(vals) / length(vals)
end

function new_method_terminal_norms(err::Dict)
    vel = norm([err["U_mps"], err["V_mps"], err["W_mps"]])
    pos = norm([err["X_m"], err["Y_m"], err["Z_m"]])
    rate = norm([err["P_degps"], err["Q_degps"], err["R_degps"]])
    att = norm([err["phi_deg"], err["theta_deg"], err["psi_deg"]])
    return vel, pos, rate, att
end

function run_new_method_case(mod_cfg::ModifiedCaseConfig, method_cfg::NewMethodConfig, variant::NewMethodVariantConfig)
    mkpath(mod_cfg.output_dir)
    base_cfg = modified_base_config(mod_cfg)
    model = modified_build_model(base_cfg)
    modified_setup_disturbance(base_cfg, model)

    N_app = getfield(base_cfg, :horizon_steps)
    N_td = max(mod_cfg.touchdown_steps, 0)
    N_total = N_app + N_td
    dt = getfield(base_cfg, :dt_s)

    approach_problem = SHMPCProblem(
        Ad=model.problem.Ad,
        Bd=model.problem.Bd,
        Cd=model.problem.Cd,
        weights=modified_approach_weights(base_cfg),
        max_horizon_steps=N_app,
        solver=model.problem.solver,
    )
    touchdown_problem = SHMPCProblem(
        Ad=model.problem.Ad,
        Bd=model.problem.Bd,
        Cd=model.problem.Cd,
        weights=modified_touchdown_weights(base_cfg),
        max_horizon_steps=max(N_td, 1),
        solver=model.problem.solver,
    )
    radius, penalty = modified_z0_radius_and_penalty(approach_problem, mod_cfg)
    approach_cache = SHMPCModifiedCache(
        problem=approach_problem,
        cfg=SHMPCModifiedSolverConfig(
            block_count=mod_cfg.block_count,
            z0_radius=radius,
            z0_penalty_diag=penalty,
        ),
    )
    touchdown_cache = SHMPCModifiedCache(
        problem=touchdown_problem,
        cfg=SHMPCModifiedSolverConfig(
            block_count=max(1, mod_cfg.touchdown_block_count),
            z0_radius=radius,
            z0_penalty_diag=penalty,
        ),
    )

    times = collect(0.0:dt:(N_total * dt))
    nx = length(model.x_trim)
    state_hist = zeros(nx, N_total + 1)
    target_hist = zeros(12, N_total + 1)
    raw_ref_hist = fill(NaN, 12, N_total + 1)
    safe_ref_hist = fill(NaN, 12, N_total + 1)
    plane_hist = fill(NaN, N_total + 1)
    theta_cmd_hist = zeros(4, N_total + 1)
    theta_base_hist = fill(NaN, 4, N_total + 1)
    theta_raw_hist = fill(NaN, 4, N_total + 1)
    theta_smooth_hist = fill(NaN, 4, N_total + 1)
    tracking_corr_hist = fill(NaN, 4, N_total + 1)
    disturbance_corr_hist = fill(NaN, 4, N_total + 1)
    actor_corr_hist = fill(NaN, 4, N_total + 1)
    u_pct_hist = zeros(4, N_total + 1)
    solver_status = fill("not_run", N_total + 1)
    solver_feasible = falses(N_total + 1)
    solver_obj = fill(NaN, N_total + 1)
    solver_time_s = fill(NaN, N_total + 1)
    solver_violation = fill(NaN, N_total + 1)
    phase_hist = fill("not_run", N_total + 1)
    z0_error_norm = fill(NaN, N_total + 1)
    ancillary_norm_deg = fill(NaN, N_total + 1)
    disturbance_norm = fill(NaN, N_total + 1)
    disturbance_rate_norm = fill(NaN, N_total + 1)
    method_disturbance_norm = fill(NaN, N_total + 1)
    prediction_error_norm = fill(NaN, N_total + 1)
    actor_norm_deg = fill(NaN, N_total + 1)
    critic_value = fill(NaN, N_total + 1)
    td_error = fill(NaN, N_total + 1)
    safe_ref_adjustment_norm = fill(NaN, N_total + 1)
    command_rate_degps = fill(NaN, N_total + 1)
    method_compute_time_s = fill(NaN, N_total + 1)
    input_saturation_ratio_hist = fill(0.0, N_total + 1)
    input_saturation_active_hist = falses(N_total + 1)
    soft_saturation_active_hist = falses(N_total + 1)
    hard_clamp_active_hist = falses(N_total + 1)
    input_tightening_hist_deg = fill(NaN, N_total + 1)
    deck_margin_buffer_hist_m = fill(NaN, N_total + 1)
    forecast_position_radius_hist_m = fill(0.0, N_total + 1)
    forecast_velocity_radius_hist_mps = fill(0.0, N_total + 1)
    forecast_attitude_radius_hist_rad = fill(0.0, N_total + 1)
    forecast_rate_radius_hist_radps = fill(0.0, N_total + 1)
    forecast_input_tightening_hist_deg = fill(0.0, N_total + 1)
    forecast_deck_margin_hist_m = fill(0.0, N_total + 1)
    forecast_terminal_margin_hist = fill(Inf, N_total + 1)
    forecast_terminal_empty_hist = falses(N_total + 1)
    forecast_commit_allowed_hist = trues(N_total + 1)
    forecast_commit_denied_count = 0

    x_abs = initial_state_abs(base_cfg, model)
    xdot = vec(GenHel!(zeros(nx), x_abs, model.u_trim_pct, 0.0))
    theta_prev_deg = copy(model.theta_trim_deg)
    last_result = nothing
    failed_reason = "time_limit"
    dhat_y = zeros(12)
    dhat_rate = zeros(12)
    predicted_y_next = shmpc_output_from_state_si(x_abs)
    controller_state = new_method_initialize_state(method_cfg, variant)
    completed_steps = 0

    state_hist[:, 1] .= x_abs
    target_hist[:, 1] .= touchdown_reference_abs_si(base_cfg, 0.0)
    raw_ref_hist[:, 1] .= target_hist[:, 1]
    safe_ref_hist[:, 1] .= target_hist[:, 1]
    plane_hist[1] = modified_deck_upper_bound_abs_z_m(base_cfg, mod_cfg, 0.0, 1, max(N_app, 1), :approach) - mod_cfg.deck_tube_margin_m
    theta_cmd_hist[:, 1] .= theta_prev_deg
    theta_base_hist[:, 1] .= theta_prev_deg
    theta_raw_hist[:, 1] .= theta_prev_deg
    theta_smooth_hist[:, 1] .= theta_prev_deg
    tracking_corr_hist[:, 1] .= zeros(4)
    disturbance_corr_hist[:, 1] .= zeros(4)
    actor_corr_hist[:, 1] .= zeros(4)
    u_pct_hist[:, 1] .= model.u_trim_pct
    solver_status[1] = "initial"
    solver_feasible[1] = true
    phase_hist[1] = "approach_init"
    z0_error_norm[1] = 0.0
    ancillary_norm_deg[1] = 0.0
    disturbance_norm[1] = 0.0
    disturbance_rate_norm[1] = 0.0
    method_disturbance_norm[1] = 0.0
    prediction_error_norm[1] = 0.0
    actor_norm_deg[1] = 0.0
    critic_value[1] = 0.0
    td_error[1] = 0.0
    safe_ref_adjustment_norm[1] = 0.0
    command_rate_degps[1] = 0.0
    method_compute_time_s[1] = 0.0
    input_tightening_hist_deg[1] = mod_cfg.input_tightening_deg
    deck_margin_buffer_hist_m[1] = mod_cfg.deck_tube_margin_m
    forecast_terminal_margin_hist[1] = Inf
    forecast_commit_allowed_hist[1] = true

    Ky_app = modified_ancillary_gain(mod_cfg)
    Ky_td = mod_cfg.touchdown_gain_scale .* Ky_app
    fdyn = (dx, x, u, t) -> vec(GenHel!(dx, x, u, t))

    for k in 1:N_total
        t_now = times[k]
        phase = k <= N_app ? :approach : :touchdown
        H = phase == :approach ? max(1, N_app - k + 1) : max(1, N_total - k + 1)
        problem = phase == :approach ? approach_problem : touchdown_problem
        cache = phase == :approach ? approach_cache : touchdown_cache
        Ky = phase == :approach ? Ky_app : Ky_td

        y_now_abs = shmpc_output_from_state_si(x_abs)
        if k > 1
            residual = y_now_abs .- predicted_y_next
            modified_observer_update!(dhat_y, dhat_rate, residual, mod_cfg, dt)
        end
        dist_metric = variant.enable_cdo ? modified_observer_metric(dhat_y) : 0.0

        ref = SHMPCReference(
            y_ref=Matrix(float.(modified_stage_reference_abs_matrix(base_cfg, mod_cfg, y_now_abs, t_now, H; phase=phase))),
            u_ref=repeat(reshape(model.theta_trim_deg, :, 1), 1, H),
        )
        bounds = case_bounds(base_cfg, H, t_now)
        input_margin_eff, deck_margin_eff = modified_apply_tightening!(
            bounds,
            base_cfg,
            mod_cfg,
            H,
            t_now;
            phase=phase,
            disturbance_metric=dist_metric,
        )
        terminal_window = phase == :touchdown ? H : min(H, max(1, mod_cfg.terminal_funnel_steps))
        forecast_diag = apply_forecast_error_tightening!(
            bounds,
            mod_cfg.forecast_tube,
            nothing,
            k,
            H;
            problem=problem,
            Ky=Ky,
            terminal_steps=terminal_window,
            phase=phase,
        )
        if !forecast_diag.commit_allowed
            forecast_commit_denied_count += 1
        end
        result = forecast_diag.commit_allowed ?
            shmpc_modified_solve!(cache, [collect(float.(x_abs)); 1.0], theta_prev_deg, ref, bounds) :
            SHMPCModifiedSolveResult(
                feasible=false,
                termination_status="FORECAST_TERMINAL_EMPTY",
                primal_status="NO_COMMIT",
                raw_status="forecast tube denied commit",
                horizon_steps=H,
                block_count=cache.cfg.block_count,
                z0=[collect(float.(x_abs)); 1.0],
                u_sequence=repeat(reshape(copy(theta_prev_deg), :, 1), 1, H),
            )

        theta_nom_deg = result.feasible ? collect(float.(result.u_sequence[:, 1])) : copy(theta_prev_deg)
        y_nom0 = result.feasible ? problem.Cd * result.z0 : y_now_abs
        e_y_nom = y_now_abs .- y_nom0
        theta_cmd_deg, method_diag = new_method_command!(
            controller_state,
            x_abs,
            theta_prev_deg,
            ref,
            bounds,
            base_cfg,
            mod_cfg,
            model,
            t_now,
            dt,
            phase;
            nominal_theta_deg=theta_nom_deg,
            nominal_y0=y_nom0,
        )
        u_pct = pct_from_theta(theta_cmd_deg, model.theta_to_pct, model.theta_bias_deg)

        solver_status[k] = result.termination_status
        solver_feasible[k] = result.feasible
        solver_obj[k] = result.objective_value
        solver_time_s[k] = result.solve_time_s
        solver_violation[k] = result.max_constraint_violation
        phase_hist[k] = string(phase)
        z0_error_norm[k] = norm(e_y_nom)
        ancillary_norm_deg[k] = norm(theta_cmd_deg .- theta_nom_deg)
        disturbance_norm[k] = dist_metric
        disturbance_rate_norm[k] = norm(dhat_rate .* dt ./ modified_observer_limits())
        method_disturbance_norm[k] = method_diag.disturbance_norm
        prediction_error_norm[k] = method_diag.prediction_error_norm
        actor_norm_deg[k] = method_diag.actor_norm_deg
        critic_value[k] = method_diag.critic_value
        td_error[k] = method_diag.td_error
        safe_ref_adjustment_norm[k] = method_diag.safe_ref_adjustment_norm
        command_rate_degps[k] = method_diag.command_rate_degps
        method_compute_time_s[k] = method_diag.compute_time_s
        input_saturation_ratio_hist[k] = method_diag.input_saturation_ratio
        input_saturation_active_hist[k] = method_diag.input_saturation_active
        soft_saturation_active_hist[k] = method_diag.soft_saturation_active
        hard_clamp_active_hist[k] = method_diag.hard_clamp_active
        input_tightening_hist_deg[k] = input_margin_eff
        deck_margin_buffer_hist_m[k] = deck_margin_eff + forecast_diag.first_deck_margin_m
        forecast_position_radius_hist_m[k] = forecast_diag.max_position_radius_m
        forecast_velocity_radius_hist_mps[k] = forecast_diag.max_velocity_radius_mps
        forecast_attitude_radius_hist_rad[k] = forecast_diag.max_attitude_radius_rad
        forecast_rate_radius_hist_radps[k] = forecast_diag.max_angular_rate_radius_radps
        forecast_input_tightening_hist_deg[k] = forecast_diag.max_input_tightening
        forecast_deck_margin_hist_m[k] = forecast_diag.max_deck_margin_m
        forecast_terminal_margin_hist[k] = forecast_diag.min_terminal_margin
        forecast_terminal_empty_hist[k] = forecast_diag.terminal_set_empty
        forecast_commit_allowed_hist[k] = forecast_diag.commit_allowed
        theta_cmd_hist[:, k] .= theta_cmd_deg
        theta_base_hist[:, k] .= method_diag.theta_base_deg
        theta_raw_hist[:, k] .= method_diag.theta_raw_deg
        theta_smooth_hist[:, k] .= method_diag.theta_smooth_deg
        tracking_corr_hist[:, k] .= method_diag.tracking_corr_deg
        disturbance_corr_hist[:, k] .= method_diag.disturbance_corr_deg
        actor_corr_hist[:, k] .= method_diag.actor_corr_deg
        raw_ref_hist[:, k] .= method_diag.raw_ref
        safe_ref_hist[:, k] .= method_diag.safe_ref
        u_pct_hist[:, k] .= u_pct
        target_hist[:, k] .= touchdown_reference_abs_si(base_cfg, t_now)
        plane_hist[k] = modified_deck_upper_bound_abs_z_m(base_cfg, mod_cfg, t_now, 1, H, phase) - deck_margin_eff - forecast_diag.first_deck_margin_m
        predicted_y_next = result.feasible ? result.y_sequence[:, 1] : y_now_abs

        local x_next
        local xdot_next
        try
            x_next, xdot_next = rk4(fdyn, _t -> u_pct, t_now, dt, xdot, x_abs, zeros(4))
        catch
            failed_reason = "integration_error"
            state_hist[:, k + 1] .= x_abs
            theta_cmd_hist[:, k + 1] .= theta_cmd_deg
            u_pct_hist[:, k + 1] .= u_pct
            phase_hist[k + 1] = string(phase)
            solver_status[k + 1] = "aborted_integration_error"
            completed_steps = k
            break
        end
        if any(!isfinite, x_next)
            failed_reason = "non_finite_state"
            state_hist[:, k + 1] .= x_abs
            theta_cmd_hist[:, k + 1] .= theta_cmd_deg
            u_pct_hist[:, k + 1] .= u_pct
            phase_hist[k + 1] = string(phase)
            solver_status[k + 1] = "aborted_non_finite"
            completed_steps = k
            break
        end

        x_abs .= x_next
        xdot .= xdot_next
        theta_prev_deg .= theta_cmd_deg
        last_result = result
        completed_steps = k

        state_hist[:, k + 1] .= x_abs
        target_hist[:, k + 1] .= touchdown_reference_abs_si(base_cfg, times[k + 1])
        raw_ref_hist[:, k + 1] .= method_diag.raw_ref
        safe_ref_hist[:, k + 1] .= method_diag.safe_ref
        plane_hist[k + 1] = modified_deck_upper_bound_abs_z_m(base_cfg, mod_cfg, times[k + 1], H, H, phase) - deck_margin_eff
        theta_cmd_hist[:, k + 1] .= theta_cmd_deg
        theta_base_hist[:, k + 1] .= method_diag.theta_base_deg
        theta_raw_hist[:, k + 1] .= method_diag.theta_raw_deg
        theta_smooth_hist[:, k + 1] .= method_diag.theta_smooth_deg
        tracking_corr_hist[:, k + 1] .= method_diag.tracking_corr_deg
        disturbance_corr_hist[:, k + 1] .= method_diag.disturbance_corr_deg
        actor_corr_hist[:, k + 1] .= method_diag.actor_corr_deg
        u_pct_hist[:, k + 1] .= u_pct
        solver_status[k + 1] = result.termination_status
        solver_feasible[k + 1] = result.feasible
        solver_obj[k + 1] = result.objective_value
        solver_time_s[k + 1] = result.solve_time_s
        solver_violation[k + 1] = result.max_constraint_violation
        phase_hist[k + 1] = string(phase)
        z0_error_norm[k + 1] = z0_error_norm[k]
        ancillary_norm_deg[k + 1] = ancillary_norm_deg[k]
        disturbance_norm[k + 1] = disturbance_norm[k]
        disturbance_rate_norm[k + 1] = disturbance_rate_norm[k]
        method_disturbance_norm[k + 1] = method_disturbance_norm[k]
        prediction_error_norm[k + 1] = prediction_error_norm[k]
        actor_norm_deg[k + 1] = actor_norm_deg[k]
        critic_value[k + 1] = critic_value[k]
        td_error[k + 1] = td_error[k]
        safe_ref_adjustment_norm[k + 1] = safe_ref_adjustment_norm[k]
        command_rate_degps[k + 1] = command_rate_degps[k]
        method_compute_time_s[k + 1] = method_compute_time_s[k]
        input_saturation_ratio_hist[k + 1] = input_saturation_ratio_hist[k]
        input_saturation_active_hist[k + 1] = input_saturation_active_hist[k]
        soft_saturation_active_hist[k + 1] = soft_saturation_active_hist[k]
        hard_clamp_active_hist[k + 1] = hard_clamp_active_hist[k]
        input_tightening_hist_deg[k + 1] = input_margin_eff
        deck_margin_buffer_hist_m[k + 1] = deck_margin_eff + forecast_diag.first_deck_margin_m
        forecast_position_radius_hist_m[k + 1] = forecast_position_radius_hist_m[k]
        forecast_velocity_radius_hist_mps[k + 1] = forecast_velocity_radius_hist_mps[k]
        forecast_attitude_radius_hist_rad[k + 1] = forecast_attitude_radius_hist_rad[k]
        forecast_rate_radius_hist_radps[k + 1] = forecast_rate_radius_hist_radps[k]
        forecast_input_tightening_hist_deg[k + 1] = forecast_input_tightening_hist_deg[k]
        forecast_deck_margin_hist_m[k + 1] = forecast_deck_margin_hist_m[k]
        forecast_terminal_margin_hist[k + 1] = forecast_terminal_margin_hist[k]
        forecast_terminal_empty_hist[k + 1] = forecast_terminal_empty_hist[k]
        forecast_commit_allowed_hist[k + 1] = forecast_commit_allowed_hist[k]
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
    approach_mask = startswith.(phase_hist, "approach")
    touchdown_mask = phase_hist .== "touchdown"
    finite_approach_margin = deck_margin[approach_mask .& isfinite.(deck_margin)]
    finite_touchdown_margin = deck_margin[touchdown_mask .& isfinite.(deck_margin)]
    feasible_steps = count(solver_feasible[2:(completed_steps + 1)])
    total_steps = max(completed_steps, 1)
    if completed_steps == N_total
        failed_reason = "completed"
    end

    return (
        cfg=base_cfg,
        modified_cfg=mod_cfg,
        method_cfg=method_cfg,
        variant=variant,
        controller_state=controller_state,
        model=model,
        time_s=times,
        state_hist=state_hist,
        target_hist=target_hist,
        raw_ref_hist=raw_ref_hist,
        safe_ref_hist=safe_ref_hist,
        deck_plane_upper_z_m=plane_hist,
        deck_margin_m=deck_margin,
        theta_cmd_hist=theta_cmd_hist,
        theta_base_hist=theta_base_hist,
        theta_raw_hist=theta_raw_hist,
        theta_smooth_hist=theta_smooth_hist,
        tracking_corr_hist=tracking_corr_hist,
        disturbance_corr_hist=disturbance_corr_hist,
        actor_corr_hist=actor_corr_hist,
        u_pct_hist=u_pct_hist,
        solver_status=solver_status,
        solver_feasible=solver_feasible,
        solver_obj=solver_obj,
        solver_time_s=solver_time_s,
        solver_violation=solver_violation,
        phase_hist=phase_hist,
        z0_error_norm=z0_error_norm,
        ancillary_norm_deg=ancillary_norm_deg,
        disturbance_norm=disturbance_norm,
        disturbance_rate_norm=disturbance_rate_norm,
        method_disturbance_norm=method_disturbance_norm,
        prediction_error_norm=prediction_error_norm,
        actor_norm_deg=actor_norm_deg,
        critic_value=critic_value,
        td_error=td_error,
        safe_ref_adjustment_norm=safe_ref_adjustment_norm,
        command_rate_degps=command_rate_degps,
        method_compute_time_s=method_compute_time_s,
        input_saturation_ratio_hist=input_saturation_ratio_hist,
        input_saturation_active_hist=input_saturation_active_hist,
        soft_saturation_active_hist=soft_saturation_active_hist,
        hard_clamp_active_hist=hard_clamp_active_hist,
        input_tightening_hist_deg=input_tightening_hist_deg,
        deck_margin_buffer_hist_m=deck_margin_buffer_hist_m,
        forecast_position_radius_hist_m=forecast_position_radius_hist_m,
        forecast_velocity_radius_hist_mps=forecast_velocity_radius_hist_mps,
        forecast_attitude_radius_hist_rad=forecast_attitude_radius_hist_rad,
        forecast_rate_radius_hist_radps=forecast_rate_radius_hist_radps,
        forecast_input_tightening_hist_deg=forecast_input_tightening_hist_deg,
        forecast_deck_margin_hist_m=forecast_deck_margin_hist_m,
        forecast_terminal_margin_hist=forecast_terminal_margin_hist,
        forecast_terminal_empty_hist=forecast_terminal_empty_hist,
        forecast_commit_allowed_hist=forecast_commit_allowed_hist,
        forecast_commit_denied_count=forecast_commit_denied_count,
        terminal_errors=term_err,
        approach_terminal_errors=approach_term_err,
        failed_reason=failed_reason,
        final_result=last_result,
        final_index=final_index,
        approach_index=approach_index,
        completed_steps=completed_steps,
        feasible_steps=feasible_steps,
        total_steps=total_steps,
        feasible_fraction=feasible_steps / total_steps,
        min_deck_margin_m=isempty(finite_margin) ? NaN : minimum(finite_margin),
        approach_min_deck_margin_m=isempty(finite_approach_margin) ? NaN : minimum(finite_approach_margin),
        touchdown_min_deck_margin_m=isempty(finite_touchdown_margin) ? NaN : minimum(finite_touchdown_margin),
    )
end

function write_new_method_case_csv(result)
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
            "theta_base_c_deg", "theta_base_s_deg", "theta_base_0_deg", "theta_base_T_deg",
            "theta_raw_c_deg", "theta_raw_s_deg", "theta_raw_0_deg", "theta_raw_T_deg",
            "theta_smooth_c_deg", "theta_smooth_s_deg", "theta_smooth_0_deg", "theta_smooth_T_deg",
            "tracking_corr_c_deg", "tracking_corr_s_deg", "tracking_corr_0_deg", "tracking_corr_T_deg",
            "disturbance_corr_c_deg", "disturbance_corr_s_deg", "disturbance_corr_0_deg", "disturbance_corr_T_deg",
            "actor_corr_c_deg", "actor_corr_s_deg", "actor_corr_0_deg", "actor_corr_T_deg",
            "u_lat_pct", "u_lon_pct", "u_col_pct", "u_ped_pct",
            "beta0_deg", "betac_deg", "betas_deg", "betad_deg",
            "zeta0_deg", "zetac_deg", "zetas_deg", "zetad_deg",
            "deck_plane_upper_z_m",
            "z0_error_norm", "ancillary_norm_deg", "disturbance_norm", "disturbance_rate_norm",
            "method_disturbance_norm", "prediction_error_norm", "actor_norm_deg", "critic_value", "td_error",
            "safe_ref_adjustment_norm", "command_rate_degps", "method_compute_time_s", "input_saturation_ratio",
            "input_tightening_deg_effective", "deck_margin_buffer_m_effective",
            "forecast_position_radius_m", "forecast_velocity_radius_mps",
            "forecast_attitude_radius_rad", "forecast_rate_radius_radps",
            "forecast_input_tightening_deg", "forecast_deck_margin_m",
            "forecast_terminal_margin",
            "input_saturation_active", "soft_saturation_active", "hard_clamp_active",
            "forecast_terminal_set_empty", "forecast_commit_allowed",
            "phase", "solver_status", "solver_feasible", "solver_objective", "solver_time_s", "solver_violation",
        ]
        println(io, join(header, ","))
        for i in eachindex(result.time_s)
            x = result.state_hist[:, i]
            y_abs = shmpc_output_from_state_si(x)
            y_tgt = result.target_hist[:, i]
            y_safe = result.safe_ref_hist[:, i]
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
                y_safe[1], y_safe[2], y_safe[3],
                y_safe[4], y_safe[5], y_safe[6],
                y_safe[7], y_safe[8], y_safe[9],
                y_safe[10], y_safe[11], y_safe[12],
                result.theta_cmd_hist[1, i], result.theta_cmd_hist[2, i],
                result.theta_cmd_hist[3, i], result.theta_cmd_hist[4, i],
                result.theta_base_hist[1, i], result.theta_base_hist[2, i],
                result.theta_base_hist[3, i], result.theta_base_hist[4, i],
                result.theta_raw_hist[1, i], result.theta_raw_hist[2, i],
                result.theta_raw_hist[3, i], result.theta_raw_hist[4, i],
                result.theta_smooth_hist[1, i], result.theta_smooth_hist[2, i],
                result.theta_smooth_hist[3, i], result.theta_smooth_hist[4, i],
                result.tracking_corr_hist[1, i], result.tracking_corr_hist[2, i],
                result.tracking_corr_hist[3, i], result.tracking_corr_hist[4, i],
                result.disturbance_corr_hist[1, i], result.disturbance_corr_hist[2, i],
                result.disturbance_corr_hist[3, i], result.disturbance_corr_hist[4, i],
                result.actor_corr_hist[1, i], result.actor_corr_hist[2, i],
                result.actor_corr_hist[3, i], result.actor_corr_hist[4, i],
                result.u_pct_hist[1, i], result.u_pct_hist[2, i],
                result.u_pct_hist[3, i], result.u_pct_hist[4, i],
                rotor.beta0, rotor.betac, rotor.betas, rotor.betad,
                rotor.zeta0, rotor.zetac, rotor.zetas, rotor.zetad,
                result.deck_plane_upper_z_m[i],
                result.z0_error_norm[i],
                result.ancillary_norm_deg[i],
                result.disturbance_norm[i],
                result.disturbance_rate_norm[i],
                result.method_disturbance_norm[i],
                result.prediction_error_norm[i],
                result.actor_norm_deg[i],
                result.critic_value[i],
                result.td_error[i],
                result.safe_ref_adjustment_norm[i],
                result.command_rate_degps[i],
                result.method_compute_time_s[i],
                result.input_saturation_ratio_hist[i],
                result.input_tightening_hist_deg[i],
                result.deck_margin_buffer_hist_m[i],
                result.forecast_position_radius_hist_m[i],
                result.forecast_velocity_radius_hist_mps[i],
                result.forecast_attitude_radius_hist_rad[i],
                result.forecast_rate_radius_hist_radps[i],
                result.forecast_input_tightening_hist_deg[i],
                result.forecast_deck_margin_hist_m[i],
                result.forecast_terminal_margin_hist[i],
            ]
            num_txt = join(map(v -> @sprintf("%.9f", float(v)), row_num), ",")
            str_txt = join([
                string(result.input_saturation_active_hist[i]),
                string(result.soft_saturation_active_hist[i]),
                string(result.hard_clamp_active_hist[i]),
                string(result.forecast_terminal_empty_hist[i]),
                string(result.forecast_commit_allowed_hist[i]),
                result.phase_hist[i],
                result.solver_status[i],
                string(result.solver_feasible[i]),
                @sprintf("%.9f", float(result.solver_obj[i])),
                @sprintf("%.9f", float(result.solver_time_s[i])),
                @sprintf("%.9f", float(result.solver_violation[i])),
            ], ",")
            println(io, string(num_txt, ",", str_txt))
        end
    end
    return path
end

function write_new_method_metadata(result)
    cfg = result.cfg
    mod_cfg = result.modified_cfg
    method_cfg = result.method_cfg
    variant = result.variant
    case_key = lowercase(cfg.case_name)
    path = joinpath(mod_cfg.output_dir, "case_$(case_key)_metadata.txt")
    mkpath(dirname(path))
    finite_forecast_terminal = result.forecast_terminal_margin_hist[isfinite.(result.forecast_terminal_margin_hist)]
    min_forecast_terminal_margin = isempty(finite_forecast_terminal) ? Inf : minimum(finite_forecast_terminal)
    vel_norm, pos_norm, rate_norm, att_norm = new_method_terminal_norms(result.terminal_errors)
    active_window = 1:max(result.completed_steps, 1)
    input_sat_ratio = count(result.input_saturation_active_hist[active_window]) / max(length(active_window), 1)
    soft_sat_ratio = count(result.soft_saturation_active_hist[active_window]) / max(length(active_window), 1)
    hard_clamp_ratio = count(result.hard_clamp_active_hist[active_window]) / max(length(active_window), 1)
    finite_cmd_rate = result.command_rate_degps[isfinite.(result.command_rate_degps)]
    max_cmd_rate = isempty(finite_cmd_rate) ? NaN : maximum(finite_cmd_rate)
    mean_cmd_rate = isempty(finite_cmd_rate) ? NaN : sum(finite_cmd_rate) / length(finite_cmd_rate)
    open(path, "w") do io
        println(io, "RL-CDO safe tracking migration for GenHel deck landing Case $(cfg.case_name)")
        println(io, "source_paper = Safe tracking control for unmanned aerial helicopter under input saturation based on reinforcement learning and disturbance observer")
        println(io, "method_features = ISPA safe signal generation, smooth input saturation approximation with final hard clamp, low-dimensional actor-critic uncertainty compensation, improved coordinated disturbance observer with predictor-error feedback, dynamic-surface/backstepping-style tracking correction")
        println(io, "implementation_note = The unavailable paper-specific UAH equations are mapped onto the current GenHel 12-output interface; the existing SHMPC command is used as a nominal virtual control and the migrated RL-CDO method supplies the safety, disturbance, saturation and adaptive tracking layer.")
        println(io, "variant = $(variant.name)")
        println(io, "enable_ispa = $(variant.enable_ispa)")
        println(io, "enable_cdo = $(variant.enable_cdo)")
        println(io, "improved_cdo = $(variant.improved_cdo)")
        println(io, "enable_predictor_feedback = $(variant.enable_predictor_feedback)")
        println(io, "enable_actor_critic = $(variant.enable_actor_critic)")
        println(io, "enable_saturation_smoothing = $(variant.enable_saturation_smoothing)")
        println(io, "enable_velocity_constraints = $(variant.enable_velocity_constraints)")
        println(io, "dt_s = $(getfield(cfg, :dt_s))")
        println(io, "approach_horizon_steps = $(getfield(cfg, :horizon_steps))")
        println(io, "touchdown_steps = $(mod_cfg.touchdown_steps)")
        println(io, "block_count = $(mod_cfg.block_count)")
        println(io, "touchdown_block_count = $(mod_cfg.touchdown_block_count)")
        println(io, "tracking_gain_scale = $(method_cfg.tracking_gain_scale)")
        println(io, "touchdown_gain_scale = $(method_cfg.touchdown_gain_scale)")
        println(io, "disturbance_gain_scale = $(method_cfg.disturbance_gain_scale)")
        println(io, "actor_limit_deg = $(method_cfg.actor_limit_deg)")
        println(io, "actor_lr = $(method_cfg.actor_lr)")
        println(io, "critic_lr = $(method_cfg.critic_lr)")
        println(io, "nn_leakage = $(method_cfg.nn_leakage)")
        println(io, "cdo_lead_alpha = $(method_cfg.cdo_lead_alpha)")
        println(io, "cdo_follow_beta = $(method_cfg.cdo_follow_beta)")
        println(io, "predictor_ref_gain = $(method_cfg.predictor_ref_gain)")
        println(io, "predictor_feedback_gain = $(method_cfg.predictor_feedback_gain)")
        println(io, "safe_ref_alpha = $(method_cfg.safe_ref_alpha)")
        println(io, "approach_safe_z_margin_m = $(method_cfg.approach_safe_z_margin_m)")
        println(io, "touchdown_safe_z_margin_m = $(method_cfg.touchdown_safe_z_margin_m)")
        println(io, "deck_guard_margin_m = $(method_cfg.deck_guard_margin_m)")
        println(io, "deck_guard_gain_deg_per_m = $(method_cfg.deck_guard_gain_deg_per_m)")
        println(io, "velocity_abs_limits_mps = $(method_cfg.velocity_abs_limits_mps)")
        println(io, "experiment_ceti_seed = $(mod_cfg.ceti_seed)")
        println(io, "forecast_tube_enabled = $(mod_cfg.forecast_tube.enabled)")
        println(io, "forecast_tube_mode = $(mod_cfg.forecast_tube.mode)")
        if cfg isa CDEConfig
            println(io, "enable_ceti = $(cfg.enable_ceti)")
            println(io, "ceti_sigma_w_ms = $(cfg.ceti_sigma_w_ms)")
            println(io, "prediction_speed_scale = $(cfg.prediction_speed_scale)")
            println(io, "deck_motion_scale = $(cfg.deck_motion_scale)")
        end
        println(io, "failed_reason = $(result.failed_reason)")
        println(io, "completed_steps = $(result.completed_steps)")
        println(io, "feasible_fraction = $(result.feasible_fraction)")
        println(io, "min_deck_margin_m = $(result.min_deck_margin_m)")
        println(io, "approach_min_deck_margin_m = $(result.approach_min_deck_margin_m)")
        println(io, "touchdown_min_deck_margin_m = $(result.touchdown_min_deck_margin_m)")
        println(io, "final_velocity_error_norm_mps = $(vel_norm)")
        println(io, "final_position_error_norm_m = $(pos_norm)")
        println(io, "final_rate_error_norm_degps = $(rate_norm)")
        println(io, "final_attitude_error_norm_deg = $(att_norm)")
        println(io, "input_saturation_ratio = $(input_sat_ratio)")
        println(io, "soft_saturation_ratio = $(soft_sat_ratio)")
        println(io, "hard_clamp_ratio = $(hard_clamp_ratio)")
        println(io, "max_command_rate_degps = $(max_cmd_rate)")
        println(io, "mean_command_rate_degps = $(mean_cmd_rate)")
        println(io, "mean_method_compute_time_s = $(new_method_finite_mean(result.method_compute_time_s))")
        println(io, "mean_disturbance_estimate_norm = $(new_method_finite_mean(result.method_disturbance_norm))")
        println(io, "max_disturbance_estimate_norm = $(maximum(result.method_disturbance_norm[isfinite.(result.method_disturbance_norm)]))")
        println(io, "mean_prediction_error_norm = $(new_method_finite_mean(result.prediction_error_norm))")
        println(io, "mean_actor_norm_deg = $(new_method_finite_mean(result.actor_norm_deg))")
        println(io, "forecast_max_position_radius_m = $(maximum(result.forecast_position_radius_hist_m))")
        println(io, "forecast_max_velocity_radius_mps = $(maximum(result.forecast_velocity_radius_hist_mps))")
        println(io, "forecast_max_attitude_radius_rad = $(maximum(result.forecast_attitude_radius_hist_rad))")
        println(io, "forecast_max_rate_radius_radps = $(maximum(result.forecast_rate_radius_hist_radps))")
        println(io, "forecast_max_input_tightening_deg = $(maximum(result.forecast_input_tightening_hist_deg))")
        println(io, "forecast_max_deck_margin_m = $(maximum(result.forecast_deck_margin_hist_m))")
        println(io, "forecast_min_terminal_margin = $(min_forecast_terminal_margin)")
        println(io, "forecast_terminal_set_empty = $(any(result.forecast_terminal_empty_hist))")
        println(io, "forecast_commit_denied_count = $(result.forecast_commit_denied_count)")
        println(io, "approach_terminal_errors:")
        for key in ("U_mps", "V_mps", "W_mps", "X_m", "Y_m", "Z_m", "P_degps", "Q_degps", "R_degps", "phi_deg", "theta_deg", "psi_deg")
            println(io, "  $(key) = $(result.approach_terminal_errors[key])")
        end
        println(io, "final_terminal_errors:")
        for key in ("U_mps", "V_mps", "W_mps", "X_m", "Y_m", "Z_m", "P_degps", "Q_degps", "R_degps", "phi_deg", "theta_deg", "psi_deg")
            println(io, "  $(key) = $(result.terminal_errors[key])")
        end
        println(io, "assumption_1 = The paper's complete aerodynamic matrices, neural basis placement and exact observer constants are not recoverable from the OCR markdown; this implementation preserves the architecture using the GenHel measured-output interface.")
        println(io, "assumption_2 = ISPA is implemented as bounded safe-reference filtering over the current SHMPC output constraints and deck upper-plane inequality.")
        println(io, "assumption_3 = Input saturation uses differentiable tanh saturation for learning/compensation and an explicit final hard clamp to the simulator's theta and rate limits.")
        println(io, "assumption_4 = Actor-critic is deliberately low-dimensional and leakage-bounded for online stability in deterministic A-E evaluation.")
    end
    return path
end

function main_new_method(args::Vector{String})
    modified_args, method_overrides = new_method_split_args(args)
    method_cfg, variant = new_method_config_from_overrides(method_overrides)
    for mod_cfg in modified_cases_from_args(modified_args)
        println("running_new_method_case=$(mod_cfg.case_name) variant=$(variant.name) blocks=$(mod_cfg.block_count) touchdown_steps=$(mod_cfg.touchdown_steps)")
        result = run_new_method_case(mod_cfg, method_cfg, variant)
        csv_path = write_new_method_case_csv(result)
        meta_path = write_new_method_metadata(result)
        println("case=$(mod_cfg.case_name) variant=$(variant.name) csv=$(csv_path)")
        println("case=$(mod_cfg.case_name) variant=$(variant.name) metadata=$(meta_path)")
        println("case=$(mod_cfg.case_name) variant=$(variant.name) final_reason=$(result.failed_reason)")
        println("case=$(mod_cfg.case_name) variant=$(variant.name) feasible_fraction=$(result.feasible_fraction)")
        println("case=$(mod_cfg.case_name) variant=$(variant.name) min_deck_margin_m=$(result.min_deck_margin_m)")
        println("case=$(mod_cfg.case_name) variant=$(variant.name) input_saturation_ratio=$(result.input_saturation_ratio_hist[result.final_index])")
        println("case=$(mod_cfg.case_name) variant=$(variant.name) terminal_X_m=$(result.terminal_errors["X_m"])")
        println("case=$(mod_cfg.case_name) variant=$(variant.name) terminal_Y_m=$(result.terminal_errors["Y_m"])")
        println("case=$(mod_cfg.case_name) variant=$(variant.name) terminal_Z_m=$(result.terminal_errors["Z_m"])")
    end
end

if lowercase(basename(PROGRAM_FILE)) == lowercase(basename(@__FILE__))
    main_new_method(ARGS)
end
