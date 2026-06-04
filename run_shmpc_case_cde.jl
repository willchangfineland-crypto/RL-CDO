if pwd() != @__DIR__
    cd(@__DIR__)
end

using LinearAlgebra
using Printf

include("run_shmpc_case_ab.jl")
include("CETI.jl")

using .CETI

const CASECDE_OUTPUT_DIR = joinpath(@__DIR__, "outputs", "shmpc_case_cde")

Base.@kwdef mutable struct CDEConfig
    case_name::String
    constrained::Bool = true
    dt_s::Float64 = 0.05
    horizon_steps::Int = 75
    target_vx_ms::Float64 = 2.48
    initial_x_offset_m::Float64 = 3.0
    initial_y_offset_m::Float64 = 4.0
    initial_z_m::Float64 = -10.0
    touchdown_plane_offset_m::Float64 = 0.90
    initial_clearance_m::Float64 = 0.0
    terminal_clearance_m::Float64 = 0.0
    input_limits_deg::Vector{Float64} = [10.3, 10.3, 20.1, 28.6]
    input_full_range_time_s::Float64 = 0.25
    stage_z_weight::Float64 = 100.0
    stage_psi_weight::Float64 = 1.0e-3
    terminal_weight::Float64 = 1.0e4
    input_weight::Float64 = 0.05
    delta_weight::Float64 = 6.0
    prediction_speed_scale::Float64 = 1.0
    deck_motion_scale::Float64 = 1.0
    enable_ceti::Bool = true
    ceti_sigma_w_ms::Float64 = 3.0
    ceti_u_inf_ms::Float64 = 15.0
    ceti_seed::Int = 1
    solver_max_iter::Int = 400
    solver_regularization::Float64 = 1.0e-8
    solver_warm_start::Bool = true
    soft_deck_constraint::Bool = false
    deck_slack_quad_weight::Float64 = 1.0e5
    deck_slack_linear_weight::Float64 = 5.0e2
    trim_cache_tag::String = "_shmpc_cde_trim"
    linearization_cache_tag::String = "_shmpc_cde_lin"
    output_dir::String = CASECDE_OUTPUT_DIR
end

Base.@kwdef mutable struct CDEModel
    x_trim::Vector{Float64}
    u_trim_pct::Vector{Float64}
    theta_trim_deg::Vector{Float64}
    trim_xdot::Vector{Float64}
    theta_bias_deg::Vector{Float64}
    theta_to_pct::Matrix{Float64}
    problem::SHMPCProblem
    cache::SHMPCCache
end

function default_cde_config(case_name::AbstractString)
    key = lowercase(String(case_name))
    if key == "c"
        return CDEConfig(
            case_name="C",
            horizon_steps=75,
            ceti_sigma_w_ms=1.0,
            trim_cache_tag="_shmpc_casec_trim",
            linearization_cache_tag="_shmpc_casec_lin",
        )
    elseif key == "d"
        return CDEConfig(
            case_name="D",
            horizon_steps=75,
            prediction_speed_scale=1.12,
            ceti_sigma_w_ms=1.0,
            trim_cache_tag="_shmpc_cased_trim",
            linearization_cache_tag="_shmpc_cased_lin",
        )
    elseif key == "e"
        return CDEConfig(
            case_name="E",
            horizon_steps=75,
            target_vx_ms=15.43,
            deck_motion_scale=1.0,
            ceti_sigma_w_ms=0.5,
            terminal_weight=5.0e4,
            input_weight=0.0,
            delta_weight=2.0,
            terminal_clearance_m=0.05,
            input_full_range_time_s=0.15,
            trim_cache_tag="_shmpc_casee_trim",
            linearization_cache_tag="_shmpc_casee_lin",
        )
    end
    error("Unknown case $(case_name). Use C, D, E, or all.")
end

function parse_cde_args(args::Vector{String})
    case_names = ["C", "D", "E"]
    overrides = Dict{String, Any}()
    for arg in args
        if arg == "--soft-deck"
            overrides["soft_deck_constraint"] = true
            continue
        elseif arg == "--no-warm-start"
            overrides["solver_warm_start"] = false
            continue
        elseif arg == "--paper-grid"
            overrides["paper_grid"] = true
            continue
        end
        startswith(arg, "--") || error("Unknown argument format: $(arg)")
        parts = split(arg[3:end], "="; limit=2)
        length(parts) == 2 || error("Expected --key=value, got $(arg)")
        key, value = parts
        if key == "case"
            key_lower = lowercase(value)
            if key_lower == "all"
                case_names = ["C", "D", "E"]
            elseif key_lower in ("c", "d", "e")
                case_names = [uppercase(value)]
            else
                error("Unknown case $(value). Use C, D, E, or all.")
            end
        else
            overrides[key] = value
        end
    end

    cfgs = CDEConfig[]
    for case_name in case_names
        cfg = default_cde_config(case_name)
        get(overrides, "paper_grid", false) && begin
            cfg.dt_s = 1.0 / 120.0
            cfg.horizon_steps = case_name == "E" ? 550 : 450
            cfg.terminal_weight = 1.0e5
            cfg.input_weight = 0.0
            cfg.delta_weight = 1.0
            cfg.solver_warm_start = false
        end
        for (key, value) in overrides
            key in ("paper_grid",) && continue
            if key == "dt"
                cfg.dt_s = parse(Float64, value)
            elseif key == "horizon-steps"
                cfg.horizon_steps = parse(Int, value)
            elseif key == "target-vx-ms"
                cfg.target_vx_ms = parse(Float64, value)
            elseif key == "terminal-weight"
                cfg.terminal_weight = parse(Float64, value)
            elseif key == "input-weight"
                cfg.input_weight = parse(Float64, value)
            elseif key == "delta-weight"
                cfg.delta_weight = parse(Float64, value)
            elseif key == "stage-z-weight"
                cfg.stage_z_weight = parse(Float64, value)
            elseif key == "stage-psi-weight"
                cfg.stage_psi_weight = parse(Float64, value)
            elseif key == "deck-motion-scale"
                cfg.deck_motion_scale = parse(Float64, value)
            elseif key == "touchdown-plane-offset-m"
                cfg.touchdown_plane_offset_m = parse(Float64, value)
            elseif key == "initial-clearance-m"
                cfg.initial_clearance_m = parse(Float64, value)
            elseif key == "terminal-clearance-m"
                cfg.terminal_clearance_m = parse(Float64, value)
            elseif key == "input-full-range-time-s"
                cfg.input_full_range_time_s = parse(Float64, value)
            elseif key == "prediction-speed-scale"
                cfg.prediction_speed_scale = parse(Float64, value)
            elseif key == "ceti-sigma-w-ms"
                cfg.ceti_sigma_w_ms = parse(Float64, value)
            elseif key == "ceti-u-inf-ms"
                cfg.ceti_u_inf_ms = parse(Float64, value)
            elseif key == "ceti-seed"
                cfg.ceti_seed = parse(Int, value)
            elseif key == "output-dir"
                cfg.output_dir = abspath(value)
            elseif key == "solver-max-iter"
                cfg.solver_max_iter = parse(Int, value)
            elseif key == "solver-regularization"
                cfg.solver_regularization = parse(Float64, value)
            elseif key == "soft_deck_constraint"
                cfg.soft_deck_constraint = Bool(value)
            elseif key == "solver_warm_start"
                cfg.solver_warm_start = Bool(value)
            else
                error("Unknown argument: --$(key)")
            end
        end
        push!(cfgs, cfg)
    end
    return cfgs
end

function cde_weights(cfg::CDEConfig)
    q_stage = zeros(12)
    q_stage[6] = cfg.stage_z_weight
    q_stage[12] = cfg.stage_psi_weight
    return SHMPCWeights(
        q_stage_diag=q_stage,
        q_terminal_diag=fill(cfg.terminal_weight, 12),
        r_input_diag=fill(cfg.input_weight, 4),
        r_delta_diag=fill(cfg.delta_weight, 4),
    )
end

function cde_solver_config(cfg::CDEConfig)
    return SHMPCSolverConfig(
        verbose=false,
        max_iter=cfg.solver_max_iter,
        regularization=cfg.solver_regularization,
        warm_start=cfg.solver_warm_start,
    )
end

function scaled_ship_motion_state(scale::Real, t::Real)
    base = ShipDeckMotion.ship_motion_state(t)
    if isapprox(scale, 1.0; atol=1.0e-12, rtol=0.0)
        return base
    end

    h_s = scale * base.h_s_m
    h_s_dot = scale * base.h_s_dot_mps
    h_s_ddot = scale * base.h_s_ddot_mps2
    theta_s = scale * base.theta_s_rad
    theta_s_dot = scale * base.theta_s_dot_radps
    theta_s_ddot = scale * base.theta_s_ddot_radps2
    phi_s = scale * base.phi_s_rad
    phi_s_dot = scale * base.phi_s_dot_radps
    phi_s_ddot = scale * base.phi_s_ddot_radps2

    sphi = sin(phi_s)
    cphi = cos(phi_s)
    h_p = 57.11 * sin(theta_s) + 13.2 * sphi^2 + h_s
    h_p_dot = 57.11 * cos(theta_s) * theta_s_dot +
              26.4 * sphi * cphi * phi_s_dot +
              h_s_dot
    h_p_ddot = 57.11 * (-sin(theta_s) * theta_s_dot^2 + cos(theta_s) * theta_s_ddot) +
               26.4 * ((cphi^2 - sphi^2) * phi_s_dot^2 + sphi * cphi * phi_s_ddot) +
               h_s_ddot

    y_p = 6.6 * sin(phi_s)
    y_p_dot = 6.6 * cos(phi_s) * phi_s_dot
    y_p_ddot = 6.6 * (-sin(phi_s) * phi_s_dot^2 + cos(phi_s) * phi_s_ddot)

    return ShipDeckMotion.ShipMotionState(
        h_s, h_s_dot, h_s_ddot,
        theta_s, theta_s_dot, theta_s_ddot,
        phi_s, phi_s_dot, phi_s_ddot,
        h_p, h_p_dot, h_p_ddot,
        y_p, y_p_dot, y_p_ddot,
    )
end

function build_cde_model(cfg::CDEConfig)
    target_vx_ft = cfg.target_vx_ms * CASEAB_M2FT * cfg.prediction_speed_scale
    x_trim, u_trim_pct, trim_xdot = shmpc_load_or_trim(target_vx_ft; cache_tag=cfg.trim_cache_tag)

    vtrim_kts = target_vx_ft / 1.688
    vtrim_kts_str = @sprintf("%.2f", vtrim_kts)
    ab_path = joinpath(@__DIR__, "A_B_$(vtrim_kts_str)kts$(cfg.linearization_cache_tag).jld")
    if isfile(ab_path) && filesize(ab_path) > 0
        data = load(ab_path)
        A_pct = Matrix{Float64}(data["A"])
        B_pct = Matrix{Float64}(data["B"])
    else
        A_pct, B_pct = linearize(GenHel!, x_trim, u_trim_pct, trim_xdot, 0.0)
        save(ab_path, "A", A_pct, "B", B_pct)
    end

    Ad_pct, Bd_pct = shmpc_discretize_zoh(A_pct, B_pct, cfg.dt_s)
    pct_to_theta_deg, theta_bias_deg = pct_to_theta_affine_map()
    theta_to_pct = inv(pct_to_theta_deg)
    theta_trim_deg = theta_from_pct(u_trim_pct, pct_to_theta_deg, theta_bias_deg)

    nx = size(Ad_pct, 1)
    Bd_theta = Bd_pct * theta_to_pct
    x_nom_next = collect(float.(x_trim .+ trim_xdot .* cfg.dt_s))
    c_theta = x_nom_next .- Ad_pct * collect(float.(x_trim)) .- Bd_theta * theta_trim_deg

    Ad_aug = Matrix{Float64}(I, nx + 1, nx + 1)
    Ad_aug[1:nx, 1:nx] .= Ad_pct
    Ad_aug[1:nx, nx + 1] .= c_theta
    Bd_aug = zeros(nx + 1, 4)
    Bd_aug[1:nx, :] .= Bd_theta
    Cd_aug = zeros(12, nx + 1)
    Cd_aug[:, 1:nx] .= shmpc_output_matrix_si(nx)

    problem = SHMPCProblem(
        Ad=Ad_aug,
        Bd=Bd_aug,
        Cd=Cd_aug,
        weights=cde_weights(cfg),
        max_horizon_steps=cfg.horizon_steps,
        solver=cde_solver_config(cfg),
    )
    return CDEModel(
        x_trim=collect(float.(x_trim)),
        u_trim_pct=collect(float.(u_trim_pct)),
        theta_trim_deg=theta_trim_deg,
        trim_xdot=collect(float.(trim_xdot)),
        theta_bias_deg=collect(float.(theta_bias_deg)),
        theta_to_pct=Matrix(float.(theta_to_pct)),
        problem=problem,
        cache=SHMPCCache(problem),
    )
end

function target_output_abs_si(cfg::CDEConfig, t_query::Real)
    t = float(t_query)
    ship = scaled_ship_motion_state(cfg.deck_motion_scale, t)
    phi = ship.phi_s_rad
    theta = ship.theta_s_rad
    psi = 0.0
    x_target_m = cfg.target_vx_ms * (t - cfg.horizon_steps * cfg.dt_s)
    v_ned = [cfg.target_vx_ms, ship.y_p_dot_mps, -ship.h_p_dot_mps]
    v_body = shmpc_body_vel_from_inertial(v_ned, phi, theta, psi)
    pqr = shmpc_body_rates_from_euler_rates(
        phi,
        theta,
        ship.phi_s_dot_radps,
        ship.theta_s_dot_radps,
        0.0,
    )
    return [
        v_body[1], v_body[2], v_body[3],
        x_target_m, ship.y_p_m, -ship.h_p_m,
        pqr[1], pqr[2], pqr[3],
        phi, theta, psi,
    ]
end

function touchdown_reference_abs_si(cfg::CDEConfig, t_query::Real)
    y = target_output_abs_si(cfg, t_query)
    y[6] -= cfg.touchdown_plane_offset_m
    return y
end

function clearance_schedule_m(cfg::CDEConfig, local_step::Integer, horizon_steps::Integer)
    H = max(Int(horizon_steps), 1)
    alpha = clamp(float(local_step) / float(H), 0.0, 1.0)
    return (1.0 - alpha) * cfg.initial_clearance_m + alpha * cfg.terminal_clearance_m
end

function deck_upper_bound_abs_z_m(cfg::CDEConfig, t_query::Real, local_step::Integer, horizon_steps::Integer)
    raw = target_output_abs_si(cfg, t_query)
    plane_z = raw[6] - cfg.touchdown_plane_offset_m
    return plane_z - clearance_schedule_m(cfg, local_step, horizon_steps)
end

function stage_reference_abs_matrix(cfg::CDEConfig, y_now_abs::AbstractVector{<:Real}, t_now::Real, horizon_steps::Integer)
    H = Int(horizon_steps)
    y_terminal_abs = touchdown_reference_abs_si(cfg, cfg.horizon_steps * cfg.dt_s)
    y_ref = repeat(reshape(y_terminal_abs, :, 1), 1, H)
    y_now = collect(float.(y_now_abs))
    for k in 1:H
        alpha = clamp(float(k) / float(H), 0.0, 1.0)
        y_ref[6, k] = (1.0 - alpha) * y_now[6] + alpha * y_terminal_abs[6]
        y_ref[12, k] = (1.0 - alpha) * y_now[12] + alpha * y_terminal_abs[12]
    end
    return y_ref
end

function case_bounds(cfg::CDEConfig, horizon_steps::Integer, t_now::Real)
    H = Int(horizon_steps)
    u_max = collect(float.(cfg.input_limits_deg))
    u_min = -u_max
    du_step = (u_max .- u_min) .* (cfg.dt_s / max(cfg.input_full_range_time_s, 1.0e-6))
    y_min = fill(-Inf, 12)
    y_max = fill(Inf, 12)
    soften_y_max = falses(12)
    soften_y_max[6] = cfg.soft_deck_constraint
    bounds = shmpc_uniform_bounds(
        u_min,
        u_max,
        -du_step,
        du_step,
        y_min,
        y_max,
        H;
        soften_y_max=soften_y_max,
        slack_quad_weight=cfg.deck_slack_quad_weight,
        slack_linear_weight=cfg.deck_slack_linear_weight,
    )
    for k in 1:H
        bounds.y_max[6, k] = deck_upper_bound_abs_z_m(cfg, t_now + k * cfg.dt_s, k, H)
    end
    return bounds
end

function initial_state_abs(cfg::CDEConfig, model::CDEModel)
    x0 = copy(model.x_trim)
    target0 = target_output_abs_si(cfg, 0.0)
    x0[10] = (target0[4] + cfg.initial_x_offset_m) * CASEAB_M2FT
    x0[11] = (target0[5] + cfg.initial_y_offset_m) * CASEAB_M2FT
    x0[12] = cfg.initial_z_m * CASEAB_M2FT
    return x0
end

function build_ceti_pct_fn(cfg::CDEConfig, model::CDEModel)
    params = CETIParams(
        sigma_w=cfg.ceti_sigma_w_ms,
        U_inf=cfg.ceti_u_inf_ms,
        R_m=R * CASEAB_FT2M,
        R_t=RTR * CASEAB_FT2M,
        OMEGA_mr=OMEGA,
        OMEGA_tr=OmegaTR,
        wind_dir_deg=0.0,
    )
    _, time, u_theta, _ = build_ceti_input(
        params;
        dt=cfg.dt_s,
        Tsim=cfg.horizon_steps * cfg.dt_s,
        seed=cfg.ceti_seed,
        scale_white=true,
    )
    u_pct = similar(u_theta)
    for k in axes(u_theta, 2)
        # CETI is a plant-input disturbance increment. Convert delta-theta to
        # delta-stick percentage with the linear part only; do not subtract bias.
        u_pct[:, k] .= model.theta_to_pct * u_theta[:, k]
    end
    return make_ceti_input_fn(time, u_pct)
end

function run_cde_case(cfg::CDEConfig)
    mkpath(cfg.output_dir)
    model = build_cde_model(cfg)

    global CETI_INPUT_FN = cfg.enable_ceti ? build_ceti_pct_fn(cfg, model) : (t -> zeros(4))
    global EXTERNAL_WIND_NED_FN = (t, x) -> zeros(3)
    global GE_ENABLED = false
    global GE_GROUND_Z_NED = 0.0
    global GE_MIN_H_OVER_R = 0.5
    global GE_MIN_SCALE = 0.2

    N = cfg.horizon_steps
    times = collect(0.0:cfg.dt_s:(N * cfg.dt_s))
    nx = length(model.x_trim)
    state_hist = zeros(nx, N + 1)
    target_hist = zeros(12, N + 1)
    plane_hist = fill(NaN, N + 1)
    theta_cmd_hist = zeros(4, N + 1)
    u_pct_hist = zeros(4, N + 1)
    solver_status = fill("not_run", N + 1)
    solver_feasible = falses(N + 1)
    solver_obj = fill(NaN, N + 1)
    solver_time_s = fill(NaN, N + 1)
    solver_violation = fill(NaN, N + 1)

    x_abs = initial_state_abs(cfg, model)
    xdot = zeros(nx)
    xdot .= vec(GenHel!(zeros(nx), x_abs, model.u_trim_pct, 0.0))
    theta_prev_deg = copy(model.theta_trim_deg)
    failed_reason = "time_limit"
    last_result = nothing

    state_hist[:, 1] .= x_abs
    target_hist[:, 1] .= target_output_abs_si(cfg, 0.0)
    plane_hist[1] = deck_upper_bound_abs_z_m(cfg, 0.0, 1, max(N, 1))
    theta_cmd_hist[:, 1] .= model.theta_trim_deg
    u_pct_hist[:, 1] .= model.u_trim_pct
    solver_status[1] = "initial"
    solver_feasible[1] = true

    fdyn = (dx, x, u, t) -> vec(GenHel!(dx, x, u, t))
    for k in 1:N
        t_now = times[k]
        H = max(1, N - k + 1)
        y_now_abs = shmpc_output_from_state_si(x_abs)
        ref = SHMPCReference(
            y_ref=Matrix(float.(stage_reference_abs_matrix(cfg, y_now_abs, t_now, H))),
            u_ref=repeat(reshape(model.theta_trim_deg, :, 1), 1, H),
        )
        bounds = case_bounds(cfg, H, t_now)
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
        plane_hist[k] = deck_upper_bound_abs_z_m(cfg, t_now, 1, H)

        finp_step = _t -> u_pct
        local x_next
        local xdot_next
        try
            x_next, xdot_next = rk4(fdyn, finp_step, t_now, cfg.dt_s, xdot, x_abs, zeros(4))
        catch
            failed_reason = "integration_error"
            state_hist[:, k + 1] .= x_abs
            theta_cmd_hist[:, k + 1] .= theta_cmd_deg
            u_pct_hist[:, k + 1] .= u_pct
            solver_status[k + 1] = "aborted_integration_error"
            break
        end

        if any(!isfinite, x_next)
            failed_reason = "non_finite_state"
            state_hist[:, k + 1] .= x_abs
            theta_cmd_hist[:, k + 1] .= theta_cmd_deg
            u_pct_hist[:, k + 1] .= u_pct
            solver_status[k + 1] = "aborted_non_finite"
            break
        end

        x_abs .= x_next
        xdot .= xdot_next
        theta_prev_deg .= theta_cmd_deg
        last_result = result

        state_hist[:, k + 1] .= x_abs
        target_hist[:, k + 1] .= target_output_abs_si(cfg, times[k + 1])
        plane_hist[k + 1] = deck_upper_bound_abs_z_m(cfg, times[k + 1], H, H)
        theta_cmd_hist[:, k + 1] .= theta_cmd_deg
        u_pct_hist[:, k + 1] .= u_pct
        solver_status[k + 1] = result.termination_status
        solver_feasible[k + 1] = result.feasible
        solver_obj[k + 1] = result.objective_value
        solver_time_s[k + 1] = result.solve_time_s
        solver_violation[k + 1] = result.max_constraint_violation
    end

    final_output_abs = shmpc_output_from_state_si(state_hist[:, end])
    touchdown_target_abs = touchdown_reference_abs_si(cfg, N * cfg.dt_s)
    term_err = terminal_error_map(final_output_abs, touchdown_target_abs)
    deck_margin = plane_hist .- [shmpc_output_from_state_si(state_hist[:, i])[6] for i in eachindex(times)]
    finite_margin = deck_margin[isfinite.(deck_margin)]
    feasible_steps = count(solver_feasible[2:end])
    total_steps = max(length(solver_feasible) - 1, 1)

    return (
        cfg=cfg,
        model=model,
        time_s=times,
        state_hist=state_hist,
        target_hist=target_hist,
        deck_plane_upper_z_m=plane_hist,
        deck_margin_m=deck_margin,
        theta_cmd_hist=theta_cmd_hist,
        u_pct_hist=u_pct_hist,
        solver_status=solver_status,
        solver_feasible=solver_feasible,
        solver_obj=solver_obj,
        solver_time_s=solver_time_s,
        solver_violation=solver_violation,
        terminal_errors=term_err,
        failed_reason=failed_reason,
        final_result=last_result,
        feasible_steps=feasible_steps,
        total_steps=total_steps,
        feasible_fraction=feasible_steps / total_steps,
        min_deck_margin_m=isempty(finite_margin) ? NaN : minimum(finite_margin),
    )
end

function write_cde_metadata(result)
    cfg = result.cfg
    case_key = lowercase(cfg.case_name)
    path = joinpath(cfg.output_dir, "case_$(case_key)_metadata.txt")
    mkpath(dirname(path))
    open(path, "w") do io
        println(io, "SHMPC Case $(cfg.case_name) reproduction")
        println(io, "dt_s = $(cfg.dt_s)")
        println(io, "horizon_steps = $(cfg.horizon_steps)")
        println(io, "maneuver_time_s = $(cfg.dt_s * cfg.horizon_steps)")
        println(io, "target_vx_ms = $(cfg.target_vx_ms)")
        println(io, "prediction_speed_scale = $(cfg.prediction_speed_scale)")
        println(io, "deck_motion_scale = $(cfg.deck_motion_scale)")
        println(io, "touchdown_plane_offset_m = $(cfg.touchdown_plane_offset_m)")
        println(io, "initial_clearance_m = $(cfg.initial_clearance_m)")
        println(io, "terminal_clearance_m = $(cfg.terminal_clearance_m)")
        println(io, "enable_ceti = $(cfg.enable_ceti)")
        println(io, "ceti_sigma_w_ms = $(cfg.ceti_sigma_w_ms)")
        println(io, "ceti_u_inf_ms = $(cfg.ceti_u_inf_ms)")
        println(io, "ceti_seed = $(cfg.ceti_seed)")
        println(io, "stage_z_weight = $(cfg.stage_z_weight)")
        println(io, "stage_psi_weight = $(cfg.stage_psi_weight)")
        println(io, "terminal_weight = $(cfg.terminal_weight)")
        println(io, "input_weight = $(cfg.input_weight)")
        println(io, "delta_weight = $(cfg.delta_weight)")
        println(io, "input_full_range_time_s = $(cfg.input_full_range_time_s)")
        println(io, "soft_deck_constraint = $(cfg.soft_deck_constraint)")
        println(io, "failed_reason = $(result.failed_reason)")
        println(io, "feasible_steps = $(result.feasible_steps)")
        println(io, "total_steps = $(result.total_steps)")
        println(io, "feasible_fraction = $(result.feasible_fraction)")
        println(io, "min_deck_margin_m = $(result.min_deck_margin_m)")
        println(io, "terminal_errors:")
        for key in ("U_mps", "V_mps", "W_mps", "X_m", "Y_m", "Z_m", "P_degps", "Q_degps", "R_degps", "phi_deg", "theta_deg", "psi_deg")
            println(io, "  $(key) = $(result.terminal_errors[key])")
        end
        println(io, "assumption_1 = SCONE data and exact highest-EI touchdown extraction are unavailable here.")
        println(io, "assumption_2 = CETI is applied to the nonlinear plant only, not to the SHMPC predictor.")
        println(io, "assumption_3 = Case D mismatch uses prediction_speed_scale while the plant target speed is unchanged.")
        println(io, "assumption_4 = Case E uses target speed and deck_motion_scale as the closest available highest-EI surrogate.")
    end
    return path
end

function main_cde(args::Vector{String})
    for cfg in parse_cde_args(args)
        println("running_case=$(cfg.case_name) dt=$(cfg.dt_s) horizon=$(cfg.horizon_steps) speed=$(cfg.target_vx_ms) mismatch=$(cfg.prediction_speed_scale) ceti=$(cfg.enable_ceti)")
        result = run_cde_case(cfg)
        csv_path = write_case_csv(result)
        meta_path = write_cde_metadata(result)
        println("case=$(cfg.case_name) csv=$(csv_path)")
        println("case=$(cfg.case_name) metadata=$(meta_path)")
        println("case=$(cfg.case_name) final_reason=$(result.failed_reason)")
        println("case=$(cfg.case_name) feasible_fraction=$(result.feasible_fraction)")
        println("case=$(cfg.case_name) min_deck_margin_m=$(result.min_deck_margin_m)")
        println("case=$(cfg.case_name) terminal_X_m=$(result.terminal_errors["X_m"])")
        println("case=$(cfg.case_name) terminal_Y_m=$(result.terminal_errors["Y_m"])")
        println("case=$(cfg.case_name) terminal_Z_m=$(result.terminal_errors["Z_m"])")
    end
end

if lowercase(basename(PROGRAM_FILE)) == lowercase(basename(@__FILE__))
    main_cde(ARGS)
end
