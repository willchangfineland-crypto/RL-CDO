if pwd() != @__DIR__
    cd(@__DIR__)
end

using LinearAlgebra
using SparseArrays
using ControlSystems
using MAT
using Interpolations
using ApproxFun
using Printf
using JLD
using Statistics

include("control_mixing.jl")
include("table_lookup.jl")
include("stabSched.jl")
include("atan2.jl")
include("eqnmot.jl")
include("interpp1.jl")
include("linearize.jl")
include("interpp2.jl")
include("wrapper.jl")
include("trimmer.jl")
include("ground_effect.jl")
include("GenHel.jl")
include("rk4.jl")
include("simulate.jl")
include("H60_constants.jl")
include("trim_init_helpers.jl")
include("ship_deck_motion.jl")
include("shmpc_core.jl")
include("shmpc_forecast_tube.jl")
include("shmpc_adapter.jl")

const CASEAB_FT2M = 0.3048
const CASEAB_M2FT = 1.0 / CASEAB_FT2M
const CASEAB_OUTPUT_DIR = joinpath(@__DIR__, "outputs", "shmpc_case_ab")

Base.@kwdef mutable struct CaseABConfig
    case_name::String
    constrained::Bool
    dt_s::Float64 = 0.05
    horizon_steps::Int = 90
    target_vx_ms::Float64 = 2.48
    initial_x_offset_m::Float64 = 3.0
    initial_y_offset_m::Float64 = 4.0
    initial_z_m::Float64 = -10.0
    touchdown_plane_offset_m::Float64 = 0.90
    initial_clearance_m::Float64 = 0.0
    terminal_clearance_m::Float64 = 0.0
    input_limits_deg::Vector{Float64} = [10.3, 10.3, 20.1, 28.6]
    numerical_guard_factor::Float64 = 0.0
    input_full_range_time_s::Float64 = 0.25
    stage_z_weight::Float64 = 100.0
    stage_psi_weight::Float64 = 1.0e-3
    terminal_weight::Float64 = 1.0e4
    input_weight::Float64 = 0.05
    delta_weight::Float64 = 6.0
    solver_verbose::Bool = false
    solver_max_iter::Int = 400
    solver_regularization::Float64 = 1.0e-8
    solver_warm_start::Bool = true
    soft_deck_constraint::Bool = false
    deck_slack_quad_weight::Float64 = 1.0e5
    deck_slack_linear_weight::Float64 = 5.0e2
    trim_cache_tag::String = "_shmpc_caseab_trim"
    linearization_cache_tag::String = "_shmpc_caseab_lin"
    output_dir::String = CASEAB_OUTPUT_DIR
end

Base.@kwdef mutable struct CaseABModel
    x_trim::Vector{Float64}
    u_trim_pct::Vector{Float64}
    theta_trim_deg::Vector{Float64}
    trim_xdot::Vector{Float64}
    pct_to_theta_deg::Matrix{Float64}
    theta_bias_deg::Vector{Float64}
    theta_to_pct::Matrix{Float64}
    Ad_aug::Matrix{Float64}
    Bd_aug::Matrix{Float64}
    Cd_aug::Matrix{Float64}
    y_trim_abs::Vector{Float64}
    problem::SHMPCProblem
    cache::SHMPCCache
end

function default_case_config(case_name::AbstractString)
    key = lowercase(String(case_name))
    if key == "a"
        return CaseABConfig(case_name="A", constrained=false, numerical_guard_factor=1.5)
    elseif key == "b"
        return CaseABConfig(case_name="B", constrained=true)
    end
    error("Unknown case name $(case_name). Use A or B.")
end

function parse_args(args::Vector{String})
    case_names = ["A", "B"]
    base_cfg = Dict{String, Any}(
        "dt_s" => 0.05,
        "horizon_steps" => 90,
        "target_vx_ms" => 2.48,
        "terminal_weight" => 1.0e4,
        "stage_z_weight" => 100.0,
        "stage_psi_weight" => 1.0e-3,
        "input_weight" => 0.05,
        "delta_weight" => 6.0,
        "solver_max_iter" => 400,
        "solver_regularization" => 1.0e-8,
        "solver_warm_start" => true,
        "soft_deck_constraint" => false,
        "output_dir" => CASEAB_OUTPUT_DIR,
    )
    for arg in args
        if arg == "--soft-deck"
            base_cfg["soft_deck_constraint"] = true
            continue
        elseif arg == "--no-warm-start"
            base_cfg["solver_warm_start"] = false
            continue
        elseif arg == "--paper-grid"
            base_cfg["dt_s"] = 1.0 / 120.0
            base_cfg["horizon_steps"] = 350
            base_cfg["terminal_weight"] = 1.0e5
            base_cfg["input_weight"] = 0.0
            base_cfg["delta_weight"] = 1.0
            continue
        end
        startswith(arg, "--") || error("Unknown argument format: $(arg)")
        parts = split(arg[3:end], "="; limit=2)
        length(parts) == 2 || error("Expected --key=value, got $(arg)")
        key, value = parts
        if key == "case"
            key_lower = lowercase(value)
            if key_lower == "both"
                case_names = ["A", "B"]
            elseif key_lower == "a"
                case_names = ["A"]
            elseif key_lower == "b"
                case_names = ["B"]
            else
                error("Unknown case $(value). Use A, B, or both.")
            end
        elseif key == "dt"
            base_cfg["dt_s"] = parse(Float64, value)
        elseif key == "horizon-steps"
            base_cfg["horizon_steps"] = parse(Int, value)
        elseif key == "target-vx-ms"
            base_cfg["target_vx_ms"] = parse(Float64, value)
        elseif key == "terminal-weight"
            base_cfg["terminal_weight"] = parse(Float64, value)
        elseif key == "stage-z-weight"
            base_cfg["stage_z_weight"] = parse(Float64, value)
        elseif key == "stage-psi-weight"
            base_cfg["stage_psi_weight"] = parse(Float64, value)
        elseif key == "input-weight"
            base_cfg["input_weight"] = parse(Float64, value)
        elseif key == "delta-weight"
            base_cfg["delta_weight"] = parse(Float64, value)
        elseif key == "solver-max-iter"
            base_cfg["solver_max_iter"] = parse(Int, value)
        elseif key == "solver-regularization"
            base_cfg["solver_regularization"] = parse(Float64, value)
        elseif key == "output-dir"
            base_cfg["output_dir"] = abspath(value)
        else
            error("Unknown argument: --$(key)")
        end
    end

    cfgs = CaseABConfig[]
    for case_name in case_names
        cfg = default_case_config(case_name)
        cfg.dt_s = float(base_cfg["dt_s"])
        cfg.horizon_steps = Int(base_cfg["horizon_steps"])
        cfg.target_vx_ms = float(base_cfg["target_vx_ms"])
        cfg.terminal_weight = float(base_cfg["terminal_weight"])
        cfg.stage_z_weight = float(base_cfg["stage_z_weight"])
        cfg.stage_psi_weight = float(base_cfg["stage_psi_weight"])
        cfg.input_weight = float(base_cfg["input_weight"])
        cfg.delta_weight = float(base_cfg["delta_weight"])
        cfg.solver_max_iter = Int(base_cfg["solver_max_iter"])
        cfg.solver_regularization = float(base_cfg["solver_regularization"])
        cfg.solver_warm_start = Bool(base_cfg["solver_warm_start"])
        cfg.soft_deck_constraint = Bool(base_cfg["soft_deck_constraint"])
        cfg.output_dir = String(base_cfg["output_dir"])
        push!(cfgs, cfg)
    end
    return cfgs
end

function pct_to_theta_affine_map()
    bias = collect(float.(control_mixing(zeros(4))))
    mat = zeros(4, 4)
    for j in 1:4
        e = zeros(4)
        e[j] = 1.0
        mat[:, j] .= collect(float.(control_mixing(e))) .- bias
    end
    det(mat) == 0.0 && error("control_mixing affine map is singular")
    return mat, bias
end

theta_from_pct(u_pct::AbstractVector{<:Real}, mat::AbstractMatrix{<:Real}, bias::AbstractVector{<:Real}) =
    collect(float.(mat * collect(float.(u_pct)) .+ collect(float.(bias))))

function pct_from_theta(theta_deg::AbstractVector{<:Real}, inv_mat::AbstractMatrix{<:Real}, bias::AbstractVector{<:Real})
    return collect(float.(inv_mat * (collect(float.(theta_deg)) .- collect(float.(bias)))))
end

function case_ab_weights(cfg::CaseABConfig)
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

function case_ab_solver_config(cfg::CaseABConfig)
    return SHMPCSolverConfig(
        verbose=cfg.solver_verbose,
        max_iter=cfg.solver_max_iter,
        regularization=cfg.solver_regularization,
        warm_start=cfg.solver_warm_start,
    )
end

function build_case_model(cfg::CaseABConfig)
    target_vx_ft = cfg.target_vx_ms * CASEAB_M2FT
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
    nu = size(Bd_pct, 2)
    Bd_theta = Bd_pct * theta_to_pct
    x_nom_next = collect(float.(x_trim .+ trim_xdot .* cfg.dt_s))
    c_theta = x_nom_next .- Ad_pct * collect(float.(x_trim)) .- Bd_theta * theta_trim_deg

    Ad_aug = Matrix{Float64}(I, nx + 1, nx + 1)
    Ad_aug[1:nx, 1:nx] .= Ad_pct
    Ad_aug[1:nx, nx + 1] .= c_theta
    Bd_aug = zeros(nx + 1, nu)
    Bd_aug[1:nx, :] .= Bd_theta
    Cd_aug = zeros(12, nx + 1)
    Cd_aug[:, 1:nx] .= shmpc_output_matrix_si(nx)
    y_trim_abs = shmpc_output_from_state_si(x_trim)

    problem = SHMPCProblem(
        Ad=Ad_aug,
        Bd=Bd_aug,
        Cd=Cd_aug,
        weights=case_ab_weights(cfg),
        max_horizon_steps=cfg.horizon_steps,
        solver=case_ab_solver_config(cfg),
    )
    cache = SHMPCCache(problem)
    return CaseABModel(
        x_trim=collect(float.(x_trim)),
        u_trim_pct=collect(float.(u_trim_pct)),
        theta_trim_deg=theta_trim_deg,
        trim_xdot=collect(float.(trim_xdot)),
        pct_to_theta_deg=Matrix(float.(pct_to_theta_deg)),
        theta_bias_deg=collect(float.(theta_bias_deg)),
        theta_to_pct=Matrix(float.(theta_to_pct)),
        Ad_aug=Ad_aug,
        Bd_aug=Bd_aug,
        Cd_aug=Cd_aug,
        y_trim_abs=y_trim_abs,
        problem=problem,
        cache=cache,
    )
end

function target_output_abs_si(cfg::CaseABConfig, t_query::Real)
    t = float(t_query)
    ship = ShipDeckMotion.ship_motion_state(t)
    phi = ship.phi_s_rad
    theta = ship.theta_s_rad
    psi = 0.0
    phi_dot = ship.phi_s_dot_radps
    theta_dot = ship.theta_s_dot_radps
    psi_dot = 0.0
    x_target_m = cfg.target_vx_ms * (t - cfg.horizon_steps * cfg.dt_s)
    y_target_m = ship.y_p_m
    z_target_m = -ship.h_p_m
    v_ned = [cfg.target_vx_ms, ship.y_p_dot_mps, -ship.h_p_dot_mps]
    v_body = shmpc_body_vel_from_inertial(v_ned, phi, theta, psi)
    pqr = shmpc_body_rates_from_euler_rates(phi, theta, phi_dot, theta_dot, psi_dot)
    return [
        v_body[1],
        v_body[2],
        v_body[3],
        x_target_m,
        y_target_m,
        z_target_m,
        pqr[1],
        pqr[2],
        pqr[3],
        phi,
        theta,
        psi,
    ]
end

function touchdown_reference_abs_si(cfg::CaseABConfig, t_query::Real)
    y = target_output_abs_si(cfg, t_query)
    y[6] -= cfg.touchdown_plane_offset_m
    return y
end

function clearance_schedule_m(cfg::CaseABConfig, local_step::Integer, horizon_steps::Integer)
    H = max(Int(horizon_steps), 1)
    alpha = clamp(float(local_step) / float(H), 0.0, 1.0)
    return (1.0 - alpha) * cfg.initial_clearance_m + alpha * cfg.terminal_clearance_m
end

function deck_upper_bound_abs_z_m(cfg::CaseABConfig, t_query::Real, local_step::Integer, horizon_steps::Integer)
    raw = target_output_abs_si(cfg, t_query)
    plane_z = raw[6] - cfg.touchdown_plane_offset_m
    return plane_z - clearance_schedule_m(cfg, local_step, horizon_steps)
end

function stage_reference_abs_matrix(cfg::CaseABConfig, y_now_abs::AbstractVector{<:Real}, t_now::Real, horizon_steps::Integer)
    H = Int(horizon_steps)
    t_touchdown = cfg.horizon_steps * cfg.dt_s
    y_terminal_abs = touchdown_reference_abs_si(cfg, t_touchdown)
    y_ref = repeat(reshape(y_terminal_abs, :, 1), 1, H)
    y_now = collect(float.(y_now_abs))
    for k in 1:H
        alpha = clamp(float(k) / float(H), 0.0, 1.0)
        y_ref[6, k] = (1.0 - alpha) * y_now[6] + alpha * y_terminal_abs[6]
        y_ref[12, k] = (1.0 - alpha) * y_now[12] + alpha * y_terminal_abs[12]
    end
    return y_ref
end

function case_bounds(cfg::CaseABConfig, horizon_steps::Integer, t_now::Real)
    H = Int(horizon_steps)
    if !cfg.constrained
        u_min = fill(-Inf, 4)
        u_max = fill(Inf, 4)
        if cfg.numerical_guard_factor > 0.0
            guard = collect(float.(cfg.input_limits_deg .* cfg.numerical_guard_factor))
            u_min .= -guard
            u_max .= guard
        end
        return shmpc_uniform_bounds(
            u_min,
            u_max,
            fill(-Inf, 4),
            fill(Inf, 4),
            fill(-Inf, 12),
            fill(Inf, 12),
            H,
        )
    end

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

function initial_state_abs(cfg::CaseABConfig, model::CaseABModel)
    x0 = copy(model.x_trim)
    target0 = target_output_abs_si(cfg, 0.0)
    x0[10] = (target0[4] + cfg.initial_x_offset_m) * CASEAB_M2FT
    x0[11] = (target0[5] + cfg.initial_y_offset_m) * CASEAB_M2FT
    x0[12] = cfg.initial_z_m * CASEAB_M2FT
    return x0
end

function rotor_modal_angles_deg(x_state::AbstractVector{<:Real})
    x = collect(float.(x_state))
    return (
        beta0=x[13] * R2D,
        betad=x[14] * R2D,
        betac=x[15] * R2D,
        betas=x[16] * R2D,
        zeta0=x[21] * R2D,
        zetad=x[22] * R2D,
        zetac=x[23] * R2D,
        zetas=x[24] * R2D,
    )
end

function terminal_error_map(final_output_abs::AbstractVector{<:Real}, target_output_abs::AbstractVector{<:Real})
    delta = collect(float.(final_output_abs)) .- collect(float.(target_output_abs))
    return Dict(
        "U_mps" => delta[1],
        "V_mps" => delta[2],
        "W_mps" => delta[3],
        "X_m" => delta[4],
        "Y_m" => delta[5],
        "Z_m" => delta[6],
        "P_degps" => delta[7] * R2D,
        "Q_degps" => delta[8] * R2D,
        "R_degps" => delta[9] * R2D,
        "phi_deg" => delta[10] * R2D,
        "theta_deg" => delta[11] * R2D,
        "psi_deg" => delta[12] * R2D,
    )
end

function run_case(cfg::CaseABConfig)
    mkpath(cfg.output_dir)
    model = build_case_model(cfg)

    global CETI_INPUT_FN = t -> zeros(4)
    global GE_ENABLED = false
    global GE_GROUND_Z_NED = 0.0
    global GE_MIN_H_OVER_R = 0.5
    global GE_MIN_SCALE = 0.2

    N = cfg.horizon_steps
    times = collect(0.0:cfg.dt_s:(N * cfg.dt_s))
    nx = length(model.x_trim)
    state_hist = zeros(nx, N + 1)
    target_hist = zeros(12, N + 1)
    plane_hist = zeros(N + 1)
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
    last_theta_cmd_deg = copy(model.theta_trim_deg)
    last_u_pct = copy(model.u_trim_pct)
    last_result = nothing
    failed_reason = "time_limit"

    state_hist[:, 1] .= x_abs
    target_hist[:, 1] .= target_output_abs_si(cfg, 0.0)
    plane_hist[1] = deck_upper_bound_abs_z_m(cfg, 0.0, 1, max(N, 1))
    theta_cmd_hist[:, 1] .= last_theta_cmd_deg
    u_pct_hist[:, 1] .= last_u_pct
    solver_status[1] = "initial"
    solver_feasible[1] = true

    fdyn = (dx, x, u, t) -> vec(GenHel!(dx, x, u, t))
    for k in 1:N
        t_now = times[k]
        H = max(1, N - k + 1)
        y_now_abs = shmpc_output_from_state_si(x_abs)
        y_ref = stage_reference_abs_matrix(cfg, y_now_abs, t_now, H)
        ref = SHMPCReference(
            y_ref=Matrix(float.(y_ref)),
            u_ref=repeat(reshape(model.theta_trim_deg, :, 1), 1, H),
        )
        bounds = case_bounds(cfg, H, t_now)
        x_aug = [collect(float.(x_abs)); 1.0]
        result = shmpc_solve!(model.cache, x_aug, theta_prev_deg, ref, bounds)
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
        plane_hist[k] = cfg.constrained ? deck_upper_bound_abs_z_m(cfg, t_now, 1, H) : NaN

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
            plane_hist[k + 1] = cfg.constrained ? deck_upper_bound_abs_z_m(cfg, times[k + 1], H, H) : NaN
            theta_cmd_hist[:, k + 1] .= theta_cmd_deg
            u_pct_hist[:, k + 1] .= u_pct
            solver_status[k + 1] = "aborted_non_finite"
            solver_feasible[k + 1] = false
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
        plane_hist[k + 1] = cfg.constrained ? deck_upper_bound_abs_z_m(cfg, times[k + 1], H, H) : NaN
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

    return (
        cfg=cfg,
        model=model,
        time_s=times,
        state_hist=state_hist,
        target_hist=target_hist,
        deck_plane_upper_z_m=plane_hist,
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
    )
end

function write_case_csv(result)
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
            "solver_status", "solver_feasible", "solver_objective", "solver_time_s", "solver_violation",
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
            ]
            num_txt = join(map(v -> @sprintf("%.9f", float(v)), row_num), ",")
            str_txt = join([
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

function write_case_metadata(result)
    cfg = result.cfg
    case_key = lowercase(cfg.case_name)
    path = joinpath(cfg.output_dir, "case_$(case_key)_metadata.txt")
    mkpath(dirname(path))
    open(path, "w") do io
        theta_trim_txt = join([@sprintf("%.6f", x) for x in result.model.theta_trim_deg], ", ")
        u_trim_txt = join([@sprintf("%.6f", x) for x in result.model.u_trim_pct], ", ")
        println(io, "SHMPC Case $(cfg.case_name) reproduction")
        println(io, "dt_s = $(cfg.dt_s)")
        println(io, "horizon_steps = $(cfg.horizon_steps)")
        println(io, "maneuver_time_s = $(cfg.dt_s * cfg.horizon_steps)")
        println(io, "target_vx_ms = $(cfg.target_vx_ms)")
        println(io, "constrained = $(cfg.constrained)")
        println(io, "stage_z_weight = $(cfg.stage_z_weight)")
        println(io, "stage_psi_weight = $(cfg.stage_psi_weight)")
        println(io, "terminal_weight = $(cfg.terminal_weight)")
        println(io, "input_weight = $(cfg.input_weight)")
        println(io, "delta_weight = $(cfg.delta_weight)")
        println(io, "touchdown_plane_offset_m = $(cfg.touchdown_plane_offset_m)")
        println(io, "initial_clearance_m = $(cfg.initial_clearance_m)")
        println(io, "terminal_clearance_m = $(cfg.terminal_clearance_m)")
        println(io, "soft_deck_constraint = $(cfg.soft_deck_constraint)")
        println(io, "solver_max_iter = $(cfg.solver_max_iter)")
        println(io, "solver_regularization = $(cfg.solver_regularization)")
        println(io, "failed_reason = $(result.failed_reason)")
        println(io, "theta_trim_deg = $(theta_trim_txt)")
        println(io, "u_trim_pct = $(u_trim_txt)")
        println(io, "terminal_errors:")
        for key in ("U_mps", "V_mps", "W_mps", "X_m", "Y_m", "Z_m", "P_degps", "Q_degps", "R_degps", "phi_deg", "theta_deg", "psi_deg")
            println(io, "  $(key) = $(result.terminal_errors[key])")
        end
        println(io, "assumption_1 = The SCONE dataset and EI-based touchdown-point extraction from the paper are unavailable in this repository.")
        println(io, "assumption_2 = The current reproduction uses ship_deck_motion.jl for deck heave, roll, and pitch while preserving the paper's SHMPC structure.")
        println(io, "assumption_3 = The SHMPC decision vector is expressed in actual mixed helicopter control coordinates [theta_c, theta_s, theta_0, theta_T] in degrees.")
        println(io, "assumption_4 = The prediction model is built from the current GenHel trim and linearization, then augmented with a constant affine term to preserve steady forward-flight drift.")
        println(io, "assumption_5 = Case B deck-avoidance is enforced against a touchdown plane located cg_to_touchdown_plane_m above the deck surface, consistent with the current project assumption.")
        if cfg.numerical_guard_factor > 0.0
            println(io, "assumption_6 = Case A uses a loose numerical control guard at $(cfg.numerical_guard_factor)x the paper limits to keep the nonlinear GenHel plant inside valid aerodynamic lookup regions.")
        end
    end
    return path
end

function main(args::Vector{String})
    cfgs = parse_args(args)
    csv_paths = String[]
    meta_paths = String[]
    for cfg in cfgs
        println("running_case=$(cfg.case_name) dt=$(cfg.dt_s) horizon=$(cfg.horizon_steps) constrained=$(cfg.constrained)")
        result = run_case(cfg)
        csv_path = write_case_csv(result)
        meta_path = write_case_metadata(result)
        push!(csv_paths, csv_path)
        push!(meta_paths, meta_path)
        println("case=$(cfg.case_name) csv=$(csv_path)")
        println("case=$(cfg.case_name) metadata=$(meta_path)")
        println("case=$(cfg.case_name) final_reason=$(result.failed_reason)")
        println("case=$(cfg.case_name) terminal_X_m=$(result.terminal_errors["X_m"])")
        println("case=$(cfg.case_name) terminal_Y_m=$(result.terminal_errors["Y_m"])")
        println("case=$(cfg.case_name) terminal_Z_m=$(result.terminal_errors["Z_m"])")
    end
end

if lowercase(basename(PROGRAM_FILE)) == lowercase(basename(@__FILE__))
    main(ARGS)
end
