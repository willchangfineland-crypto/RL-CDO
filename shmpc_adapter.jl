using LinearAlgebra
using ControlSystems
using JLD
using Printf

const SHMPC_FT2M = 0.3048
const SHMPC_M2FT = 1.0 / SHMPC_FT2M

const SHMPC_RIGID_BODY_OUTPUT_NAMES = (
    "U_mps",
    "V_mps",
    "W_mps",
    "X_m",
    "Y_m",
    "Z_m",
    "P_radps",
    "Q_radps",
    "R_radps",
    "phi_rad",
    "theta_rad",
    "psi_rad",
)

Base.@kwdef mutable struct SHMPCTouchdownPlaneConfig
    cg_to_touchdown_plane_m::Float64 = 0.90
    initial_clearance_m::Float64 = 0.25
    terminal_clearance_m::Float64 = 0.00
end

Base.@kwdef mutable struct SHMPCAdapterConfig
    name::String = "paper_like_shmpc"
    model_dt_s::Float64 = 0.02
    maneuver_horizon_steps::Int = 150
    min_horizon_steps::Int = 1
    target_vx_ms::Float64 = 0.0
    trim_cache_tag::String = "_shmpc"
    linearization_cache_tag::String = "_shmpc"
    reuse_cached_linearization::Bool = true
    prediction_speed_scale::Float64 = 1.0
    weights::SHMPCWeights = shmpc_paper_weights()
    solver::SHMPCSolverConfig = SHMPCSolverConfig()
    u_min::Vector{Float64} = [0.0, 0.0, 0.0, 0.0]
    u_max::Vector{Float64} = [100.0, 100.0, 100.0, 100.0]
    input_full_range_time_s::Float64 = 0.25
    touchdown_plane::SHMPCTouchdownPlaneConfig = SHMPCTouchdownPlaneConfig()
    enable_input_constraints::Bool = true
    enable_delta_constraints::Bool = true
    enable_output_constraints::Bool = true
    soft_deck_constraint::Bool = true
    deck_slack_quad_weight::Float64 = 1.0e5
    deck_slack_linear_weight::Float64 = 5.0e2
    forecast_tube::ForecastErrorTubeConfig = ForecastErrorTubeConfig()
end

Base.@kwdef mutable struct SHMPCModelBundle
    x_trim::Vector{Float64}
    u_trim::Vector{Float64}
    trim_xdot::Vector{Float64}
    A::Matrix{Float64}
    B::Matrix{Float64}
    Ad::Matrix{Float64}
    Bd::Matrix{Float64}
    Cd::Matrix{Float64}
    y_trim::Vector{Float64}
end

Base.@kwdef mutable struct SHMPCAdapterRuntime
    cfg::SHMPCAdapterConfig
    model::SHMPCModelBundle
    problem::SHMPCProblem
    cache::SHMPCCache
    mission_start_time_s::Float64 = 0.0
    current_step::Int = 0
    u_prev_abs::Vector{Float64} = copy(model.u_trim)
    trim_psi::Float64 = float(model.x_trim[9])
    ship_motion_state_fn::Any = t -> ShipDeckMotion.ship_motion_state(t)
    stage_reference_override_fn::Any = nothing
    terminal_reference_override_fn::Any = nothing
    deck_plane_override_fn::Any = nothing
    last_result::Union{Nothing, SHMPCSolveResult} = nothing
    last_reference::Union{Nothing, SHMPCReference} = nothing
    last_bounds::Union{Nothing, SHMPCBounds} = nothing
    last_output_now::Vector{Float64} = copy(model.y_trim)
    last_terminal_reference::Vector{Float64} = copy(model.y_trim)
    last_deck_upper_bound::Vector{Float64} = zeros(0)
    last_forecast_diagnostics::ForecastTubeDiagnostics = ForecastTubeDiagnostics()
    last_status::String = "uninitialized"
end

function shmpc_default_adapter_config(; kwargs...)
    return SHMPCAdapterConfig(; kwargs...)
end

function shmpc_paper_like_adapter_config(; dt_s=0.02, horizon_steps=150, kwargs...)
    return SHMPCAdapterConfig(
        name="paper_like_shmpc",
        model_dt_s=dt_s,
        maneuver_horizon_steps=horizon_steps,
        min_horizon_steps=1,
        weights=shmpc_paper_weights(),
        solver=SHMPCSolverConfig(verbose=false, max_iter=400, regularization=1.0e-8, warm_start=false);
        kwargs...,
    )
end

function shmpc_output_matrix_si(nx::Integer)
    C = zeros(12, nx)
    C[1, 1] = SHMPC_FT2M
    C[2, 2] = SHMPC_FT2M
    C[3, 3] = SHMPC_FT2M
    C[4, 10] = SHMPC_FT2M
    C[5, 11] = SHMPC_FT2M
    C[6, 12] = SHMPC_FT2M
    C[7, 4] = 1.0
    C[8, 5] = 1.0
    C[9, 6] = 1.0
    C[10, 7] = 1.0
    C[11, 8] = 1.0
    C[12, 9] = 1.0
    return C
end

function shmpc_output_from_state_si(x_state::AbstractVector{<:Real})
    x = collect(float.(x_state))
    return [
        x[1] * SHMPC_FT2M,
        x[2] * SHMPC_FT2M,
        x[3] * SHMPC_FT2M,
        x[10] * SHMPC_FT2M,
        x[11] * SHMPC_FT2M,
        x[12] * SHMPC_FT2M,
        x[4],
        x[5],
        x[6],
        x[7],
        x[8],
        x[9],
    ]
end

function shmpc_load_or_trim(target_vx_ft::Real; cache_tag::AbstractString="_shmpc")
    global VXTRIM = float(target_vx_ft)
    global VYTRIM = 0.0
    global VZTRIM = 0.0
    global PSIDTRIM = 0.0
    global PSITRIM = 0.0 * D2R
    global ALTTRIM = 10.0
    global XNTRIM = 0.0
    global YETRIM = 0.0

    trim_x0, trim_u0, trim_xdot0, trim_xdot_targ = build_trim_init_state()
    vtrim_kts = VXTRIM / 1.688
    vtrim_kts_str = @sprintf("%.2f", vtrim_kts)
    trim_save_file = joinpath(@__DIR__, "trim_$(vtrim_kts_str)kts_save$(cache_tag).jld")
    if isfile(trim_save_file) && filesize(trim_save_file) > 0
        trim_data = load(trim_save_file)
        return trim_data["x0_trim"], trim_data["u0_trim"], trim_xdot0
    end
    x_trim, u_trim = trimmer(GenHel!, trim_x0, trim_u0, trim_xdot_targ, 0.0)
    save(trim_save_file, "x0_trim", x_trim, "u0_trim", u_trim)
    return x_trim, u_trim, trim_xdot0
end

function shmpc_discretize_zoh(A::AbstractMatrix{<:Real}, B::AbstractMatrix{<:Real}, dt_s::Real)
    nx = size(A, 1)
    nu = size(B, 2)
    sys_c = ss(Matrix(float.(A)), Matrix(float.(B)), zeros(1, nx), zeros(1, nu))
    sys_d = c2d(sys_c, float(dt_s))
    return Matrix(sys_d.A), Matrix(sys_d.B)
end

function shmpc_linearize_genhel(cfg::SHMPCAdapterConfig)
    target_vx_ft = float(cfg.target_vx_ms) * SHMPC_M2FT * float(cfg.prediction_speed_scale)
    min_trim_vx_ft = 0.01 * 1.688
    if abs(target_vx_ft) < min_trim_vx_ft
        target_vx_ft = target_vx_ft < 0 ? -min_trim_vx_ft : min_trim_vx_ft
    end
    x_trim, u_trim, trim_xdot = shmpc_load_or_trim(target_vx_ft; cache_tag=cfg.trim_cache_tag)

    vtrim_kts = target_vx_ft / 1.688
    vtrim_kts_str = @sprintf("%.2f", vtrim_kts)
    ab_path = joinpath(@__DIR__, "A_B_$(vtrim_kts_str)kts$(cfg.linearization_cache_tag).jld")
    if cfg.reuse_cached_linearization && isfile(ab_path) && filesize(ab_path) > 0
        data = load(ab_path)
        A = data["A"]
        B = data["B"]
    else
        A, B = linearize(GenHel!, x_trim, u_trim, trim_xdot, 0.0)
        save(ab_path, "A", A, "B", B)
    end

    Ad, Bd = shmpc_discretize_zoh(A, B, cfg.model_dt_s)
    Cd = shmpc_output_matrix_si(size(A, 1))
    y_trim = shmpc_output_from_state_si(x_trim)
    return SHMPCModelBundle(
        x_trim=collect(float.(x_trim)),
        u_trim=collect(float.(u_trim)),
        trim_xdot=collect(float.(trim_xdot)),
        A=Matrix(float.(A)),
        B=Matrix(float.(B)),
        Ad=Ad,
        Bd=Bd,
        Cd=Cd,
        y_trim=y_trim,
    )
end

function shmpc_initialize_runtime(cfg::SHMPCAdapterConfig)
    model = shmpc_linearize_genhel(cfg)
    problem = SHMPCProblem(
        Ad=model.Ad,
        Bd=model.Bd,
        Cd=model.Cd,
        weights=cfg.weights,
        max_horizon_steps=cfg.maneuver_horizon_steps,
        solver=cfg.solver,
    )
    cache = SHMPCCache(problem)
    return SHMPCAdapterRuntime(
        cfg=cfg,
        model=model,
        problem=problem,
        cache=cache,
        u_prev_abs=copy(model.u_trim),
        trim_psi=float(model.x_trim[9]),
        last_output_now=copy(model.y_trim),
        last_terminal_reference=copy(model.y_trim),
    )
end

function shmpc_set_ship_motion_fn!(rt::SHMPCAdapterRuntime, fn::Function)
    rt.ship_motion_state_fn = fn
    return rt
end

function shmpc_set_reference_overrides!(
    rt::SHMPCAdapterRuntime;
    stage_reference_fn=nothing,
    terminal_reference_fn=nothing,
    deck_plane_fn=nothing,
)
    rt.stage_reference_override_fn = stage_reference_fn
    rt.terminal_reference_override_fn = terminal_reference_fn
    rt.deck_plane_override_fn = deck_plane_fn
    return rt
end

function shmpc_reset_runtime!(rt::SHMPCAdapterRuntime; start_time_s::Real=0.0, u_init=nothing)
    rt.mission_start_time_s = float(start_time_s)
    rt.current_step = 0
    rt.u_prev_abs .= u_init === nothing ? rt.model.u_trim : collect(float.(u_init))
    rt.last_result = nothing
    rt.last_reference = nothing
    rt.last_bounds = nothing
    rt.last_output_now .= rt.model.y_trim
    rt.last_terminal_reference .= rt.model.y_trim
    rt.last_deck_upper_bound = zeros(0)
    rt.last_forecast_diagnostics = ForecastTubeDiagnostics()
    rt.last_status = "reset"
    return rt
end

function shmpc_ship_state(rt::SHMPCAdapterRuntime, t::Real)
    return rt.ship_motion_state_fn(float(t))
end

function shmpc_ship_attitude(state)
    phi = hasproperty(state, :phi_s_rad) ? float(getproperty(state, :phi_s_rad)) : 0.0
    theta = hasproperty(state, :theta_s_rad) ? float(getproperty(state, :theta_s_rad)) : 0.0
    psi = hasproperty(state, :psi_s_rad) ? float(getproperty(state, :psi_s_rad)) : 0.0
    phi_dot = hasproperty(state, :phi_s_dot_radps) ? float(getproperty(state, :phi_s_dot_radps)) : 0.0
    theta_dot = hasproperty(state, :theta_s_dot_radps) ? float(getproperty(state, :theta_s_dot_radps)) : 0.0
    psi_dot = hasproperty(state, :psi_s_dot_radps) ? float(getproperty(state, :psi_s_dot_radps)) : 0.0
    return (phi=phi, theta=theta, psi=psi, phi_dot=phi_dot, theta_dot=theta_dot, psi_dot=psi_dot)
end

function shmpc_body_vel_from_inertial(v_ned::AbstractVector{<:Real}, phi::Real, theta::Real, psi::Real)
    cphi = cos(float(phi))
    sphi = sin(float(phi))
    ctheta = cos(float(theta))
    stheta = sin(float(theta))
    cpsi = cos(float(psi))
    spsi = sin(float(psi))
    r_bn = [
        ctheta * cpsi  sphi * stheta * cpsi - cphi * spsi  cphi * stheta * cpsi + sphi * spsi;
        ctheta * spsi  sphi * stheta * spsi + cphi * cpsi  cphi * stheta * spsi - sphi * cpsi;
        -stheta        sphi * ctheta                         cphi * ctheta
    ]
    return vec(r_bn' * collect(float.(v_ned)))
end

function shmpc_body_rates_from_euler_rates(phi::Real, theta::Real, phi_dot::Real, theta_dot::Real, psi_dot::Real)
    p = float(phi_dot) - float(psi_dot) * sin(float(theta))
    q = float(theta_dot) * cos(float(phi)) + float(psi_dot) * sin(float(phi)) * cos(float(theta))
    r = -float(theta_dot) * sin(float(phi)) + float(psi_dot) * cos(float(phi)) * cos(float(theta))
    return [p, q, r]
end

function shmpc_raw_deck_reference_si(rt::SHMPCAdapterRuntime, t_query::Real)
    ship = shmpc_ship_state(rt, t_query)
    att = shmpc_ship_attitude(ship)
    x_ref_m = rt.model.x_trim[10] * SHMPC_FT2M
    y_ref_m = rt.model.x_trim[11] * SHMPC_FT2M + ship.y_p_m
    z_ref_m = rt.model.x_trim[12] * SHMPC_FT2M - ship.h_p_m
    v_ned = [0.0, ship.y_p_dot_mps, -ship.h_p_dot_mps]
    v_body = shmpc_body_vel_from_inertial(v_ned, att.phi, att.theta, rt.trim_psi + att.psi)
    pqr = shmpc_body_rates_from_euler_rates(att.phi, att.theta, att.phi_dot, att.theta_dot, att.psi_dot)

    return (
        output=[
            v_body[1],
            v_body[2],
            v_body[3],
            x_ref_m,
            y_ref_m,
            z_ref_m,
            pqr[1],
            pqr[2],
            pqr[3],
            att.phi,
            att.theta,
            rt.trim_psi + att.psi,
        ],
        raw_deck_z_m=z_ref_m,
    )
end

function shmpc_touchdown_reference_si(rt::SHMPCAdapterRuntime, t_touchdown::Real)
    if rt.terminal_reference_override_fn !== nothing
        return collect(float.(rt.terminal_reference_override_fn(float(t_touchdown), rt)))
    end
    raw = shmpc_raw_deck_reference_si(rt, t_touchdown)
    y_ref = copy(raw.output)
    y_ref[6] -= rt.cfg.touchdown_plane.cg_to_touchdown_plane_m
    return y_ref
end

function shmpc_clearance_schedule(rt::SHMPCAdapterRuntime, local_step::Integer, horizon_steps::Integer)
    H = max(Int(horizon_steps), 1)
    alpha = clamp(float(local_step) / float(H), 0.0, 1.0)
    cfg = rt.cfg.touchdown_plane
    return (1.0 - alpha) * cfg.initial_clearance_m + alpha * cfg.terminal_clearance_m
end

function shmpc_deck_upper_bound_z(rt::SHMPCAdapterRuntime, t_query::Real, local_step::Integer, horizon_steps::Integer)
    if rt.deck_plane_override_fn !== nothing
        return float(rt.deck_plane_override_fn(float(t_query), local_step, horizon_steps, rt))
    end
    raw = shmpc_raw_deck_reference_si(rt, t_query)
    plane_z = raw.raw_deck_z_m - rt.cfg.touchdown_plane.cg_to_touchdown_plane_m
    clearance = shmpc_clearance_schedule(rt, local_step, horizon_steps)
    return plane_z - clearance
end

function shmpc_stage_reference_matrix(
    rt::SHMPCAdapterRuntime,
    y_now::AbstractVector{<:Real},
    t_now::Real,
    horizon_steps::Integer,
)
    H = Int(horizon_steps)
    if rt.stage_reference_override_fn !== nothing
        return Matrix(float.(rt.stage_reference_override_fn(collect(float.(y_now)), float(t_now), H, rt)))
    end

    t_touchdown = rt.mission_start_time_s + rt.cfg.maneuver_horizon_steps * rt.cfg.model_dt_s
    y_terminal = shmpc_touchdown_reference_si(rt, t_touchdown)
    y_ref = repeat(reshape(y_terminal, :, 1), 1, H)
    y_now_vec = collect(float.(y_now))
    for k in 1:H
        alpha = clamp(float(k) / float(H), 0.0, 1.0)
        y_ref[6, k] = (1.0 - alpha) * y_now_vec[6] + alpha * y_terminal[6]
        y_ref[12, k] = (1.0 - alpha) * y_now_vec[12] + alpha * y_terminal[12]
    end
    return y_ref
end

function shmpc_bounds(rt::SHMPCAdapterRuntime, t_now::Real, horizon_steps::Integer)
    H = Int(horizon_steps)
    ny = size(rt.model.Cd, 1)
    nu = size(rt.model.Bd, 2)

    u_min = fill(-Inf, nu)
    u_max = fill(Inf, nu)
    du_min = fill(-Inf, nu)
    du_max = fill(Inf, nu)
    if rt.cfg.enable_input_constraints
        u_min .= rt.cfg.u_min
        u_max .= rt.cfg.u_max
    end
    if rt.cfg.enable_delta_constraints
        du_step = (rt.cfg.u_max .- rt.cfg.u_min) .* (rt.cfg.model_dt_s / max(rt.cfg.input_full_range_time_s, 1.0e-6))
        du_min .= -du_step
        du_max .= du_step
    end

    y_min = fill(-Inf, ny)
    y_max = fill(Inf, ny)
    soften_y_max = falses(ny)
    if rt.cfg.enable_output_constraints
        y_max[6] = 0.0
        soften_y_max[6] = rt.cfg.soft_deck_constraint
    end

    bounds = shmpc_uniform_bounds(
        u_min,
        u_max,
        du_min,
        du_max,
        y_min,
        y_max,
        H;
        soften_y_max=soften_y_max,
        slack_quad_weight=rt.cfg.deck_slack_quad_weight,
        slack_linear_weight=rt.cfg.deck_slack_linear_weight,
    )
    if rt.cfg.enable_output_constraints
        for k in 1:H
            bounds.y_max[6, k] = shmpc_deck_upper_bound_z(rt, t_now + k * rt.cfg.model_dt_s, k, H)
        end
    end
    return bounds
end

function shmpc_remaining_horizon(rt::SHMPCAdapterRuntime)
    return max(rt.cfg.min_horizon_steps, rt.cfg.maneuver_horizon_steps - rt.current_step)
end

function shmpc_solve_command!(
    rt::SHMPCAdapterRuntime,
    x_state::AbstractVector{<:Real},
    t_now::Real;
    advance_step::Bool=true,
)
    y_now = shmpc_output_from_state_si(x_state)
    H = shmpc_remaining_horizon(rt)
    y_ref = shmpc_stage_reference_matrix(rt, y_now, t_now, H)
    u_ref = repeat(reshape(rt.model.u_trim, :, 1), 1, H)
    ref = SHMPCReference(y_ref=Matrix(float.(y_ref)), u_ref=Matrix(float.(u_ref)))
    bounds = shmpc_bounds(rt, t_now, H)
    forecast_diag = apply_forecast_error_tightening!(
        bounds,
        rt.cfg.forecast_tube,
        nothing,
        rt.current_step + 1,
        H;
        problem=rt.problem,
        terminal_steps=H,
        phase=:approach,
    )
    result = if forecast_diag.commit_allowed
        shmpc_solve!(rt.cache, collect(float.(x_state)), rt.u_prev_abs, ref, bounds)
    else
        SHMPCSolveResult(
            feasible=false,
            termination_status="FORECAST_TERMINAL_EMPTY",
            primal_status="NO_COMMIT",
            raw_status="forecast tube denied commit",
            horizon_steps=H,
            u_sequence=repeat(reshape(copy(rt.u_prev_abs), :, 1), 1, H),
        )
    end

    u_cmd = result.feasible ? copy(result.u_sequence[:, 1]) : copy(rt.u_prev_abs)
    rt.last_result = result
    rt.last_reference = ref
    rt.last_bounds = bounds
    rt.last_output_now .= y_now
    rt.last_terminal_reference .= shmpc_touchdown_reference_si(rt, rt.mission_start_time_s + rt.cfg.maneuver_horizon_steps * rt.cfg.model_dt_s)
    rt.last_deck_upper_bound = collect(float.(bounds.y_max[6, :]))
    rt.last_forecast_diagnostics = forecast_diag
    rt.last_status = result.termination_status
    rt.u_prev_abs .= u_cmd
    if advance_step
        rt.current_step += 1
    end
    return u_cmd, result
end
