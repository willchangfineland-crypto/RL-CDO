module SHMPCController

using LinearAlgebra
using SparseArrays
using ControlSystems
using OSQP

export SHMPCConfig,
       SHMPCPredictionCache,
       SHMPCRuntime,
       default_shmpc_config,
       paper_like_shmpc_config,
       natogd_deployment_shmpc_config,
       output_from_state_si,
       output_matrix,
       numerical_linearize,
       discretize_zoh,
       initialize_runtime!,
       reset_runtime!,
       set_reference_callback!,
       set_constraint_callback!,
       solve_control!,
       rigid_body_output_names

const SHMPC_FT2M = 0.3048

const rigid_body_output_names = (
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

Base.@kwdef mutable struct SHMPCConfig
    name::String = "shmpc_full_deployment"
    model_dt_s::Float64 = 0.02
    horizon_steps::Int = 80
    maneuver_horizon_steps::Int = 80
    min_horizon_steps::Int = 8
    use_shrinking_horizon::Bool = true
    stage_weights::Vector{Float64} = [
        0.50, 0.50, 0.80,
        5.00, 6.00, 12.00,
        0.40, 0.40, 0.40,
        3.00, 3.00, 1.20,
    ]
    terminal_weights::Vector{Float64} = [
        6.0, 6.0, 8.0,
        120.0, 120.0, 220.0,
        4.0, 4.0, 4.0,
        80.0, 80.0, 25.0,
    ]
    input_weights::Vector{Float64} = [0.02, 0.02, 0.02, 0.02]
    delta_weights::Vector{Float64} = [0.50, 0.50, 0.25, 0.25]
    input_target_abs::Vector{Float64} = fill(NaN, 4)
    u_min::Vector{Float64} = [-0.35, -0.35, -0.30, -1.40]
    u_max::Vector{Float64} = [0.35, 0.35, 0.30, 1.40]
    du_min::Vector{Float64} = [-0.30, -0.30, -0.22, -0.60]
    du_max::Vector{Float64} = [0.30, 0.30, 0.22, 0.60]
    output_min::Vector{Float64} = fill(-Inf, 12)
    output_max::Vector{Float64} = fill(Inf, 12)
    deck_clearance_init_m::Float64 = 0.35
    deck_clearance_terminal_m::Float64 = 0.00
    deck_slack_quad_weight::Float64 = 4.0e4
    deck_slack_linear_weight::Float64 = 2.0e2
    hessian_regularization::Float64 = 1.0e-6
    model_speed_scale::Float64 = 1.0
    linearization_eps_state::Float64 = 1.0e-4
    linearization_eps_input::Float64 = 1.0e-4
    warm_start::Bool = false
    solver_verbose::Bool = false
    solver_polish::Bool = true
    solver_eps_abs::Float64 = 1.0e-3
    solver_eps_rel::Float64 = 1.0e-3
    solver_max_iter::Int = 4000
end

Base.@kwdef struct SHMPCPredictionCache
    horizon_steps::Int
    F::Matrix{Float64}
    G::Matrix{Float64}
    D::SparseMatrixCSC{Float64, Int}
    Qdiag::Vector{Float64}
    Rdiag::Vector{Float64}
    Sdiag::Vector{Float64}
end

Base.@kwdef mutable struct SHMPCRuntime
    cfg::SHMPCConfig = default_shmpc_config()
    Ad::Matrix{Float64} = zeros(0, 0)
    Bd::Matrix{Float64} = zeros(0, 0)
    Cd::Matrix{Float64} = zeros(0, 0)
    x_trim::Vector{Float64} = zeros(0)
    u_trim_abs::Vector{Float64} = zeros(4)
    y_trim::Vector{Float64} = zeros(12)
    initialized::Bool = false
    initialization_status::String = "uninitialized"
    model_label::String = ""
    prediction_cache::Dict{Int, SHMPCPredictionCache} = Dict{Int, SHMPCPredictionCache}()
    reference_callback::Any = nothing
    constraint_callback::Any = nothing
    current_time_s::Float64 = 0.0
    steps_remaining::Int = 0
    last_status::String = "uninitialized"
    last_status_val::Int = 0
    last_obj_val::Float64 = NaN
    last_iter::Int = 0
    last_pri_res::Float64 = NaN
    last_dua_res::Float64 = NaN
    last_slack_max::Float64 = 0.0
    last_control_abs::Vector{Float64} = zeros(4)
    last_control_delta::Vector{Float64} = zeros(4)
    last_horizon_steps::Int = 0
    last_solve_feasible::Bool = false
    last_reference_now::Vector{Float64} = zeros(12)
    last_reference_terminal::Vector{Float64} = zeros(12)
    last_output_now::Vector{Float64} = zeros(12)
    last_output_prediction::Matrix{Float64} = zeros(12, 0)
    last_reference_prediction::Matrix{Float64} = zeros(12, 0)
    last_output_lower::Matrix{Float64} = zeros(12, 0)
    last_output_upper::Matrix{Float64} = zeros(12, 0)
    last_deck_upper::Vector{Float64} = zeros(0)
    last_active_input_lower::Vector{Bool} = falses(4)
    last_active_input_upper::Vector{Bool} = falses(4)
    last_active_rate_lower::Vector{Bool} = falses(4)
    last_active_rate_upper::Vector{Bool} = falses(4)
    last_active_deck::Vector{Bool} = falses(0)
    last_slack_vector::Vector{Float64} = zeros(0)
    total_solves::Int = 0
    total_failures::Int = 0
end

function default_shmpc_config(; kwargs...)
    return SHMPCConfig(; kwargs...)
end

function paper_like_shmpc_config(; dt_s=0.02, horizon_steps=90, kwargs...)
    return SHMPCConfig(
        name="paper_like_shmpc",
        model_dt_s=dt_s,
        horizon_steps=horizon_steps,
        maneuver_horizon_steps=horizon_steps,
        min_horizon_steps=max(6, min(20, horizon_steps)),
        stage_weights=[
            0.0, 0.0, 0.0,
            0.0, 0.0, 100.0,
            0.0, 0.0, 0.0,
            0.0, 0.0, 1.0e-3,
        ],
        terminal_weights=fill(1.0e5, 12),
        input_weights=zeros(4),
        delta_weights=ones(4),
        deck_clearance_init_m=0.20,
        deck_clearance_terminal_m=0.00,
        solver_eps_abs=5.0e-4,
        solver_eps_rel=5.0e-4;
        kwargs...,
    )
end

function natogd_deployment_shmpc_config(; dt_s=0.02, horizon_steps=80, kwargs...)
    return SHMPCConfig(
        name="natogd_deployment_shmpc",
        model_dt_s=dt_s,
        horizon_steps=horizon_steps,
        maneuver_horizon_steps=horizon_steps,
        min_horizon_steps=max(8, min(24, horizon_steps)),
        stage_weights=[
            0.8, 0.8, 1.0,
            6.0, 8.0, 16.0,
            0.6, 0.6, 0.6,
            4.0, 4.0, 1.5,
        ],
        terminal_weights=[
            10.0, 10.0, 12.0,
            160.0, 180.0, 260.0,
            8.0, 8.0, 8.0,
            120.0, 120.0, 30.0,
        ],
        input_weights=[0.02, 0.02, 0.03, 0.03],
        delta_weights=[0.70, 0.70, 0.35, 0.35],
        deck_clearance_init_m=0.30,
        deck_clearance_terminal_m=0.00,
        solver_eps_abs=1.0e-3,
        solver_eps_rel=1.0e-3;
        kwargs...,
    )
end

function output_from_state_si(x_state::AbstractVector{<:Real})
    x = float.(x_state)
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

function output_matrix(nx::Int)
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

function numerical_linearize(
    dyn_fn::Function,
    x0::AbstractVector{<:Real},
    u0::AbstractVector{<:Real};
    eps_state_scale::Real=1.0e-4,
    eps_input_scale::Real=1.0e-4,
)
    x_ref = collect(float.(x0))
    u_ref = collect(float.(u0))
    f0 = collect(float.(dyn_fn(x_ref, u_ref)))
    nx = length(x_ref)
    nu = length(u_ref)
    nf = length(f0)
    A = zeros(nf, nx)
    B = zeros(nf, nu)

    for j in 1:nx
        eps = max(abs(x_ref[j]) * abs(float(eps_state_scale)), abs(float(eps_state_scale)))
        xp = copy(x_ref); xp[j] += eps
        xm = copy(x_ref); xm[j] -= eps
        fp = collect(float.(dyn_fn(xp, u_ref)))
        fm = collect(float.(dyn_fn(xm, u_ref)))
        A[:, j] .= (fp .- fm) ./ (2.0 * eps)
    end

    for j in 1:nu
        eps = max(abs(u_ref[j]) * abs(float(eps_input_scale)), abs(float(eps_input_scale)))
        up = copy(u_ref); up[j] += eps
        um = copy(u_ref); um[j] -= eps
        fp = collect(float.(dyn_fn(x_ref, up)))
        fm = collect(float.(dyn_fn(x_ref, um)))
        B[:, j] .= (fp .- fm) ./ (2.0 * eps)
    end

    return A, B
end

function discretize_zoh(A::AbstractMatrix{<:Real}, B::AbstractMatrix{<:Real}, dt::Real)
    nx, nu = size(B)
    sysc = ss(Matrix{Float64}(float.(A)), Matrix{Float64}(float.(B)), Matrix{Float64}(I, nx, nx), zeros(nx, nu))
    sysd = c2d(sysc, float(dt))
    return Matrix(sysd.A), Matrix(sysd.B)
end

function initialize_runtime!(
    rt::SHMPCRuntime,
    Ad::AbstractMatrix{<:Real},
    Bd::AbstractMatrix{<:Real},
    Cd::AbstractMatrix{<:Real},
    x_trim::AbstractVector{<:Real},
    u_trim_abs::AbstractVector{<:Real};
    model_label::AbstractString="",
    reference_callback=nothing,
    constraint_callback=nothing,
)
    rt.Ad = Matrix{Float64}(float.(Ad))
    rt.Bd = Matrix{Float64}(float.(Bd))
    rt.Cd = Matrix{Float64}(float.(Cd))
    rt.x_trim = collect(float.(x_trim))
    rt.u_trim_abs = collect(float.(u_trim_abs))
    rt.y_trim = output_from_state_si(rt.x_trim)
    rt.initialized = true
    rt.initialization_status = "initialized"
    rt.model_label = String(model_label)
    rt.prediction_cache = Dict{Int, SHMPCPredictionCache}()
    rt.reference_callback = reference_callback
    rt.constraint_callback = constraint_callback
    reset_runtime!(rt)
    return rt
end

function set_reference_callback!(rt::SHMPCRuntime, callback)
    rt.reference_callback = callback
    return rt
end

function set_constraint_callback!(rt::SHMPCRuntime, callback)
    rt.constraint_callback = callback
    return rt
end

function reset_runtime!(rt::SHMPCRuntime; current_time_s::Real=0.0)
    rt.current_time_s = float(current_time_s)
    rt.steps_remaining = max(rt.cfg.maneuver_horizon_steps, 0)
    rt.last_status = "reset"
    rt.last_status_val = 0
    rt.last_obj_val = NaN
    rt.last_iter = 0
    rt.last_pri_res = NaN
    rt.last_dua_res = NaN
    rt.last_slack_max = 0.0
    rt.last_control_abs .= rt.u_trim_abs
    rt.last_control_delta .= 0.0
    rt.last_horizon_steps = 0
    rt.last_solve_feasible = false
    rt.last_reference_now .= 0.0
    rt.last_reference_terminal .= 0.0
    rt.last_output_now .= rt.y_trim
    rt.last_output_prediction = zeros(12, 0)
    rt.last_reference_prediction = zeros(12, 0)
    rt.last_output_lower = zeros(12, 0)
    rt.last_output_upper = zeros(12, 0)
    rt.last_deck_upper = zeros(0)
    rt.last_active_input_lower = falses(4)
    rt.last_active_input_upper = falses(4)
    rt.last_active_rate_lower = falses(4)
    rt.last_active_rate_upper = falses(4)
    rt.last_active_deck = falses(0)
    rt.last_slack_vector = zeros(0)
    return rt
end

@inline function _block_range(i::Int, block_size::Int)
    lo = (i - 1) * block_size + 1
    hi = i * block_size
    return lo:hi
end

function _rate_difference_matrix(nu::Int, horizon_steps::Int)
    D = spzeros(Float64, nu * horizon_steps, nu * horizon_steps)
    for k in 1:horizon_steps
        rows = _block_range(k, nu)
        cols = _block_range(k, nu)
        D[rows, cols] .= Matrix{Float64}(I, nu, nu)
        if k >= 2
            prev_cols = _block_range(k - 1, nu)
            D[rows, prev_cols] .-= Matrix{Float64}(I, nu, nu)
        end
    end
    return sparse(D)
end

function _build_prediction_cache(rt::SHMPCRuntime, horizon_steps::Int)
    Ad = rt.Ad
    Bd = rt.Bd
    Cd = rt.Cd
    nx = size(Ad, 1)
    nu = size(Bd, 2)
    ny = size(Cd, 1)
    N = horizon_steps

    A_powers = Vector{Matrix{Float64}}(undef, N + 1)
    A_powers[1] = Matrix{Float64}(I, nx, nx)
    for k in 1:N
        A_powers[k + 1] = A_powers[k] * Ad
    end

    F = zeros(ny * N, nx)
    G = zeros(ny * N, nu * N)
    for i in 1:N
        rows = _block_range(i, ny)
        F[rows, :] .= Cd * A_powers[i + 1]
        for j in 1:i
            cols = _block_range(j, nu)
            G[rows, cols] .= Cd * A_powers[i - j + 1] * Bd
        end
    end

    qdiag = repeat(rt.cfg.stage_weights, N)
    qdiag[end - ny + 1:end] .+= rt.cfg.terminal_weights
    rdiag = repeat(rt.cfg.input_weights, N)
    sdiag = repeat(rt.cfg.delta_weights, N)
    D = _rate_difference_matrix(nu, N)

    return SHMPCPredictionCache(
        horizon_steps=N,
        F=F,
        G=G,
        D=D,
        Qdiag=qdiag,
        Rdiag=rdiag,
        Sdiag=sdiag,
    )
end

function _prediction_cache!(rt::SHMPCRuntime, horizon_steps::Int)
    return get!(rt.prediction_cache, horizon_steps) do
        _build_prediction_cache(rt, horizon_steps)
    end
end

function _constraint_defaults(rt::SHMPCRuntime, y_ref::AbstractVector{<:Real}, step_idx::Int, horizon_steps::Int)
    alpha = horizon_steps <= 1 ? 1.0 : (step_idx - 1) / (horizon_steps - 1)
    deck_clearance = (1.0 - alpha) * rt.cfg.deck_clearance_init_m + alpha * rt.cfg.deck_clearance_terminal_m
    y_lower = copy(rt.cfg.output_min)
    y_upper = copy(rt.cfg.output_max)
    z_upper = float(y_ref[6]) - deck_clearance
    return (y_min=y_lower, y_max=y_upper, z_upper=z_upper, deck_clearance=deck_clearance)
end

function _stack_references_and_limits(rt::SHMPCRuntime, t_now::Real, horizon_steps::Int)
    ref_cb = rt.reference_callback
    ref_cb === nothing && error("SHMPC runtime has no reference callback")

    Yref = zeros(12, horizon_steps)
    Ymin = zeros(12, horizon_steps)
    Ymax = zeros(12, horizon_steps)
    deck_upper = zeros(horizon_steps)
    for k in 1:horizon_steps
        t_pred = float(t_now) + k * rt.cfg.model_dt_s
        y_ref = collect(float.(ref_cb(t_pred)))
        length(y_ref) == 12 || error("reference callback must return 12 outputs")
        limits = if rt.constraint_callback === nothing
            _constraint_defaults(rt, y_ref, k, horizon_steps)
        else
            rt.constraint_callback(t_pred, y_ref, k, horizon_steps)
        end
        Yref[:, k] .= y_ref
        Ymin[:, k] .= collect(float.(limits.y_min))
        Ymax[:, k] .= collect(float.(limits.y_max))
        deck_upper[k] = float(limits.z_upper)
    end
    return Yref, Ymin, Ymax, deck_upper
end

@inline function _solve_success(status::AbstractString)
    return occursin("solved", lowercase(String(status)))
end

function solve_control!(
    rt::SHMPCRuntime,
    x_abs::AbstractVector{<:Real};
    prev_u_abs::Union{Nothing, AbstractVector{<:Real}}=nothing,
)
    rt.initialized || error("SHMPC runtime is not initialized")

    x_now = collect(float.(x_abs))
    nx = length(rt.x_trim)
    length(x_now) == nx || error("state dimension mismatch: got $(length(x_now)), expected $(nx)")
    horizon_remaining = rt.cfg.use_shrinking_horizon ? max(rt.steps_remaining, 1) : rt.cfg.horizon_steps
    horizon_steps = min(rt.cfg.horizon_steps, max(rt.cfg.min_horizon_steps, horizon_remaining))
    cache = _prediction_cache!(rt, horizon_steps)
    nu = size(rt.Bd, 2)
    ny = size(rt.Cd, 1)
    N = horizon_steps

    u_prev = prev_u_abs === nothing ? copy(rt.last_control_abs) : collect(float.(prev_u_abs))
    length(u_prev) == nu || error("prev_u_abs must have $(nu) elements")

    Yref, Ymin, Ymax, deck_upper = _stack_references_and_limits(rt, rt.current_time_s, N)
    δx0 = x_now .- rt.x_trim
    y_base_stack = repeat(rt.y_trim, N) .+ cache.F * δx0
    y_ref_stack = vec(Yref)

    input_target_abs = copy(rt.cfg.input_target_abs)
    if any(!isfinite, input_target_abs)
        input_target_abs .= rt.u_trim_abs
    end
    δu_target_stack = repeat(input_target_abs .- rt.u_trim_abs, N)

    qdiag = cache.Qdiag
    rdiag = cache.Rdiag
    sdiag = cache.Sdiag
    Qbar = spdiagm(0 => qdiag)
    Rbar = spdiagm(0 => rdiag)
    Sbar = spdiagm(0 => sdiag)

    prev_delta = u_prev .- rt.u_trim_abs
    rate_rhs = zeros(nu * N)
    rate_rhs[1:nu] .= prev_delta

    G = cache.G
    D = cache.D
    Hu = G' * Qbar * G + Rbar + D' * Sbar * D + rt.cfg.hessian_regularization * Matrix{Float64}(I, nu * N, nu * N)
    fu = G' * Qbar * (y_base_stack .- y_ref_stack) - Rbar * δu_target_stack - D' * Sbar * rate_rhs

    P = spzeros(Float64, nu * N + N, nu * N + N)
    P[1:nu * N, 1:nu * N] .= sparse(0.5 .* (Hu + Hu'))
    if rt.cfg.deck_slack_quad_weight > 0.0
        P[nu * N + 1:end, nu * N + 1:end] .= sparse(rt.cfg.deck_slack_quad_weight .* Matrix{Float64}(I, N, N))
    end
    q = zeros(nu * N + N)
    q[1:nu * N] .= fu
    q[nu * N + 1:end] .= rt.cfg.deck_slack_linear_weight

    Iu = sparse(Matrix{Float64}(I, nu * N, nu * N))
    Zus = spzeros(Float64, nu * N, N)
    A_input = hcat(Iu, Zus)
    l_input = repeat(rt.cfg.u_min .- rt.u_trim_abs, N)
    u_input = repeat(rt.cfg.u_max .- rt.u_trim_abs, N)

    A_rate = hcat(D, spzeros(Float64, nu * N, N))
    l_rate = repeat(rt.cfg.du_min, N) .+ rate_rhs
    u_rate = repeat(rt.cfg.du_max, N) .+ rate_rhs

    row_idx = Int[]
    row_type = Symbol[]
    row_bound = Float64[]
    for k in 1:N
        base = (k - 1) * ny
        if isfinite(deck_upper[k])
            push!(row_idx, base + 6)
            push!(row_type, :deck)
            push!(row_bound, deck_upper[k])
        end
        for iy in 1:ny
            upper = Ymax[iy, k]
            lower = Ymin[iy, k]
            if isfinite(upper)
                push!(row_idx, base + iy)
                push!(row_type, :upper)
                push!(row_bound, upper)
            end
            if isfinite(lower)
                push!(row_idx, base + iy)
                push!(row_type, :lower)
                push!(row_bound, lower)
            end
        end
    end

    nrows_out = length(row_idx)
    A_out_u = spzeros(Float64, nrows_out, nu * N)
    A_out_s = spzeros(Float64, nrows_out, N)
    l_out = fill(-Inf, nrows_out)
    u_out = fill(Inf, nrows_out)
    for r in 1:nrows_out
        idx = row_idx[r]
        A_out_u[r, :] = sparse(G[idx, :]')
        k = Int(cld(idx, ny))
        if row_type[r] == :upper
            u_out[r] = row_bound[r] - y_base_stack[idx]
        elseif row_type[r] == :lower
            l_out[r] = row_bound[r] - y_base_stack[idx]
        else
            A_out_s[r, k] = -1.0
            u_out[r] = row_bound[r] - y_base_stack[idx]
        end
    end
    A_out = hcat(A_out_u, A_out_s)

    A_slack = hcat(spzeros(Float64, N, nu * N), sparse(Matrix{Float64}(I, N, N)))
    l_slack = zeros(N)
    u_slack = fill(Inf, N)

    A = vcat(A_input, A_rate, A_out, A_slack)
    l = vcat(l_input, l_rate, l_out, l_slack)
    u = vcat(u_input, u_rate, u_out, u_slack)

    model = OSQP.Model()
    OSQP.setup!(
        model;
        P=sparse(P),
        q=q,
        A=sparse(A),
        l=l,
        u=u,
        verbose=rt.cfg.solver_verbose,
        polish=rt.cfg.solver_polish,
        eps_abs=rt.cfg.solver_eps_abs,
        eps_rel=rt.cfg.solver_eps_rel,
        max_iter=rt.cfg.solver_max_iter,
        warm_start=rt.cfg.warm_start,
    )
    result = OSQP.solve!(model)

    rt.total_solves += 1
    rt.last_status = String(result.info.status)
    rt.last_status_val = Int(result.info.status_val)
    rt.last_obj_val = float(result.info.obj_val)
    rt.last_iter = Int(result.info.iter)
    rt.last_pri_res = float(result.info.pri_res)
    rt.last_dua_res = float(result.info.dua_res)
    rt.last_horizon_steps = N
    rt.last_reference_now .= Yref[:, 1]
    rt.last_reference_terminal .= Yref[:, end]
    rt.last_output_now .= output_from_state_si(x_now)

    if _solve_success(rt.last_status) && result.x !== nothing
        sol = collect(float.(result.x))
        δu_stack = sol[1:nu * N]
        slack = sol[nu * N + 1:end]
        δu0 = δu_stack[1:nu]
        u_abs = rt.u_trim_abs .+ δu0
        y_pred_stack = y_base_stack .+ G * δu_stack
        Ypred = reshape(y_pred_stack, ny, N)

        rt.last_solve_feasible = true
        rt.last_control_delta .= δu0
        rt.last_control_abs .= u_abs
        rt.last_slack_vector = slack
        rt.last_slack_max = isempty(slack) ? 0.0 : maximum(slack)
        rt.last_output_prediction = Ypred
        rt.last_reference_prediction = Yref
        rt.last_output_lower = Ymin
        rt.last_output_upper = Ymax
        rt.last_deck_upper = deck_upper
        first_delta = δu_stack[1:nu] .- prev_delta
        rt.last_active_input_lower .= abs.(δu0 .- (rt.cfg.u_min .- rt.u_trim_abs)) .<= 1.0e-4
        rt.last_active_input_upper .= abs.(δu0 .- (rt.cfg.u_max .- rt.u_trim_abs)) .<= 1.0e-4
        rt.last_active_rate_lower .= abs.(first_delta .- rt.cfg.du_min) .<= 1.0e-4
        rt.last_active_rate_upper .= abs.(first_delta .- rt.cfg.du_max) .<= 1.0e-4
        rt.last_active_deck = abs.(Ypred[6, :] .- deck_upper .- slack) .<= 5.0e-3
        if rt.cfg.use_shrinking_horizon
            rt.steps_remaining = max(rt.steps_remaining - 1, 0)
        end
        rt.current_time_s += rt.cfg.model_dt_s
        return u_abs
    end

    rt.total_failures += 1
    rt.last_solve_feasible = false
    rt.last_slack_vector = zeros(N)
    rt.last_slack_max = 0.0
    rt.last_output_prediction = zeros(ny, N)
    rt.last_reference_prediction = Yref
    rt.last_output_lower = Ymin
    rt.last_output_upper = Ymax
    rt.last_deck_upper = deck_upper
    rt.last_active_input_lower .= false
    rt.last_active_input_upper .= false
    rt.last_active_rate_lower .= false
    rt.last_active_rate_upper .= false
    rt.last_active_deck = falses(N)
    rt.current_time_s += rt.cfg.model_dt_s
    return copy(rt.last_control_abs)
end

end
