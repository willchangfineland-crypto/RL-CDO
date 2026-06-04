using LinearAlgebra
using JuMP
using Clarabel
const SHMPC_MOD_MOI = JuMP.MOI

Base.@kwdef mutable struct SHMPCModifiedSolverConfig
    block_count::Int = 17
    z0_radius::Vector{Float64} = Float64[]
    z0_penalty_diag::Vector{Float64} = Float64[]
    fixed_state_atol::Float64 = 1.0e-12
end

Base.@kwdef mutable struct SHMPCModifiedCache
    problem::SHMPCProblem
    cfg::SHMPCModifiedSolverConfig = SHMPCModifiedSolverConfig()
    base_cache::SHMPCCache = SHMPCCache(problem)
end

Base.@kwdef mutable struct SHMPCModifiedSolveResult
    feasible::Bool = false
    termination_status::String = "UNKNOWN"
    primal_status::String = "UNKNOWN"
    raw_status::String = ""
    objective_value::Float64 = NaN
    solve_time_s::Float64 = NaN
    horizon_steps::Int = 0
    block_count::Int = 0
    z0::Vector{Float64} = zeros(0)
    u_sequence::Matrix{Float64} = zeros(0, 0)
    blocked_input_sequence::Matrix{Float64} = zeros(0, 0)
    delta_sequence::Matrix{Float64} = zeros(0, 0)
    y_sequence::Matrix{Float64} = zeros(0, 0)
    slack_lower::Matrix{Float64} = zeros(0, 0)
    slack_upper::Matrix{Float64} = zeros(0, 0)
    active_u_lower::BitMatrix = falses(0, 0)
    active_u_upper::BitMatrix = falses(0, 0)
    active_du_lower::BitMatrix = falses(0, 0)
    active_du_upper::BitMatrix = falses(0, 0)
    active_y_lower::BitMatrix = falses(0, 0)
    active_y_upper::BitMatrix = falses(0, 0)
    max_constraint_violation::Float64 = NaN
end

function shmpc_modified_block_assignment(horizon_steps::Integer, requested_blocks::Integer)
    H = Int(horizon_steps)
    nb = clamp(Int(requested_blocks), 1, H)
    assignment = Vector{Int}(undef, H)
    for k in 1:H
        assignment[k] = min(fld((k - 1) * nb, H) + 1, nb)
    end
    return assignment, nb
end

function shmpc_modified_radius(cfg::SHMPCModifiedSolverConfig, nx::Integer)
    if isempty(cfg.z0_radius)
        return zeros(Float64, nx)
    end
    length(cfg.z0_radius) == nx || error("z0_radius length must equal nx=$(nx), got $(length(cfg.z0_radius))")
    return collect(float.(cfg.z0_radius))
end

function shmpc_modified_p0_diag(cfg::SHMPCModifiedSolverConfig, nx::Integer)
    if isempty(cfg.z0_penalty_diag)
        return zeros(Float64, nx)
    end
    length(cfg.z0_penalty_diag) == nx || error("z0_penalty_diag length must equal nx=$(nx), got $(length(cfg.z0_penalty_diag))")
    return collect(float.(cfg.z0_penalty_diag))
end

function shmpc_modified_solution_available(model::Model)
    term = termination_status(model)
    prim = primal_status(model)
    return term in (SHMPC_MOD_MOI.OPTIMAL, SHMPC_MOD_MOI.ALMOST_OPTIMAL, SHMPC_MOD_MOI.LOCALLY_SOLVED) &&
           prim in (SHMPC_MOD_MOI.FEASIBLE_POINT, SHMPC_MOD_MOI.NEARLY_FEASIBLE_POINT)
end

function shmpc_modified_solve!(
    cache::SHMPCModifiedCache,
    x0::AbstractVector{<:Real},
    u_prev::AbstractVector{<:Real},
    ref::SHMPCReference,
    bounds::SHMPCBounds,
)
    problem = cache.problem
    H = shmpc_validate_dimensions(problem, x0, u_prev, ref, bounds)
    hcache = shmpc_get_horizon_cache!(cache.base_cache, H)

    nx = size(problem.Ad, 1)
    nu = size(problem.Bd, 2)
    ny = size(problem.Cd, 1)
    nU = nu * H
    nY = ny * H
    assignment, nb = shmpc_modified_block_assignment(H, cache.cfg.block_count)
    nVbar = nu * nb

    x_vec = collect(float.(x0))
    u_prev_vec = collect(float.(u_prev))
    y_ref_vec = vec(Matrix{Float64}(ref.y_ref))
    u_ref_vec = vec(Matrix{Float64}(ref.u_ref))
    u_min_vec = vec(Matrix{Float64}(bounds.u_min))
    u_max_vec = vec(Matrix{Float64}(bounds.u_max))
    du_min_vec = vec(Matrix{Float64}(bounds.du_min))
    du_max_vec = vec(Matrix{Float64}(bounds.du_max))
    y_min_vec = vec(Matrix{Float64}(bounds.y_min))
    y_max_vec = vec(Matrix{Float64}(bounds.y_max))
    soft_min_vec = vec(BitMatrix(bounds.soften_y_min))
    soft_max_vec = vec(BitMatrix(bounds.soften_y_max))
    z0_radius = shmpc_modified_radius(cache.cfg, nx)
    p0_diag = shmpc_modified_p0_diag(cache.cfg, nx)

    delta_bias = zeros(nU)
    delta_bias[1:nu] .= -u_prev_vec

    soft_min_ids = findall(identity, soft_min_vec)
    soft_max_ids = findall(identity, soft_max_vec)
    soft_min_map = Dict(idx => k for (k, idx) in enumerate(soft_min_ids))
    soft_max_map = Dict(idx => k for (k, idx) in enumerate(soft_max_ids))

    model = Model(Clarabel.Optimizer)
    set_attribute(model, "verbose", problem.solver.verbose)
    set_attribute(model, "max_iter", problem.solver.max_iter)
    if !problem.solver.verbose
        set_silent(model)
    end

    @variable(model, Z0[1:nx])
    @variable(model, Vbar[1:nVbar])
    if !isempty(soft_min_ids)
        @variable(model, s_y_min[1:length(soft_min_ids)] >= 0.0)
    end
    if !isempty(soft_max_ids)
        @variable(model, s_y_max[1:length(soft_max_ids)] >= 0.0)
    end

    for i in 1:nx
        set_start_value(Z0[i], x_vec[i])
        radius = z0_radius[i]
        if radius <= cache.cfg.fixed_state_atol
            @constraint(model, Z0[i] == x_vec[i])
        elseif isfinite(radius)
            @constraint(model, Z0[i] >= x_vec[i] - radius)
            @constraint(model, Z0[i] <= x_vec[i] + radius)
        end
    end
    for b in 1:nb
        for i in 1:nu
            set_start_value(Vbar[(b - 1) * nu + i], u_prev_vec[i])
        end
    end

    @expression(model, U[i=1:nU], begin
        local step = fld(i - 1, nu) + 1
        local chan = mod(i - 1, nu) + 1
        Vbar[(assignment[step] - 1) * nu + chan]
    end)
    @expression(model, Y[i=1:nY], sum(hcache.Fx[i, j] * Z0[j] for j in 1:nx) + sum(hcache.Fu[i, j] * U[j] for j in 1:nU))
    @expression(model, DU[i=1:nU], delta_bias[i] + sum(hcache.delta_matrix[i, j] * U[j] for j in 1:nU))

    @objective(
        model,
        Min,
        0.5 * sum(hcache.q_diag[i] * (Y[i] - y_ref_vec[i])^2 for i in 1:nY) +
        0.5 * sum(hcache.r_diag[i] * (U[i] - u_ref_vec[i])^2 for i in 1:nU) +
        0.5 * sum(hcache.s_diag[i] * DU[i]^2 for i in 1:nU) +
        0.5 * sum(p0_diag[i] * (Z0[i] - x_vec[i])^2 for i in 1:nx) +
        0.5 * problem.solver.regularization * sum(Vbar[i]^2 for i in 1:nVbar) +
        bounds.slack_linear_weight * (
            (isempty(soft_min_ids) ? 0.0 : sum(s_y_min)) +
            (isempty(soft_max_ids) ? 0.0 : sum(s_y_max))
        ) +
        0.5 * bounds.slack_quad_weight * (
            (isempty(soft_min_ids) ? 0.0 : sum(s_y_min[i]^2 for i in eachindex(s_y_min))) +
            (isempty(soft_max_ids) ? 0.0 : sum(s_y_max[i]^2 for i in eachindex(s_y_max)))
        )
    )

    for i in 1:nU
        if isfinite(u_min_vec[i])
            @constraint(model, U[i] >= u_min_vec[i])
        end
        if isfinite(u_max_vec[i])
            @constraint(model, U[i] <= u_max_vec[i])
        end
        if isfinite(du_min_vec[i])
            @constraint(model, DU[i] >= du_min_vec[i])
        end
        if isfinite(du_max_vec[i])
            @constraint(model, DU[i] <= du_max_vec[i])
        end
    end

    for i in 1:nY
        if isfinite(y_min_vec[i])
            if soft_min_vec[i]
                @constraint(model, Y[i] + s_y_min[soft_min_map[i]] >= y_min_vec[i])
            else
                @constraint(model, Y[i] >= y_min_vec[i])
            end
        end
        if isfinite(y_max_vec[i])
            if soft_max_vec[i]
                @constraint(model, Y[i] - s_y_max[soft_max_map[i]] <= y_max_vec[i])
            else
                @constraint(model, Y[i] <= y_max_vec[i])
            end
        end
    end

    optimize!(model)

    feasible = shmpc_modified_solution_available(model)
    termination = string(termination_status(model))
    primal = string(primal_status(model))
    raw_status = try
        string(SHMPC_MOD_MOI.get(model, SHMPC_MOD_MOI.RawStatusString()))
    catch
        ""
    end
    solve_time_s = try
        float(SHMPC_MOD_MOI.get(model, SHMPC_MOD_MOI.SolveTimeSec()))
    catch
        NaN
    end

    u_solution = feasible ? [value(U[i]) for i in 1:nU] : repeat(u_prev_vec, H)
    vbar_solution = feasible ? [value(Vbar[i]) for i in 1:nVbar] : repeat(u_prev_vec, nb)
    z0_solution = feasible ? [value(Z0[i]) for i in 1:nx] : x_vec
    y_solution = reshape(hcache.Fx * z0_solution + hcache.Fu * u_solution, ny, H)
    du_solution = reshape(hcache.delta_matrix * u_solution + delta_bias, nu, H)

    slack_lower = zeros(ny, H)
    slack_upper = zeros(ny, H)
    if feasible && !isempty(soft_min_ids)
        slack_lower[soft_min_ids] .= value.(s_y_min)
    end
    if feasible && !isempty(soft_max_ids)
        slack_upper[soft_max_ids] .= value.(s_y_max)
    end

    u_mat = reshape(u_solution, nu, H)
    vbar_mat = reshape(vbar_solution, nu, nb)
    obj_val = feasible ? objective_value(model) : NaN
    max_violation = max(
        shmpc_constraint_violation(u_mat, bounds.u_min, bounds.u_max),
        shmpc_constraint_violation(du_solution, bounds.du_min, bounds.du_max),
        shmpc_constraint_violation(y_solution, bounds.y_min .- slack_lower, bounds.y_max .+ slack_upper),
    )

    return SHMPCModifiedSolveResult(
        feasible=feasible,
        termination_status=termination,
        primal_status=primal,
        raw_status=raw_status,
        objective_value=obj_val,
        solve_time_s=solve_time_s,
        horizon_steps=H,
        block_count=nb,
        z0=z0_solution,
        u_sequence=u_mat,
        blocked_input_sequence=vbar_mat,
        delta_sequence=du_solution,
        y_sequence=y_solution,
        slack_lower=slack_lower,
        slack_upper=slack_upper,
        active_u_lower=shmpc_active_mask(u_mat, bounds.u_min),
        active_u_upper=shmpc_active_mask(u_mat, bounds.u_max),
        active_du_lower=shmpc_active_mask(du_solution, bounds.du_min),
        active_du_upper=shmpc_active_mask(du_solution, bounds.du_max),
        active_y_lower=shmpc_active_mask(y_solution, bounds.y_min .- slack_lower),
        active_y_upper=shmpc_active_mask(y_solution, bounds.y_max .+ slack_upper),
        max_constraint_violation=max_violation,
    )
end
