using LinearAlgebra
using SparseArrays
using JuMP
using Clarabel
const MOI = JuMP.MOI

Base.@kwdef struct SHMPCWeights
    q_stage_diag::Vector{Float64}
    q_terminal_diag::Vector{Float64}
    r_input_diag::Vector{Float64}
    r_delta_diag::Vector{Float64}
end

Base.@kwdef struct SHMPCSolverConfig
    verbose::Bool = false
    max_iter::Int = 400
    regularization::Float64 = 1.0e-8
    warm_start::Bool = false
end

Base.@kwdef struct SHMPCProblem
    Ad::Matrix{Float64}
    Bd::Matrix{Float64}
    Cd::Matrix{Float64}
    weights::SHMPCWeights
    max_horizon_steps::Int
    solver::SHMPCSolverConfig = SHMPCSolverConfig()
end

Base.@kwdef struct SHMPCHorizonCache
    horizon_steps::Int
    Fx::Matrix{Float64}
    Fu::Matrix{Float64}
    delta_matrix::SparseMatrixCSC{Float64, Int}
    q_diag::Vector{Float64}
    r_diag::Vector{Float64}
    s_diag::Vector{Float64}
end

Base.@kwdef mutable struct SHMPCReference
    y_ref::Matrix{Float64}
    u_ref::Matrix{Float64}
end

Base.@kwdef mutable struct SHMPCBounds
    u_min::Matrix{Float64}
    u_max::Matrix{Float64}
    du_min::Matrix{Float64}
    du_max::Matrix{Float64}
    y_min::Matrix{Float64}
    y_max::Matrix{Float64}
    soften_y_min::BitMatrix = falses(size(y_min))
    soften_y_max::BitMatrix = falses(size(y_max))
    slack_quad_weight::Float64 = 0.0
    slack_linear_weight::Float64 = 0.0
end

Base.@kwdef mutable struct SHMPCSolveResult
    feasible::Bool = false
    termination_status::String = "UNKNOWN"
    primal_status::String = "UNKNOWN"
    raw_status::String = ""
    objective_value::Float64 = NaN
    solve_time_s::Float64 = NaN
    horizon_steps::Int = 0
    u_sequence::Matrix{Float64} = zeros(0, 0)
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

Base.@kwdef mutable struct SHMPCCache
    problem::SHMPCProblem
    horizon_cache::Dict{Int, SHMPCHorizonCache} = Dict{Int, SHMPCHorizonCache}()
    warm_start_solution::Dict{Int, Vector{Float64}} = Dict{Int, Vector{Float64}}()
end

function shmpc_paper_weights(; ny::Int=12, nu::Int=4)
    q_stage = zeros(ny)
    q_stage[6] = 100.0
    q_stage[12] = 1.0e-3
    return SHMPCWeights(
        q_stage_diag=q_stage,
        q_terminal_diag=fill(1.0e5, ny),
        r_input_diag=zeros(nu),
        r_delta_diag=ones(nu),
    )
end

function shmpc_uniform_bounds(
    u_min::AbstractVector{<:Real},
    u_max::AbstractVector{<:Real},
    du_min::AbstractVector{<:Real},
    du_max::AbstractVector{<:Real},
    y_min::AbstractVector{<:Real},
    y_max::AbstractVector{<:Real},
    horizon_steps::Integer;
    soften_y_min::Union{Nothing, AbstractVector{Bool}}=nothing,
    soften_y_max::Union{Nothing, AbstractVector{Bool}}=nothing,
    slack_quad_weight::Real=0.0,
    slack_linear_weight::Real=0.0,
)
    H = Int(horizon_steps)
    y_min_vec = collect(float.(y_min))
    y_max_vec = collect(float.(y_max))
    soft_min_vec = soften_y_min === nothing ? falses(length(y_min_vec)) : BitVector(soften_y_min)
    soft_max_vec = soften_y_max === nothing ? falses(length(y_max_vec)) : BitVector(soften_y_max)
    return SHMPCBounds(
        u_min=repeat(reshape(collect(float.(u_min)), :, 1), 1, H),
        u_max=repeat(reshape(collect(float.(u_max)), :, 1), 1, H),
        du_min=repeat(reshape(collect(float.(du_min)), :, 1), 1, H),
        du_max=repeat(reshape(collect(float.(du_max)), :, 1), 1, H),
        y_min=repeat(reshape(y_min_vec, :, 1), 1, H),
        y_max=repeat(reshape(y_max_vec, :, 1), 1, H),
        soften_y_min=repeat(reshape(soft_min_vec, :, 1), 1, H),
        soften_y_max=repeat(reshape(soft_max_vec, :, 1), 1, H),
        slack_quad_weight=float(slack_quad_weight),
        slack_linear_weight=float(slack_linear_weight),
    )
end

function SHMPCCache(problem::SHMPCProblem)
    return SHMPCCache(problem=problem)
end

function shmpc_validate_problem(problem::SHMPCProblem)
    nx = size(problem.Ad, 1)
    nx == size(problem.Ad, 2) || error("Ad must be square")
    size(problem.Bd, 1) == nx || error("Bd row dimension must match Ad")
    size(problem.Cd, 2) == nx || error("Cd column dimension must match Ad")
    ny = size(problem.Cd, 1)
    nu = size(problem.Bd, 2)
    length(problem.weights.q_stage_diag) == ny || error("q_stage_diag length must equal ny")
    length(problem.weights.q_terminal_diag) == ny || error("q_terminal_diag length must equal ny")
    length(problem.weights.r_input_diag) == nu || error("r_input_diag length must equal nu")
    length(problem.weights.r_delta_diag) == nu || error("r_delta_diag length must equal nu")
    problem.max_horizon_steps >= 1 || error("max_horizon_steps must be >= 1")
    return nothing
end

function shmpc_prediction_matrices(
    Ad::AbstractMatrix{<:Real},
    Bd::AbstractMatrix{<:Real},
    Cd::AbstractMatrix{<:Real},
    horizon_steps::Integer,
)
    H = Int(horizon_steps)
    Adf = Matrix(float.(Ad))
    Bdf = Matrix(float.(Bd))
    Cdf = Matrix(float.(Cd))
    nx = size(Adf, 1)
    nu = size(Bdf, 2)
    ny = size(Cdf, 1)

    A_powers = Vector{Matrix{Float64}}(undef, H + 1)
    A_powers[1] = Matrix{Float64}(I, nx, nx)
    for k in 1:H
        A_powers[k + 1] = Adf * A_powers[k]
    end

    Fx = zeros(ny * H, nx)
    Fu = zeros(ny * H, nu * H)
    for i in 1:H
        row_idx = ((i - 1) * ny + 1):(i * ny)
        Fx[row_idx, :] .= Cdf * A_powers[i + 1]
        for j in 1:i
            col_idx = ((j - 1) * nu + 1):(j * nu)
            Fu[row_idx, col_idx] .= Cdf * A_powers[i - j + 1] * Bdf
        end
    end
    return Fx, Fu
end

function shmpc_delta_matrix(nu::Integer, horizon_steps::Integer)
    H = Int(horizon_steps)
    rows = Int[]
    cols = Int[]
    vals = Float64[]
    for k in 1:H
        for i in 1:nu
            row = (k - 1) * nu + i
            col = (k - 1) * nu + i
            push!(rows, row); push!(cols, col); push!(vals, 1.0)
            if k > 1
                push!(rows, row); push!(cols, col - nu); push!(vals, -1.0)
            end
        end
    end
    return sparse(rows, cols, vals, nu * H, nu * H)
end

function shmpc_horizon_cache(problem::SHMPCProblem, horizon_steps::Integer)
    shmpc_validate_problem(problem)
    H = Int(horizon_steps)
    1 <= H <= problem.max_horizon_steps || error("Requested horizon $(H) outside max_horizon_steps=$(problem.max_horizon_steps)")
    Fx, Fu = shmpc_prediction_matrices(problem.Ad, problem.Bd, problem.Cd, H)
    ny = size(problem.Cd, 1)
    nu = size(problem.Bd, 2)
    q_diag = repeat(problem.weights.q_stage_diag, H)
    q_diag[((H - 1) * ny + 1):(H * ny)] .+= problem.weights.q_terminal_diag
    r_diag = repeat(problem.weights.r_input_diag, H)
    s_diag = repeat(problem.weights.r_delta_diag, H)
    return SHMPCHorizonCache(
        horizon_steps=H,
        Fx=Fx,
        Fu=Fu,
        delta_matrix=shmpc_delta_matrix(nu, H),
        q_diag=q_diag,
        r_diag=r_diag,
        s_diag=s_diag,
    )
end

function shmpc_get_horizon_cache!(cache::SHMPCCache, horizon_steps::Integer)
    H = Int(horizon_steps)
    return get!(cache.horizon_cache, H) do
        shmpc_horizon_cache(cache.problem, H)
    end
end

function shmpc_validate_dimensions(
    problem::SHMPCProblem,
    x0::AbstractVector{<:Real},
    u_prev::AbstractVector{<:Real},
    ref::SHMPCReference,
    bounds::SHMPCBounds,
)
    nx = size(problem.Ad, 1)
    nu = size(problem.Bd, 2)
    ny = size(problem.Cd, 1)
    H = size(ref.y_ref, 2)
    length(x0) == nx || error("x0 length must be $(nx), got $(length(x0))")
    length(u_prev) == nu || error("u_prev length must be $(nu), got $(length(u_prev))")
    size(ref.y_ref, 1) == ny || error("y_ref row count must be $(ny), got $(size(ref.y_ref, 1))")
    size(ref.u_ref, 1) == nu || error("u_ref row count must be $(nu), got $(size(ref.u_ref, 1))")
    size(ref.u_ref, 2) == H || error("u_ref must have the same horizon as y_ref")
    size(bounds.u_min) == (nu, H) || error("u_min must have size ($(nu), $(H))")
    size(bounds.u_max) == (nu, H) || error("u_max must have size ($(nu), $(H))")
    size(bounds.du_min) == (nu, H) || error("du_min must have size ($(nu), $(H))")
    size(bounds.du_max) == (nu, H) || error("du_max must have size ($(nu), $(H))")
    size(bounds.y_min) == (ny, H) || error("y_min must have size ($(ny), $(H))")
    size(bounds.y_max) == (ny, H) || error("y_max must have size ($(ny), $(H))")
    size(bounds.soften_y_min) == (ny, H) || error("soften_y_min must have size ($(ny), $(H))")
    size(bounds.soften_y_max) == (ny, H) || error("soften_y_max must have size ($(ny), $(H))")
    return H
end

function shmpc_solution_available(model::Model)
    term = termination_status(model)
    prim = primal_status(model)
    return term in (MOI.OPTIMAL, MOI.ALMOST_OPTIMAL, MOI.LOCALLY_SOLVED) &&
           prim in (MOI.FEASIBLE_POINT, MOI.NEARLY_FEASIBLE_POINT)
end

function shmpc_active_mask(values::AbstractMatrix{<:Real}, bounds::AbstractMatrix{<:Real}; atol::Real=1.0e-6)
    mask = falses(size(values))
    for idx in eachindex(values)
        if isfinite(bounds[idx]) && abs(float(values[idx]) - float(bounds[idx])) <= float(atol)
            mask[idx] = true
        end
    end
    return mask
end

function shmpc_constraint_violation(
    values::AbstractMatrix{<:Real},
    lower::AbstractMatrix{<:Real},
    upper::AbstractMatrix{<:Real},
)
    v_max = 0.0
    for idx in eachindex(values)
        x = float(values[idx])
        lo = float(lower[idx])
        hi = float(upper[idx])
        if isfinite(lo)
            v_max = max(v_max, lo - x)
        end
        if isfinite(hi)
            v_max = max(v_max, x - hi)
        end
    end
    return max(v_max, 0.0)
end

function shmpc_solve!(
    cache::SHMPCCache,
    x0::AbstractVector{<:Real},
    u_prev::AbstractVector{<:Real},
    ref::SHMPCReference,
    bounds::SHMPCBounds,
)
    problem = cache.problem
    H = shmpc_validate_dimensions(problem, x0, u_prev, ref, bounds)
    hcache = shmpc_get_horizon_cache!(cache, H)

    nu = size(problem.Bd, 2)
    ny = size(problem.Cd, 1)
    nU = nu * H
    nY = ny * H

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

    fx_x = hcache.Fx * x_vec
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

    @variable(model, U[1:nU])
    if !isempty(soft_min_ids)
        @variable(model, s_y_min[1:length(soft_min_ids)] >= 0.0)
    end
    if !isempty(soft_max_ids)
        @variable(model, s_y_max[1:length(soft_max_ids)] >= 0.0)
    end

    if problem.solver.warm_start
        warm_vec = get(cache.warm_start_solution, H, nothing)
        if warm_vec !== nothing && length(warm_vec) == nU
            for i in 1:nU
                set_start_value(U[i], warm_vec[i])
            end
        end
    end

    @expression(model, Y[i=1:nY], fx_x[i] + sum(hcache.Fu[i, j] * U[j] for j in 1:nU))
    @expression(model, DU[i=1:nU], delta_bias[i] + sum(hcache.delta_matrix[i, j] * U[j] for j in 1:nU))

    @objective(
        model,
        Min,
        0.5 * sum(hcache.q_diag[i] * (Y[i] - y_ref_vec[i])^2 for i in 1:nY) +
        0.5 * sum(hcache.r_diag[i] * (U[i] - u_ref_vec[i])^2 for i in 1:nU) +
        0.5 * sum(hcache.s_diag[i] * DU[i]^2 for i in 1:nU) +
        0.5 * problem.solver.regularization * sum(U[i]^2 for i in 1:nU) +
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

    feasible = shmpc_solution_available(model)
    termination = string(termination_status(model))
    primal = string(primal_status(model))
    raw_status = try
        string(MOI.get(model, MOI.RawStatusString()))
    catch
        ""
    end
    solve_time_s = try
        float(MOI.get(model, MOI.SolveTimeSec()))
    catch
        NaN
    end

    u_solution = if feasible
        value.(U)
    else
        repeat(u_prev_vec, H)
    end
    cache.warm_start_solution[H] = collect(float.(u_solution))

    y_solution = reshape(fx_x + hcache.Fu * u_solution, ny, H)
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
    obj_val = feasible ? objective_value(model) : NaN
    max_violation = max(
        shmpc_constraint_violation(u_mat, bounds.u_min, bounds.u_max),
        shmpc_constraint_violation(du_solution, bounds.du_min, bounds.du_max),
        shmpc_constraint_violation(y_solution, bounds.y_min .- slack_lower, bounds.y_max .+ slack_upper),
    )

    return SHMPCSolveResult(
        feasible=feasible,
        termination_status=termination,
        primal_status=primal,
        raw_status=raw_status,
        objective_value=obj_val,
        solve_time_s=solve_time_s,
        horizon_steps=H,
        u_sequence=u_mat,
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
