using LinearAlgebra

Base.@kwdef mutable struct ForecastErrorTubeConfig
    enabled::Bool = false
    mode::Symbol = :off
    source::Symbol = :manual_envelope
    horizon_steps::Int = 0
    touchdown_horizon_steps::Int = 0
    confidence_scale::Float64 = 1.0
    use_box_outer_approx::Bool = true
    include_position::Bool = true
    include_velocity::Bool = true
    include_attitude::Bool = true
    include_angular_rate::Bool = true
    static_bounds::Any = (
        position_m=[0.0, 0.0, 0.0],
        velocity_mps=[0.0, 0.0, 0.0],
        attitude_rad=[0.0, 0.0, 0.0],
        angular_rate_radps=[0.0, 0.0, 0.0],
    )
    horizon_growth_model::Symbol = :constant
    growth_params::Any = (
        slope=0.0,
        sqrt_scale=0.0,
        table=Float64[],
    )
    abort_if_terminal_set_empty::Bool = true
    log_forecast_tube_metrics::Bool = true
    min_interval_width::Float64 = 1.0e-9
end

Base.@kwdef mutable struct ForecastTubeDiagnostics
    enabled::Bool = false
    mode::Symbol = :off
    source::Symbol = :manual_envelope
    output_radius::Matrix{Float64} = zeros(12, 0)
    input_tightening::Matrix{Float64} = zeros(0, 0)
    delta_tightening::Matrix{Float64} = zeros(0, 0)
    max_position_radius_m::Float64 = 0.0
    max_velocity_radius_mps::Float64 = 0.0
    max_attitude_radius_rad::Float64 = 0.0
    max_angular_rate_radius_radps::Float64 = 0.0
    max_input_tightening::Float64 = 0.0
    max_delta_tightening::Float64 = 0.0
    max_deck_margin_m::Float64 = 0.0
    first_deck_margin_m::Float64 = 0.0
    min_terminal_margin::Float64 = Inf
    terminal_set_empty::Bool = false
    commit_allowed::Bool = true
    terminal_empty_step::Int = 0
    notes::String = ""
end

forecast_tube_is_enabled(cfg::ForecastErrorTubeConfig) = cfg.enabled && cfg.mode != :off

function forecast_validate_ky(Ky, nu::Integer, ny::Integer)
    Ky === nothing && return zeros(Int(nu), Int(ny))
    ky = Matrix(float.(Ky))
    size(ky) == (Int(nu), Int(ny)) ||
        error("forecast tube Ky must have size ($(Int(nu)), $(Int(ny))), got $(size(ky))")
    return ky
end

function forecast_validate_lift_inputs(problem, output_dim::Integer, Ky)
    problem === nothing && error("time-varying forecast tube requires an SHMPCProblem")
    Ad = Matrix(float.(problem.Ad))
    Bd = Matrix(float.(problem.Bd))
    Cd = Matrix(float.(problem.Cd))
    nx = size(Ad, 1)
    nx == size(Ad, 2) || error("forecast tube Ad must be square")
    size(Bd, 1) == nx || error("forecast tube Bd row dimension must match Ad")
    size(Cd, 2) == nx || error("forecast tube Cd column dimension must match Ad")
    size(Cd, 1) == Int(output_dim) ||
        error("forecast tube Cd output dimension $(size(Cd, 1)) must match radius dimension $(Int(output_dim))")
    ky = forecast_validate_ky(Ky, size(Bd, 2), size(Cd, 1))
    return Ad, Bd, Cd, ky
end

function forecast_tightening_monotone(
    small::ForecastTubeDiagnostics,
    large::ForecastTubeDiagnostics;
    atol::Real=1.0e-10,
)
    size(small.output_radius) == size(large.output_radius) || return false
    size(small.input_tightening) == size(large.input_tightening) || return false
    size(small.delta_tightening) == size(large.delta_tightening) || return false
    tol = float(atol)
    return all(large.output_radius .+ tol .>= small.output_radius) &&
           all(large.input_tightening .+ tol .>= small.input_tightening) &&
           all(large.delta_tightening .+ tol .>= small.delta_tightening)
end

function forecast_triplet_from_static(static_bounds, key::Symbol)
    raw = nothing
    if static_bounds isa NamedTuple
        raw = key in propertynames(static_bounds) ? getfield(static_bounds, key) : nothing
    elseif static_bounds isa AbstractDict
        if haskey(static_bounds, key)
            raw = static_bounds[key]
        elseif haskey(static_bounds, String(key))
            raw = static_bounds[String(key)]
        end
    end
    vals = raw === nothing ? Float64[] : collect(float.(raw))
    out = zeros(3)
    for i in 1:min(3, length(vals))
        out[i] = abs(vals[i])
    end
    return out
end

function forecast_growth_param(params, key::Symbol, default)
    if params isa NamedTuple && key in propertynames(params)
        return getfield(params, key)
    elseif params isa AbstractDict
        if haskey(params, key)
            return params[key]
        elseif haskey(params, String(key))
            return params[String(key)]
        end
    end
    return default
end

function forecast_predictor_field(predictor_output, key::Symbol)
    predictor_output === nothing && return nothing
    if predictor_output isa NamedTuple
        return key in propertynames(predictor_output) ? getfield(predictor_output, key) : nothing
    elseif predictor_output isa AbstractDict
        if haskey(predictor_output, key)
            return predictor_output[key]
        elseif haskey(predictor_output, String(key))
            return predictor_output[String(key)]
        end
    elseif hasproperty(predictor_output, key)
        return getproperty(predictor_output, key)
    end
    return nothing
end

function forecast_as_matrix(value)
    value === nothing && return nothing
    if value isa AbstractMatrix
        return Matrix(float.(value))
    elseif value isa AbstractVector
        return reshape(collect(float.(value)), 1, :)
    end
    return nothing
end

function forecast_error_output_radius_from_manual(cfg::ForecastErrorTubeConfig)
    r = zeros(12)
    if cfg.include_velocity
        r[1:3] .= forecast_triplet_from_static(cfg.static_bounds, :velocity_mps)
    end
    if cfg.include_position
        r[4:6] .= forecast_triplet_from_static(cfg.static_bounds, :position_m)
    end
    if cfg.include_angular_rate
        r[7:9] .= forecast_triplet_from_static(cfg.static_bounds, :angular_rate_radps)
    end
    if cfg.include_attitude
        r[10:12] .= forecast_triplet_from_static(cfg.static_bounds, :attitude_rad)
    end
    return r
end

function forecast_error_output_radius_from_predictor(
    cfg::ForecastErrorTubeConfig,
    predictor_output,
    horizon_step::Integer,
)
    r = forecast_error_output_radius_from_manual(cfg)
    deck_std = forecast_as_matrix(forecast_predictor_field(predictor_output, :deck_std))
    deck_std === nothing && return r
    size(deck_std, 1) == 0 && return r

    row = abs.(deck_std[clamp(Int(horizon_step), 1, size(deck_std, 1)), :])
    if length(row) >= 10
        # Deck predictor order: h_s, theta_s, phi_s, h_p, y_p, h_s_dot,
        # theta_s_dot, phi_s_dot, h_p_dot, y_p_dot. The landing target
        # output is [U,V,W,X,Y,Z,P,Q,R,phi,theta,psi].
        r[5] = max(r[5], row[5])
        r[6] = max(r[6], row[4])
        r[2] = max(r[2], row[10])
        r[3] = max(r[3], row[9])
        r[10] = max(r[10], row[3])
        r[11] = max(r[11], row[2])
        r[7] = max(r[7], row[8])
        r[8] = max(r[8], row[7])
    end
    return r
end

function forecast_error_output_radius_from_logged_residual_stats(
    cfg::ForecastErrorTubeConfig,
    predictor_output,
    horizon_step::Integer,
)
    r = forecast_error_output_radius_from_manual(cfg)
    residual_std = forecast_as_matrix(forecast_predictor_field(predictor_output, :residual_std))
    residual_std === nothing && return r
    size(residual_std, 1) == 0 && return r

    row = abs.(residual_std[clamp(Int(horizon_step), 1, size(residual_std, 1)), :])
    for i in 1:min(6, length(row))
        r[i] = max(r[i], row[i])
    end
    return r
end

function forecast_error_growth_factor(cfg::ForecastErrorTubeConfig, horizon_step::Integer)
    i = max(Int(horizon_step), 1)
    if cfg.horizon_growth_model == :linear
        slope = float(forecast_growth_param(cfg.growth_params, :slope, 0.0))
        return max(0.0, 1.0 + slope * (i - 1))
    elseif cfg.horizon_growth_model == :sqrt
        scale = float(forecast_growth_param(cfg.growth_params, :sqrt_scale, 0.0))
        return max(0.0, 1.0 + scale * sqrt(float(i - 1)))
    elseif cfg.horizon_growth_model == :table
        raw_table = forecast_growth_param(cfg.growth_params, :table, Float64[])
        table = collect(float.(raw_table))
        isempty(table) && return 1.0
        return max(0.0, table[min(i, length(table))])
    end
    return 1.0
end

function forecast_base_radius(
    cfg::ForecastErrorTubeConfig,
    predictor_output,
    horizon_step::Integer,
)
    if cfg.source == :from_predictor
        return forecast_error_output_radius_from_predictor(cfg, predictor_output, horizon_step)
    elseif cfg.source == :from_logged_residual_stats
        return forecast_error_output_radius_from_logged_residual_stats(cfg, predictor_output, horizon_step)
    end
    return forecast_error_output_radius_from_manual(cfg)
end

function build_forecast_error_sets(
    cfg::ForecastErrorTubeConfig,
    predictor_output,
    k::Integer,
    N_total::Integer,
)
    H = max(Int(N_total), 0)
    radii = zeros(12, H)
    forecast_tube_is_enabled(cfg) || return radii
    cfg.use_box_outer_approx || error("Only axis-aligned box forecast tubes are implemented")

    for i in 1:H
        step = max(Int(k), 1) + i - 1
        growth = forecast_error_growth_factor(cfg, step)
        radii[:, i] .= max(float(cfg.confidence_scale), 0.0) .* growth .* forecast_base_radius(cfg, predictor_output, i)
    end
    return radii
end

function forecast_tube_radii(
    cfg::ForecastErrorTubeConfig,
    predictor_output,
    k::Integer,
    N_total::Integer;
    problem=nothing,
    Ky=nothing,
)
    base = build_forecast_error_sets(cfg, predictor_output, k, N_total)
    H = size(base, 2)
    forecast_tube_is_enabled(cfg) || return base

    if cfg.mode == :fixed_tube
        H == 0 && return base
        return repeat(maximum(base; dims=2), 1, H)
    elseif cfg.mode == :timevarying_tube
        Ad, Bd, Cd, ky = forecast_validate_lift_inputs(problem, size(base, 1), Ky)
        nx = size(Ad, 1)
        lift = pinv(Cd)
        Acl = Ad - Bd * ky * Cd
        z_radius = zeros(nx)
        out = similar(base)
        for i in 1:H
            d_state = abs.(lift) * base[:, i]
            z_radius .= abs.(Acl) * z_radius .+ d_state
            out[:, i] .= max.(base[:, i], abs.(Cd) * z_radius)
        end
        return out
    end
    return base
end

function forecast_tighten_interval!(lower::AbstractMatrix, upper::AbstractMatrix, radius::AbstractMatrix)
    for idx in eachindex(radius)
        r = max(float(radius[idx]), 0.0)
        if isfinite(lower[idx])
            lower[idx] += r
        end
        if isfinite(upper[idx])
            upper[idx] -= r
        end
    end
    return nothing
end

function forecast_terminal_margin(bounds::SHMPCBounds; terminal_steps::Integer=1)
    H = size(bounds.y_min, 2)
    k0 = max(1, H - max(Int(terminal_steps), 1) + 1)
    min_margin = Inf
    terminal_empty = false
    empty_step = 0

    for k in k0:H
        for i in 1:size(bounds.y_min, 1)
            lo = bounds.y_min[i, k]
            hi = bounds.y_max[i, k]
            if isfinite(lo) && isfinite(hi)
                margin = hi - lo
                if margin < min_margin
                    min_margin = margin
                end
                if margin < 0.0 && empty_step == 0
                    terminal_empty = true
                    empty_step = k
                end
            end
        end
    end
    return min_margin, terminal_empty, empty_step
end

function forecast_group_maxes(output_radius::AbstractMatrix{<:Real})
    if size(output_radius, 2) == 0
        return (0.0, 0.0, 0.0, 0.0)
    end
    max_velocity = maximum(abs.(output_radius[1:3, :]))
    max_position = maximum(abs.(output_radius[4:6, :]))
    max_rate = maximum(abs.(output_radius[7:9, :]))
    max_attitude = maximum(abs.(output_radius[10:12, :]))
    return max_position, max_velocity, max_attitude, max_rate
end

function apply_forecast_error_tightening!(
    bounds::SHMPCBounds,
    cfg::ForecastErrorTubeConfig,
    predictor_output,
    k::Integer,
    N_total::Integer;
    problem=nothing,
    Ky=nothing,
    terminal_steps::Integer=1,
    phase::Symbol=:approach,
)
    H = size(bounds.y_min, 2)
    if !forecast_tube_is_enabled(cfg)
        return ForecastTubeDiagnostics(
            enabled=false,
            mode=cfg.mode,
            source=cfg.source,
            output_radius=zeros(size(bounds.y_min, 1), H),
            commit_allowed=true,
            notes="forecast tube disabled",
        )
    end

    output_radius = forecast_tube_radii(cfg, predictor_output, k, H; problem=problem, Ky=Ky)
    size(output_radius) == size(bounds.y_min) || error("forecast output radius must match output bounds size")

    forecast_tighten_interval!(bounds.y_min, bounds.y_max, output_radius)

    nu = size(bounds.u_min, 1)
    input_tightening = zeros(nu, H)
    if Ky !== nothing
        ky = forecast_validate_ky(Ky, nu, size(output_radius, 1))
        input_tightening .= abs.(ky) * output_radius
        forecast_tighten_interval!(bounds.u_min, bounds.u_max, input_tightening)
    end

    delta_tightening = zeros(nu, H)
    for i in 1:H
        delta_tightening[:, i] .= i == 1 ? input_tightening[:, i] : input_tightening[:, i] .+ input_tightening[:, i - 1]
    end
    forecast_tighten_interval!(bounds.du_min, bounds.du_max, delta_tightening)

    terminal_window = cfg.touchdown_horizon_steps > 0 ? cfg.touchdown_horizon_steps : terminal_steps
    min_margin, terminal_empty, empty_step = forecast_terminal_margin(bounds; terminal_steps=terminal_window)
    commit_allowed = !(terminal_empty && cfg.abort_if_terminal_set_empty)
    max_position, max_velocity, max_attitude, max_rate = forecast_group_maxes(output_radius)

    return ForecastTubeDiagnostics(
        enabled=true,
        mode=cfg.mode,
        source=cfg.source,
        output_radius=output_radius,
        input_tightening=input_tightening,
        delta_tightening=delta_tightening,
        max_position_radius_m=max_position,
        max_velocity_radius_mps=max_velocity,
        max_attitude_radius_rad=max_attitude,
        max_angular_rate_radius_radps=max_rate,
        max_input_tightening=isempty(input_tightening) ? 0.0 : maximum(abs.(input_tightening)),
        max_delta_tightening=isempty(delta_tightening) ? 0.0 : maximum(abs.(delta_tightening)),
        max_deck_margin_m=size(output_radius, 2) == 0 ? 0.0 : maximum(abs.(output_radius[6, :])),
        first_deck_margin_m=size(output_radius, 2) == 0 ? 0.0 : abs(output_radius[6, 1]),
        min_terminal_margin=min_margin,
        terminal_set_empty=terminal_empty,
        commit_allowed=commit_allowed,
        terminal_empty_step=empty_step,
        notes=phase == :touchdown ? "touchdown forecast tube applied" : "approach forecast tube applied",
    )
end
