module NatoGDShipMotion

export DeckPointGeometry,
       NatoGDShipMotionSeries,
       NatoGDShipMotionState,
       default_dataset_root,
       default_ship_motion_file,
       load_ship_motion_series,
       ship_motion_state,
       ship_quiescent

const FT2M = 0.3048
const D2R = pi / 180.0

Base.@kwdef struct DeckPointGeometry
    x_longitudinal_m::Float64 = 57.11 * FT2M
    y_lateral_m::Float64 = 6.60 * FT2M
end

Base.@kwdef struct NatoGDShipMotionSeries
    time_s::Vector{Float64}
    surge_m::Vector{Float64}
    sway_m::Vector{Float64}
    heave_m::Vector{Float64}
    roll_rad::Vector{Float64}
    pitch_rad::Vector{Float64}
    yaw_rad::Vector{Float64}
    surge_dot_mps::Vector{Float64}
    sway_dot_mps::Vector{Float64}
    heave_dot_mps::Vector{Float64}
    roll_dot_radps::Vector{Float64}
    pitch_dot_radps::Vector{Float64}
    yaw_dot_radps::Vector{Float64}
    surge_ddot_mps2::Vector{Float64}
    sway_ddot_mps2::Vector{Float64}
    heave_ddot_mps2::Vector{Float64}
    roll_ddot_radps2::Vector{Float64}
    pitch_ddot_radps2::Vector{Float64}
    yaw_ddot_radps2::Vector{Float64}
    source_path::String
end

Base.@kwdef struct NatoGDShipMotionState
    surge_s_m::Float64
    surge_s_dot_mps::Float64
    surge_s_ddot_mps2::Float64
    sway_s_m::Float64
    sway_s_dot_mps::Float64
    sway_s_ddot_mps2::Float64
    h_s_m::Float64
    h_s_dot_mps::Float64
    h_s_ddot_mps2::Float64
    phi_s_rad::Float64
    phi_s_dot_radps::Float64
    phi_s_ddot_radps2::Float64
    theta_s_rad::Float64
    theta_s_dot_radps::Float64
    theta_s_ddot_radps2::Float64
    psi_s_rad::Float64
    psi_s_dot_radps::Float64
    psi_s_ddot_radps2::Float64
    h_p_m::Float64
    h_p_dot_mps::Float64
    h_p_ddot_mps2::Float64
    y_p_m::Float64
    y_p_dot_mps::Float64
    y_p_ddot_mps2::Float64
end

function default_dataset_root()
    env_root = strip(get(ENV, "NATOGD_ROOT", ""))
    candidates = String[]
    !isempty(env_root) && push!(candidates, normpath(env_root))
    push!(candidates, normpath(joinpath(@__DIR__, "NatoGD")))
    push!(candidates, normpath(joinpath(@__DIR__, "..", "..", "NatoGD")))
    for candidate in candidates
        isdir(candidate) && return candidate
    end
    return last(candidates)
end

default_ship_motion_file(root::AbstractString=default_dataset_root()) =
    normpath(joinpath(root, "shipmotiondata2022", "RegularShipMotion_Hs2_Tp15_Vs15_HG0.csv"))

@inline function _parse_numeric_token(token::AbstractString)
    return parse(Float64, replace(strip(token), "+" => ""))
end

function _load_csv_data_rows(path::AbstractString, header_marker::AbstractString, expected_cols::Int)
    rows = Vector{Vector{Float64}}()
    in_data = false
    open(path, "r") do io
        for line in eachline(io)
            text = strip(line)
            isempty(text) && continue
            if !in_data
                if occursin(header_marker, text)
                    in_data = true
                end
                continue
            end
            startswith(text, "%") && continue
            tokens = split(text, ",")
            length(tokens) == expected_cols || continue
            push!(rows, [_parse_numeric_token(token) for token in tokens])
        end
    end
    isempty(rows) && error("No ship-motion samples found in $(path)")
    return rows
end

function _first_derivative(time_s::AbstractVector{<:Real}, values::AbstractVector{<:Real})
    n = length(values)
    n == length(time_s) || error("Time/value length mismatch")
    n >= 2 || error("At least two samples are required")
    deriv = zeros(Float64, n)
    deriv[1] = (values[2] - values[1]) / (time_s[2] - time_s[1])
    @inbounds for i in 2:n-1
        deriv[i] = (values[i + 1] - values[i - 1]) / (time_s[i + 1] - time_s[i - 1])
    end
    deriv[n] = (values[n] - values[n - 1]) / (time_s[n] - time_s[n - 1])
    return deriv
end

function _second_derivative(time_s::AbstractVector{<:Real}, values::AbstractVector{<:Real})
    return _first_derivative(time_s, _first_derivative(time_s, values))
end

function _wrap_time(time_s::AbstractVector{<:Real}, t::Real)
    t0 = float(time_s[1])
    t1 = float(time_s[end])
    span = t1 - t0
    span <= 0.0 && return t0
    return t0 + mod(float(t) - t0, span)
end

function _interp_linear(time_s::AbstractVector{<:Real}, values::AbstractVector{<:Real}, t::Real; periodic::Bool=true)
    tt = periodic ? _wrap_time(time_s, t) : clamp(float(t), float(time_s[1]), float(time_s[end]))
    idx = searchsortedlast(time_s, tt)
    if idx <= 0
        return float(values[1])
    elseif idx >= length(time_s)
        return float(values[end])
    end
    t0 = float(time_s[idx])
    t1 = float(time_s[idx + 1])
    alpha = (tt - t0) / (t1 - t0)
    return (1.0 - alpha) * float(values[idx]) + alpha * float(values[idx + 1])
end

function load_ship_motion_series(path::AbstractString=default_ship_motion_file())
    rows = _load_csv_data_rows(path, "Time | Temps [s]", 7)

    time_s = [row[1] for row in rows]
    surge_m = [row[2] * FT2M for row in rows]
    sway_m = [row[3] * FT2M for row in rows]
    heave_m = [row[4] * FT2M for row in rows]
    roll_rad = [row[5] * D2R for row in rows]
    pitch_rad = [row[6] * D2R for row in rows]
    yaw_rad = [row[7] * D2R for row in rows]

    return NatoGDShipMotionSeries(
        time_s=time_s,
        surge_m=surge_m,
        sway_m=sway_m,
        heave_m=heave_m,
        roll_rad=roll_rad,
        pitch_rad=pitch_rad,
        yaw_rad=yaw_rad,
        surge_dot_mps=_first_derivative(time_s, surge_m),
        sway_dot_mps=_first_derivative(time_s, sway_m),
        heave_dot_mps=_first_derivative(time_s, heave_m),
        roll_dot_radps=_first_derivative(time_s, roll_rad),
        pitch_dot_radps=_first_derivative(time_s, pitch_rad),
        yaw_dot_radps=_first_derivative(time_s, yaw_rad),
        surge_ddot_mps2=_second_derivative(time_s, surge_m),
        sway_ddot_mps2=_second_derivative(time_s, sway_m),
        heave_ddot_mps2=_second_derivative(time_s, heave_m),
        roll_ddot_radps2=_second_derivative(time_s, roll_rad),
        pitch_ddot_radps2=_second_derivative(time_s, pitch_rad),
        yaw_ddot_radps2=_second_derivative(time_s, yaw_rad),
        source_path=abspath(path),
    )
end

function ship_motion_state(
    series::NatoGDShipMotionSeries,
    t::Real;
    geometry::DeckPointGeometry=DeckPointGeometry(),
    periodic::Bool=true,
)
    surge = _interp_linear(series.time_s, series.surge_m, t; periodic=periodic)
    surge_dot = _interp_linear(series.time_s, series.surge_dot_mps, t; periodic=periodic)
    surge_ddot = _interp_linear(series.time_s, series.surge_ddot_mps2, t; periodic=periodic)

    sway = _interp_linear(series.time_s, series.sway_m, t; periodic=periodic)
    sway_dot = _interp_linear(series.time_s, series.sway_dot_mps, t; periodic=periodic)
    sway_ddot = _interp_linear(series.time_s, series.sway_ddot_mps2, t; periodic=periodic)

    heave = _interp_linear(series.time_s, series.heave_m, t; periodic=periodic)
    heave_dot = _interp_linear(series.time_s, series.heave_dot_mps, t; periodic=periodic)
    heave_ddot = _interp_linear(series.time_s, series.heave_ddot_mps2, t; periodic=periodic)

    phi = _interp_linear(series.time_s, series.roll_rad, t; periodic=periodic)
    phi_dot = _interp_linear(series.time_s, series.roll_dot_radps, t; periodic=periodic)
    phi_ddot = _interp_linear(series.time_s, series.roll_ddot_radps2, t; periodic=periodic)

    theta = _interp_linear(series.time_s, series.pitch_rad, t; periodic=periodic)
    theta_dot = _interp_linear(series.time_s, series.pitch_dot_radps, t; periodic=periodic)
    theta_ddot = _interp_linear(series.time_s, series.pitch_ddot_radps2, t; periodic=periodic)

    psi = _interp_linear(series.time_s, series.yaw_rad, t; periodic=periodic)
    psi_dot = _interp_linear(series.time_s, series.yaw_dot_radps, t; periodic=periodic)
    psi_ddot = _interp_linear(series.time_s, series.yaw_ddot_radps2, t; periodic=periodic)

    x_lp = geometry.x_longitudinal_m
    y_lp = geometry.y_lateral_m

    h_p = x_lp * sin(theta) + 2.0 * y_lp * sin(0.5 * phi)^2 + heave
    h_p_dot = x_lp * cos(theta) * theta_dot + y_lp * sin(phi) * phi_dot + heave_dot
    h_p_ddot = x_lp * (-sin(theta) * theta_dot^2 + cos(theta) * theta_ddot) +
               y_lp * (cos(phi) * phi_dot^2 + sin(phi) * phi_ddot) +
               heave_ddot

    y_p = y_lp * sin(phi)
    y_p_dot = y_lp * cos(phi) * phi_dot
    y_p_ddot = y_lp * (-sin(phi) * phi_dot^2 + cos(phi) * phi_ddot)

    return NatoGDShipMotionState(
        surge_s_m=surge,
        surge_s_dot_mps=surge_dot,
        surge_s_ddot_mps2=surge_ddot,
        sway_s_m=sway,
        sway_s_dot_mps=sway_dot,
        sway_s_ddot_mps2=sway_ddot,
        h_s_m=heave,
        h_s_dot_mps=heave_dot,
        h_s_ddot_mps2=heave_ddot,
        phi_s_rad=phi,
        phi_s_dot_radps=phi_dot,
        phi_s_ddot_radps2=phi_ddot,
        theta_s_rad=theta,
        theta_s_dot_radps=theta_dot,
        theta_s_ddot_radps2=theta_ddot,
        psi_s_rad=psi,
        psi_s_dot_radps=psi_dot,
        psi_s_ddot_radps2=psi_ddot,
        h_p_m=h_p,
        h_p_dot_mps=h_p_dot,
        h_p_ddot_mps2=h_p_ddot,
        y_p_m=y_p,
        y_p_dot_mps=y_p_dot,
        y_p_ddot_mps2=y_p_ddot,
    )
end

function ship_quiescent(state::NatoGDShipMotionState)
    return abs(state.phi_s_rad) <= 2.5 * D2R &&
           abs(state.theta_s_rad) <= 2.0 * D2R &&
           abs(state.h_p_dot_mps) <= 0.5 &&
           state.h_p_dot_mps < 0.0 &&
           abs(state.h_p_m) <= 0.8
end

end
