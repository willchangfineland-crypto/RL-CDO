module NatoGDAirwake

using Statistics

export NatoGDAirwakeSeries,
       NatoGDAirwakeState,
       AirwakePointSelection,
       default_dataset_root,
       default_case07_airwake_file,
       load_airwake_series,
       airwake_state,
       make_airwake_ned_fn

const FT2M = 0.3048
const IN2M = 0.0254

Base.@kwdef struct AirwakePointSelection
    path::String
    x_model_in::Float64
    y_model_in::Float64
    z_model_in::Float64
    x_full_m::Float64
    y_full_m::Float64
    z_full_m::Float64
    score_m::Float64
end

Base.@kwdef struct NatoGDAirwakeSeries
    time_s::Vector{Float64}
    u_ship_mps::Vector{Float64}
    v_ship_mps::Vector{Float64}
    w_ship_mps::Vector{Float64}
    mean_u_ship_mps::Float64
    mean_v_ship_mps::Float64
    mean_w_ship_mps::Float64
    point_ship_m::NTuple{3, Float64}
    source_path::String
    repaired_zero_samples::Int
end

Base.@kwdef struct NatoGDAirwakeState
    u_ship_mps::Float64
    v_ship_mps::Float64
    w_ship_mps::Float64
    u_ship_centered_mps::Float64
    v_ship_centered_mps::Float64
    w_ship_centered_mps::Float64
    u_ned_mps::Float64
    v_ned_mps::Float64
    w_ned_mps::Float64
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

function _parse_filename_coord(token::AbstractString)
    return parse(Float64, replace(token, "p" => "."))
end

function _parse_airwake_point(path::AbstractString)
    name = basename(path)
    m = match(r"x=([+-]\d+p\d+)_y=([+-]\d+p\d+)_z=([+-]\d+p\d+)", name)
    m === nothing && error("Unable to parse airwake point coordinates from $(name)")
    x_in = _parse_filename_coord(m.captures[1])
    y_in = _parse_filename_coord(m.captures[2])
    z_in = _parse_filename_coord(m.captures[3])
    return x_in, y_in, z_in
end

function _case07_cpship_files(root::AbstractString)
    search_dirs = [
        joinpath(root, "airwakedata_case07a"),
        joinpath(root, "airwakedata_case07b"),
    ]
    files = String[]
    for dir in search_dirs
        isdir(dir) || continue
        for entry in sort(readdir(dir; join=true))
            name = basename(entry)
            if endswith(name, ".csv") &&
               occursin("Case07", name) &&
               occursin("_CPship_", name) &&
               occursin("RegularShipMotion_HS2_TP15_VS15_H0", name)
                push!(files, entry)
            end
        end
    end
    isempty(files) && error("No Case07 CPship RegularShipMotion airwake files found under $(root)")
    return files
end

function default_case07_airwake_file(
    root::AbstractString=default_dataset_root();
    target_x_m::Float64=57.11 * FT2M,
    target_y_m::Float64=6.60 * FT2M,
    target_z_m::Float64=10.0 * FT2M,
)
    geometric_scale_full_model = 50.0
    best = nothing
    for path in _case07_cpship_files(root)
        x_in, y_in, z_in = _parse_airwake_point(path)
        x_full_m = x_in * IN2M * geometric_scale_full_model
        y_full_m = y_in * IN2M * geometric_scale_full_model
        z_full_m = z_in * IN2M * geometric_scale_full_model
        score = sqrt(
            (x_full_m - target_x_m)^2 +
            (abs(y_full_m) - target_y_m)^2 +
            (z_full_m - target_z_m)^2
        )
        candidate = AirwakePointSelection(
            path=abspath(path),
            x_model_in=x_in,
            y_model_in=y_in,
            z_model_in=z_in,
            x_full_m=x_full_m,
            y_full_m=y_full_m,
            z_full_m=z_full_m,
            score_m=score,
        )
        if best === nothing || candidate.score_m < best.score_m
            best = candidate
        end
    end
    return best
end

@inline function _parse_numeric_token(token::AbstractString)
    return parse(Float64, replace(strip(token), "+" => ""))
end

function _header_scalar(path::AbstractString, key::AbstractString)
    open(path, "r") do io
        for line in eachline(io)
            occursin(key, line) || continue
            m = match(r":\s*([+\-]?\d+(?:\.\d+)?(?:[eE][+\-]?\d+)?)\s*$", line)
            m === nothing && continue
            return parse(Float64, m.captures[1])
        end
    end
    if key == "Frequency scale (model/full)"
        return 25.0
    elseif key == "Velocity scale (model/full)"
        return 0.50
    elseif key == "Geometric scale (full/model)"
        return 50.0
    end
    error("Missing header field \"$(key)\" in $(path)")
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
    isempty(rows) && error("No airwake samples found in $(path)")
    return rows
end

function _repair_zero_runs!(time_s::AbstractVector{<:Real}, u::Vector{Float64}, v::Vector{Float64}, w::Vector{Float64})
    n = length(time_s)
    repaired = 0
    i = 1
    while i <= n
        if abs(u[i]) + abs(v[i]) + abs(w[i]) > 1e-12
            i += 1
            continue
        end
        j = i
        while j <= n && abs(u[j]) + abs(v[j]) + abs(w[j]) <= 1e-12
            j += 1
        end
        left = i - 1
        right = j
        if left >= 1 && right <= n
            t0 = float(time_s[left])
            t1 = float(time_s[right])
            u0, u1 = u[left], u[right]
            v0, v1 = v[left], v[right]
            w0, w1 = w[left], w[right]
            for k in i:j-1
                alpha = (float(time_s[k]) - t0) / (t1 - t0)
                u[k] = (1.0 - alpha) * u0 + alpha * u1
                v[k] = (1.0 - alpha) * v0 + alpha * v1
                w[k] = (1.0 - alpha) * w0 + alpha * w1
                repaired += 1
            end
        elseif left >= 1
            for k in i:j-1
                u[k] = u[left]
                v[k] = v[left]
                w[k] = w[left]
                repaired += 1
            end
        elseif right <= n
            for k in i:j-1
                u[k] = u[right]
                v[k] = v[right]
                w[k] = w[right]
                repaired += 1
            end
        end
        i = j
    end
    return repaired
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

function load_airwake_series(
    selection::AirwakePointSelection=default_case07_airwake_file();
    promote_to_full_scale::Bool=true,
    repair_zero_runs::Bool=true,
)
    path = selection.path
    freq_scale_model_full = _header_scalar(path, "Frequency scale (model/full)")
    velocity_scale_model_full = _header_scalar(path, "Velocity scale (model/full)")
    geometric_scale_full_model = _header_scalar(path, "Geometric scale (full/model)")

    rows = _load_csv_data_rows(path, "Time | Temps [s], Probe U", 8)
    time_s = [row[1] for row in rows]
    u_ship = [row[6] for row in rows]
    v_ship = [row[7] for row in rows]
    w_ship = [row[8] for row in rows]

    repaired_count = repair_zero_runs ? _repair_zero_runs!(time_s, u_ship, v_ship, w_ship) : 0

    if promote_to_full_scale
        time_s .= time_s .* freq_scale_model_full
        velocity_gain = FT2M / velocity_scale_model_full
        u_ship .= u_ship .* velocity_gain
        v_ship .= v_ship .* velocity_gain
        w_ship .= w_ship .* velocity_gain
        point_ship_m = (
            selection.x_model_in * IN2M * geometric_scale_full_model,
            selection.y_model_in * IN2M * geometric_scale_full_model,
            selection.z_model_in * IN2M * geometric_scale_full_model,
        )
    else
        point_ship_m = (
            selection.x_model_in * IN2M,
            selection.y_model_in * IN2M,
            selection.z_model_in * IN2M,
        )
    end

    return NatoGDAirwakeSeries(
        time_s=time_s,
        u_ship_mps=u_ship,
        v_ship_mps=v_ship,
        w_ship_mps=w_ship,
        mean_u_ship_mps=mean(u_ship),
        mean_v_ship_mps=mean(v_ship),
        mean_w_ship_mps=mean(w_ship),
        point_ship_m=point_ship_m,
        source_path=abspath(path),
        repaired_zero_samples=repaired_count,
    )
end

function airwake_state(
    series::NatoGDAirwakeSeries,
    t::Real;
    centered::Bool=true,
    periodic::Bool=true,
    vertical_positive_up::Bool=true,
)
    u_ship = _interp_linear(series.time_s, series.u_ship_mps, t; periodic=periodic)
    v_ship = _interp_linear(series.time_s, series.v_ship_mps, t; periodic=periodic)
    w_ship = _interp_linear(series.time_s, series.w_ship_mps, t; periodic=periodic)

    u_centered = centered ? u_ship - series.mean_u_ship_mps : u_ship
    v_centered = centered ? v_ship - series.mean_v_ship_mps : v_ship
    w_centered = centered ? w_ship - series.mean_w_ship_mps : w_ship

    u_ned = u_centered
    v_ned = v_centered
    w_ned = vertical_positive_up ? -w_centered : w_centered

    return NatoGDAirwakeState(
        u_ship_mps=u_ship,
        v_ship_mps=v_ship,
        w_ship_mps=w_ship,
        u_ship_centered_mps=u_centered,
        v_ship_centered_mps=v_centered,
        w_ship_centered_mps=w_centered,
        u_ned_mps=u_ned,
        v_ned_mps=v_ned,
        w_ned_mps=w_ned,
    )
end

function make_airwake_ned_fn(
    series::NatoGDAirwakeSeries;
    centered::Bool=true,
    periodic::Bool=true,
    vertical_positive_up::Bool=true,
)
    return function (t, _x)
        state = airwake_state(
            series,
            t;
            centered=centered,
            periodic=periodic,
            vertical_positive_up=vertical_positive_up,
        )
        return [state.u_ned_mps, state.v_ned_mps, state.w_ned_mps]
    end
end

end
