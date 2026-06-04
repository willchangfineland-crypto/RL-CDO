# Reproduce the paper's helicopter dynamics with NATO-GD-driven ship motion and
# airwake data. Control-law effects are intentionally excluded.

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
include("NatoGDShipMotion.jl")
include("NatoGDAirwake.jl")

const SCRIPT_FT2M = 0.3048
const SCRIPT_M2FT = 1.0 / SCRIPT_FT2M

function parse_args(args::Vector{String})
    cfg = Dict{String, Any}(
        "dt" => 0.02,
        "tfinal" => 40.0,
        "target_vx_ms" => 0.0,
        "enable_ground_effect" => false,
        "centered_airwake" => true,
        "ship_motion_csv" => NatoGDShipMotion.default_ship_motion_file(),
        "airwake_csv" => nothing,
        "output_csv" => joinpath(@__DIR__, "outputs", "natogd_model_reproduction", "openloop_timeseries.csv"),
        "metadata_txt" => joinpath(@__DIR__, "outputs", "natogd_model_reproduction", "run_metadata.txt"),
    )
    for arg in args
        if arg == "--raw-airwake"
            cfg["centered_airwake"] = false
            continue
        elseif arg == "--ground-effect"
            cfg["enable_ground_effect"] = true
            continue
        end
        startswith(arg, "--") || error("Unknown argument format: $(arg)")
        parts = split(arg[3:end], "="; limit=2)
        length(parts) == 2 || error("Expected --key=value, got $(arg)")
        key, value = parts
        if key == "dt"
            cfg["dt"] = parse(Float64, value)
        elseif key == "tfinal"
            cfg["tfinal"] = parse(Float64, value)
        elseif key == "target-vx-ms"
            cfg["target_vx_ms"] = parse(Float64, value)
        elseif key == "ship-motion-csv"
            cfg["ship_motion_csv"] = abspath(value)
        elseif key == "airwake-csv"
            cfg["airwake_csv"] = abspath(value)
        elseif key == "output-csv"
            cfg["output_csv"] = abspath(value)
        elseif key == "metadata-txt"
            cfg["metadata_txt"] = abspath(value)
        else
            error("Unknown argument: --$(key)")
        end
    end
    return cfg
end

function load_or_trim_near_hover(target_vx_ft::Real; cache_tag::AbstractString="_paper_natogd")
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
        x0_trim = trim_data["x0_trim"]
        u0_trim = trim_data["u0_trim"]
    else
        x0_trim, u0_trim = trimmer(GenHel!, trim_x0, trim_u0, trim_xdot_targ, 0.0)
        save(trim_save_file, "x0_trim", x0_trim, "u0_trim", u0_trim)
    end
    return x0_trim, u0_trim, trim_xdot0
end

trim_only_input(_t) = zeros(4)

function write_timeseries_csv(
    path::AbstractString,
    time_s::AbstractVector{<:Real},
    state_hist::AbstractMatrix{<:Real},
    ship_series::NatoGDShipMotion.NatoGDShipMotionSeries,
    wake_series::NatoGDAirwake.NatoGDAirwakeSeries;
    centered_airwake::Bool=true,
)
    mkpath(dirname(path))
    open(path, "w") do io
        println(
            io,
            join(
                [
                    "time_s",
                    "u_body_mps",
                    "v_body_mps",
                    "w_body_mps",
                    "p_radps",
                    "q_radps",
                    "r_radps",
                    "phi_rad",
                    "theta_rad",
                    "psi_rad",
                    "x_inertial_m",
                    "y_inertial_m",
                    "z_inertial_m",
                    "ship_heave_m",
                    "ship_pitch_rad",
                    "ship_roll_rad",
                    "deck_vertical_m",
                    "deck_vertical_rate_mps",
                    "deck_lateral_m",
                    "deck_lateral_rate_mps",
                    "wake_u_raw_mps",
                    "wake_v_raw_mps",
                    "wake_w_raw_mps",
                    "wake_u_injected_mps",
                    "wake_v_injected_mps",
                    "wake_w_injected_mps",
                    "rel_y_to_deck_m",
                    "height_above_deck_m",
                ],
                ",",
            ),
        )
        for i in eachindex(time_s)
            t = float(time_s[i])
            ship = NatoGDShipMotion.ship_motion_state(ship_series, t)
            wake = NatoGDAirwake.airwake_state(wake_series, t; centered=centered_airwake)

            y_rel_m = state_hist[11, i] * SCRIPT_FT2M - ship.y_p_m
            height_agl_m = ship.h_p_m - state_hist[12, i] * SCRIPT_FT2M

            row = [
                t,
                state_hist[1, i] * SCRIPT_FT2M,
                state_hist[2, i] * SCRIPT_FT2M,
                state_hist[3, i] * SCRIPT_FT2M,
                state_hist[4, i],
                state_hist[5, i],
                state_hist[6, i],
                state_hist[7, i],
                state_hist[8, i],
                state_hist[9, i],
                state_hist[10, i] * SCRIPT_FT2M,
                state_hist[11, i] * SCRIPT_FT2M,
                state_hist[12, i] * SCRIPT_FT2M,
                ship.h_s_m,
                ship.theta_s_rad,
                ship.phi_s_rad,
                ship.h_p_m,
                ship.h_p_dot_mps,
                ship.y_p_m,
                ship.y_p_dot_mps,
                wake.u_ship_mps,
                wake.v_ship_mps,
                wake.w_ship_mps,
                wake.u_ned_mps,
                wake.v_ned_mps,
                wake.w_ned_mps,
                y_rel_m,
                height_agl_m,
            ]
            println(io, join(map(x -> @sprintf("%.9f", float(x)), row), ","))
        end
    end
end

function write_metadata(
    path::AbstractString,
    cfg::Dict{String, Any},
    ship_series::NatoGDShipMotion.NatoGDShipMotionSeries,
    wake_series::NatoGDAirwake.NatoGDAirwakeSeries,
    wake_selection::NatoGDAirwake.AirwakePointSelection,
)
    mkpath(dirname(path))
    open(path, "w") do io
        println(io, "NATO-GD near-paper open-loop reproduction")
        println(io, "dt_s = $(cfg["dt"])")
        println(io, "tfinal_s = $(cfg["tfinal"])")
        println(io, "target_vx_ms = $(cfg["target_vx_ms"])")
        println(io, "centered_airwake = $(cfg["centered_airwake"])")
        println(io, "enable_ground_effect = $(cfg["enable_ground_effect"])")
        println(io, "ship_motion_csv = $(ship_series.source_path)")
        println(io, "airwake_csv = $(wake_series.source_path)")
        println(io, "airwake_repaired_zero_samples = $(wake_series.repaired_zero_samples)")
        println(io, "airwake_selected_point_model_in = ($(wake_selection.x_model_in), $(wake_selection.y_model_in), $(wake_selection.z_model_in))")
        println(io, "airwake_selected_point_full_m = ($(wake_selection.x_full_m), $(wake_selection.y_full_m), $(wake_selection.z_full_m))")
        println(io, "airwake_selection_score_m = $(wake_selection.score_m)")
        println(io, "assumption_1 = Airwake u/v/w are treated as ship-fixed local velocity components.")
        println(io, "assumption_2 = Airwake w is assumed positive-up and is converted to a local NED-like positive-down input before injection.")
        println(io, "assumption_3 = The injected open-loop airwake is centered by default to remain closer to the paper's disturbance-only surrogate.")
        println(io, "assumption_4 = Ship landing-point motion follows the paper-compatible h_p/y_p approximation, but is driven by the NATO-GD RegularShipMotion_Hs2_Tp15_Vs15_HG0 time series.")
    end
end

function main(args::Vector{String})
    cfg = parse_args(args)

    min_trim_vx_ft = 0.01 * 1.688
    target_vx_ft = float(cfg["target_vx_ms"]) * SCRIPT_M2FT
    if abs(target_vx_ft) < min_trim_vx_ft
        target_vx_ft = target_vx_ft < 0 ? -min_trim_vx_ft : min_trim_vx_ft
    end

    global CETI_INPUT_FN = t -> zeros(4)
    global GE_ENABLED = Bool(cfg["enable_ground_effect"])
    global GE_GROUND_Z_NED = 0.0
    global GE_MIN_H_OVER_R = 0.5
    global GE_MIN_SCALE = 0.2

    ship_series = NatoGDShipMotion.load_ship_motion_series(string(cfg["ship_motion_csv"]))

    wake_selection = if cfg["airwake_csv"] === nothing
        NatoGDAirwake.default_case07_airwake_file()
    else
        x_in, y_in, z_in = NatoGDAirwake._parse_airwake_point(string(cfg["airwake_csv"]))
        NatoGDAirwake.AirwakePointSelection(
            path=abspath(string(cfg["airwake_csv"])),
            x_model_in=x_in,
            y_model_in=y_in,
            z_model_in=z_in,
            x_full_m=x_in * NatoGDAirwake.IN2M * 50.0,
            y_full_m=y_in * NatoGDAirwake.IN2M * 50.0,
            z_full_m=z_in * NatoGDAirwake.IN2M * 50.0,
            score_m=0.0,
        )
    end

    wake_series = NatoGDAirwake.load_airwake_series(wake_selection)
    global EXTERNAL_WIND_NED_FN = NatoGDAirwake.make_airwake_ned_fn(
        wake_series;
        centered=Bool(cfg["centered_airwake"]),
    )

    x0_trim, u0_trim, trim_xdot0 = load_or_trim_near_hover(target_vx_ft)
    dt = float(cfg["dt"])
    tfinal = float(cfg["tfinal"])
    state_hist, time_s = simulate(GenHel!, trim_only_input, tfinal, dt, x0_trim, trim_xdot0, u0_trim)

    write_timeseries_csv(
        string(cfg["output_csv"]),
        time_s,
        state_hist,
        ship_series,
        wake_series;
        centered_airwake=Bool(cfg["centered_airwake"]),
    )
    write_metadata(string(cfg["metadata_txt"]), cfg, ship_series, wake_series, wake_selection)

    ship0 = NatoGDShipMotion.ship_motion_state(ship_series, 0.0)
    wake0 = NatoGDAirwake.airwake_state(wake_series, 0.0; centered=Bool(cfg["centered_airwake"]))

    @printf("Wrote open-loop timeseries to %s\n", string(cfg["output_csv"]))
    @printf("Wrote metadata to %s\n", string(cfg["metadata_txt"]))
    @printf("Selected airwake point: x=%.3f in, y=%.3f in, z=%.3f in (full-scale x=%.3f m, |y|=%.3f m)\n",
        wake_selection.x_model_in, wake_selection.y_model_in, wake_selection.z_model_in,
        wake_selection.x_full_m, abs(wake_selection.y_full_m))
    @printf("Initial deck state: h_p=%.3f m, y_p=%.3f m, quiescent=%s\n",
        ship0.h_p_m, ship0.y_p_m, NatoGDShipMotion.ship_quiescent(ship0) ? "true" : "false")
    @printf("Initial injected airwake: [%.3f, %.3f, %.3f] m/s\n",
        wake0.u_ned_mps, wake0.v_ned_mps, wake0.w_ned_mps)
    return nothing
end

main(ARGS)
