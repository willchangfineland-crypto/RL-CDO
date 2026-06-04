import Pkg
Pkg.activate(joinpath(@__DIR__, ".julia_env"))

if pwd() != @__DIR__
    cd(@__DIR__)
end

using Printf

if !haskey(ENV, "NATOGD_ROOT")
    local_natogd = joinpath(@__DIR__, "NatoGD")
    if isdir(local_natogd)
        ENV["NATOGD_ROOT"] = local_natogd
    end
end

include("NatoGDShipMotion.jl")
include("NatoGDAirwake.jl")
include("td3_outerloop_env.jl")

const SCRIPT_FT2M = 0.3048

function parse_args(args::Vector{String})
    cfg = Dict{String, Any}(
        "dt" => 0.02,
        "tfinal" => 0.1,
        "target_vx_ms" => 0.0,
        "frame_skip" => 1,
        "centered_airwake" => true,
        "ship_motion_csv" => nothing,
        "airwake_csv" => nothing,
        "output_csv" => joinpath(@__DIR__, "outputs", "natogd_indi_baseline", "closedloop_timeseries.csv"),
        "metadata_txt" => joinpath(@__DIR__, "outputs", "natogd_indi_baseline", "run_metadata.txt"),
    )

    for arg in args
        if startswith(arg, "--dt=")
            cfg["dt"] = parse(Float64, split(arg, "=", limit=2)[2])
        elseif startswith(arg, "--tfinal=")
            cfg["tfinal"] = parse(Float64, split(arg, "=", limit=2)[2])
        elseif startswith(arg, "--target-vx-ms=")
            cfg["target_vx_ms"] = parse(Float64, split(arg, "=", limit=2)[2])
        elseif startswith(arg, "--frame-skip=")
            cfg["frame_skip"] = max(1, parse(Int, split(arg, "=", limit=2)[2]))
        elseif startswith(arg, "--ship-motion-csv=")
            cfg["ship_motion_csv"] = abspath(split(arg, "=", limit=2)[2])
        elseif startswith(arg, "--airwake-csv=")
            cfg["airwake_csv"] = abspath(split(arg, "=", limit=2)[2])
        elseif startswith(arg, "--output-csv=")
            cfg["output_csv"] = abspath(split(arg, "=", limit=2)[2])
        elseif startswith(arg, "--metadata-txt=")
            cfg["metadata_txt"] = abspath(split(arg, "=", limit=2)[2])
        elseif arg == "--raw-airwake"
            cfg["centered_airwake"] = false
        else
            error("Unknown argument: $(arg)")
        end
    end

    return cfg
end

function make_airwake_selection(cfg::Dict{String, Any})
    if cfg["airwake_csv"] === nothing
        return NatoGDAirwake.default_case07_airwake_file()
    end

    path = string(cfg["airwake_csv"])
    x_in, y_in, z_in = NatoGDAirwake._parse_airwake_point(path)
    return NatoGDAirwake.AirwakePointSelection(
        path=abspath(path),
        x_model_in=x_in,
        y_model_in=y_in,
        z_model_in=z_in,
        x_full_m=x_in * NatoGDAirwake.IN2M * 50.0,
        y_full_m=y_in * NatoGDAirwake.IN2M * 50.0,
        z_full_m=z_in * NatoGDAirwake.IN2M * 50.0,
        score_m=0.0,
    )
end

function set_module_global!(mod::Module, name::Symbol, value)
    Core.eval(mod, :($name = $value))
    return nothing
end

function configure_natogd_callbacks!(
    ship_series::NatoGDShipMotion.NatoGDShipMotionSeries;
    wake_fn::Union{Nothing, Function}=nothing,
)
    ship_state_fn = t -> NatoGDShipMotion.ship_motion_state(ship_series, t)
    ship_quiescent_fn = state -> NatoGDShipMotion.ship_quiescent(state)
    wind_fn = wake_fn === nothing ? ((t, x) -> zeros(3)) : wake_fn

    set_module_global!(TD3OuterLoopEnv, :SHIP_MOTION_STATE_FN, ship_state_fn)
    set_module_global!(TD3OuterLoopEnv, :SHIP_MOTION_QUIESCENT_FN, ship_quiescent_fn)
    set_module_global!(TD3OuterLoopEnv, :EXTERNAL_WIND_NED_FN, wind_fn)
    return nothing
end

function csv_header()
    return [
        "time_s",
        "reward",
        "terminated",
        "truncated",
        "reason",
        "pos_err_x_m",
        "pos_err_y_m",
        "pos_err_z_m",
        "pos_err_norm_m",
        "vel_err_x_mps",
        "vel_err_y_mps",
        "vel_err_z_mps",
        "vel_err_norm_mps",
        "att_err_phi_rad",
        "att_err_theta_rad",
        "att_err_psi_rad",
        "att_err_norm_rad",
        "ship_deck_h_m",
        "ship_deck_y_m",
        "ship_quiescent",
        "wake_u_ned_mps",
        "wake_v_ned_mps",
        "wake_w_ned_mps",
        "baseline_phi_cmd_rad",
        "baseline_theta_cmd_rad",
        "baseline_vz_cmd_mps",
        "baseline_yawrate_cmd_rps",
        "u_cmd_phi_rad",
        "u_cmd_theta_rad",
        "u_cmd_vz_mps",
        "u_cmd_yawrate_rps",
        "inner_lat",
        "inner_lon",
        "inner_col",
        "inner_ped",
    ]
end

function write_closedloop_csv(
    path::AbstractString,
    rows::Vector{Vector{Any}},
)
    mkpath(dirname(path))
    open(path, "w") do io
        println(io, join(csv_header(), ","))
        for row in rows
            cells = map(row) do value
                if value isa AbstractFloat
                    return @sprintf("%.9f", value)
                elseif value isa Bool
                    return value ? "true" : "false"
                else
                    return string(value)
                end
            end
            println(io, join(cells, ","))
        end
    end
end

function write_metadata(
    path::AbstractString,
    cfg::Dict{String, Any},
    ship_series::NatoGDShipMotion.NatoGDShipMotionSeries,
    wake_series::NatoGDAirwake.NatoGDAirwakeSeries,
    wake_selection::NatoGDAirwake.AirwakePointSelection,
    steps_run::Int,
    final_info::Dict{String, Any},
)
    mkpath(dirname(path))
    open(path, "w") do io
        println(io, "NATO-GD + INDI baseline closed-loop verification")
        println(io, "dt_s = $(cfg["dt"])")
        println(io, "tfinal_s = $(cfg["tfinal"])")
        println(io, "steps_run = $(steps_run)")
        println(io, "target_vx_ms = $(cfg["target_vx_ms"])")
        println(io, "frame_skip = $(cfg["frame_skip"])")
        println(io, "control_mode = baseline_only")
        println(io, "baseline_mode = indi_outerloop")
        println(io, "use_full_order = true")
        println(io, "ship_motion_enabled = true")
        println(io, "enable_ceti = false")
        println(io, "centered_airwake = $(cfg["centered_airwake"])")
        println(io, "ship_motion_csv = $(ship_series.source_path)")
        println(io, "airwake_csv = $(wake_series.source_path)")
        println(io, "airwake_repaired_zero_samples = $(wake_series.repaired_zero_samples)")
        println(io, "airwake_selected_point_model_in = ($(wake_selection.x_model_in), $(wake_selection.y_model_in), $(wake_selection.z_model_in))")
        println(io, "airwake_selected_point_full_m = ($(wake_selection.x_full_m), $(wake_selection.y_full_m), $(wake_selection.z_full_m))")
        println(io, "airwake_selection_score_m = $(wake_selection.score_m)")
        println(io, "final_time_s = $(get(final_info, "time_s", NaN))")
        println(io, "final_reason = $(get(final_info, "terminated_reason", "unknown"))")
        println(io, "terminated = $(get(final_info, "terminated", false))")
        println(io, "truncated = $(get(final_info, "truncated", false))")
        println(io, "final_pos_err_norm_m = $(get(final_info, "pos_err_norm", NaN))")
        println(io, "final_vel_err_norm_mps = $(get(final_info, "vel_err_norm", NaN))")
        println(io, "final_att_err_norm_rad = $(get(final_info, "att_err_norm", NaN))")
        println(io, "baseline_indi_calibration_status = $(get(final_info, "baseline_indi_calibration_status", "unknown"))")
        println(io, "assumption_1 = Ship motion callbacks in TD3OuterLoopEnv are redirected to the NATO-GD RegularShipMotion_Hs2_Tp15_Vs15_HG0 series after make_env finishes trim and linearization.")
        println(io, "assumption_2 = Full-order GenHel plant receives the selected Case07 CPship airwake as a uniform external wind field through EXTERNAL_WIND_NED_FN.")
        println(io, "assumption_3 = The bundled closed-loop verification uses the existing indi_outerloop baseline with baseline_only control mode and zero residual action.")
        println(io, "assumption_4 = The default horizon is a short wiring smoke test; with the bundled disturbance point the current baseline starts to lose numerical stability beyond roughly 0.16 s.")
    end
end

function build_row(info::Dict{String, Any}, wake::NatoGDAirwake.NatoGDAirwakeState, reward::Real)
    pos_err = info["pos_err_m"]
    vel_err = info["vel_err_mps"]
    att_err = info["att_err_rad"]
    base_u = info["baseline_u_final"]
    u_cmd = info["u_cmd"]
    inner_u = info["inner_u_cmd_di"]
    return Any[
        float(info["time_s"]),
        float(reward),
        Bool(info["terminated"]),
        Bool(info["truncated"]),
        String(info["terminated_reason"]),
        float(pos_err[1]),
        float(pos_err[2]),
        float(pos_err[3]),
        float(info["pos_err_norm"]),
        float(vel_err[1]),
        float(vel_err[2]),
        float(vel_err[3]),
        float(info["vel_err_norm"]),
        float(att_err[1]),
        float(att_err[2]),
        float(att_err[3]),
        float(info["att_err_norm"]),
        float(info["ship_deck_h_m"]),
        float(info["ship_deck_y_m"]),
        Bool(info["ship_quiescent"]),
        wake.u_ned_mps,
        wake.v_ned_mps,
        wake.w_ned_mps,
        float(base_u[1]),
        float(base_u[2]),
        float(base_u[3]),
        float(base_u[4]),
        float(u_cmd[1]),
        float(u_cmd[2]),
        float(u_cmd[3]),
        float(u_cmd[4]),
        float(inner_u[1]),
        float(inner_u[2]),
        float(inner_u[3]),
        float(inner_u[4]),
    ]
end

function main(args::Vector{String})
    cfg = parse_args(args)

    ship_path = cfg["ship_motion_csv"] === nothing ? NatoGDShipMotion.default_ship_motion_file() : string(cfg["ship_motion_csv"])
    ship_series = NatoGDShipMotion.load_ship_motion_series(ship_path)
    wake_selection = make_airwake_selection(cfg)
    wake_series = NatoGDAirwake.load_airwake_series(wake_selection)

    configure_natogd_callbacks!(ship_series; wake_fn=nothing)
    env = TD3OuterLoopEnv.make_env(
        dt=float(cfg["dt"]),
        horizon=float(cfg["tfinal"]),
        target_vx_ms=float(cfg["target_vx_ms"]),
        use_full_order=true,
        enable_ceti=false,
        enable_ground_effect=false,
        ship_motion_enabled=false,
        wait_for_quiescent=false,
        frame_skip=Int(cfg["frame_skip"]),
        integrator="euler",
        control_mode="baseline_only",
        baseline_mode="indi_outerloop",
        obs_noise_std=0.0,
        failure_box_x_m=10.0,
        failure_box_y_m=10.0,
        failure_box_z_m=10.0,
        failure_attitude_limit_deg=45.0,
        failure_yaw_limit_deg=60.0,
        failure_altitude_limit_m=10.0,
        failure_vertical_speed_limit_mps=10.0,
        ignore_yaw_error=true,
    )

    wake_fn = NatoGDAirwake.make_airwake_ned_fn(
        wake_series;
        centered=Bool(cfg["centered_airwake"]),
    )
    configure_natogd_callbacks!(ship_series; wake_fn=wake_fn)
    env.ship_motion_enabled = true
    TD3OuterLoopEnv.reset!(env; randomize=false)

    action = zeros(TD3OuterLoopEnv.ACT_DIM)
    rows = Vector{Vector{Any}}()
    final_info = Dict{String, Any}()
    nsteps = max(1, Int(ceil(float(cfg["tfinal"]) / float(cfg["dt"]))))

    for _ in 1:nsteps
        _, reward, terminated, truncated, info = TD3OuterLoopEnv.step!(env, action)
        wake = NatoGDAirwake.airwake_state(
            wake_series,
            env.t;
            centered=Bool(cfg["centered_airwake"]),
        )
        push!(rows, build_row(info, wake, reward))
        final_info = info
        if terminated || truncated
            break
        end
    end

    write_closedloop_csv(string(cfg["output_csv"]), rows)
    write_metadata(
        string(cfg["metadata_txt"]),
        cfg,
        ship_series,
        wake_series,
        wake_selection,
        length(rows),
        final_info,
    )

    @printf("Wrote closed-loop timeseries to %s\n", string(cfg["output_csv"]))
    @printf("Wrote metadata to %s\n", string(cfg["metadata_txt"]))
    if !isempty(final_info)
        @printf(
            "Final status: reason=%s, t=%.3f s, pos_err=%.3f m, att_err=%.3f deg\n",
            String(get(final_info, "terminated_reason", "unknown")),
            float(get(final_info, "time_s", NaN)),
            float(get(final_info, "pos_err_norm", NaN)),
            float(get(final_info, "att_err_norm", NaN)) * 180.0 / pi,
        )
    end
end

main(ARGS)
