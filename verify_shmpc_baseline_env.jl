import Pkg
Pkg.activate(joinpath(@__DIR__, ".julia_env"))

if pwd() != @__DIR__
    cd(@__DIR__)
end

using Printf

include("td3_outerloop_env.jl")

using .TD3OuterLoopEnv

function parse_args(args::Vector{String})
    cfg = Dict{String, Any}(
        "dt" => 0.02,
        "tfinal" => 0.6,
        "target_vx_ms" => 0.0,
        "ship_motion_enabled" => true,
        "enable_ceti" => false,
        "output_csv" => joinpath(@__DIR__, "outputs", "shmpc_env_baseline", "closedloop_timeseries.csv"),
        "metadata_txt" => joinpath(@__DIR__, "outputs", "shmpc_env_baseline", "run_metadata.txt"),
    )
    for arg in args
        if startswith(arg, "--dt=")
            cfg["dt"] = parse(Float64, split(arg, "=", limit=2)[2])
        elseif startswith(arg, "--tfinal=")
            cfg["tfinal"] = parse(Float64, split(arg, "=", limit=2)[2])
        elseif startswith(arg, "--target-vx-ms=")
            cfg["target_vx_ms"] = parse(Float64, split(arg, "=", limit=2)[2])
        elseif startswith(arg, "--output-csv=")
            cfg["output_csv"] = abspath(split(arg, "=", limit=2)[2])
        elseif startswith(arg, "--metadata-txt=")
            cfg["metadata_txt"] = abspath(split(arg, "=", limit=2)[2])
        elseif arg == "--no-ship-motion"
            cfg["ship_motion_enabled"] = false
        elseif arg == "--ceti"
            cfg["enable_ceti"] = true
        else
            error("Unknown argument: $(arg)")
        end
    end
    return cfg
end

function csv_header()
    return [
        "time_s",
        "reward",
        "terminated",
        "truncated",
        "reason",
        "pos_err_norm_m",
        "att_err_norm_rad",
        "vel_err_norm_mps",
        "shmpc_status",
        "shmpc_feasible",
        "shmpc_constraint_violation",
        "u0_pct",
        "u1_pct",
        "u2_pct",
        "u3_pct",
    ]
end

function write_csv(path::AbstractString, rows::Vector{Vector{Any}})
    mkpath(dirname(path))
    open(path, "w") do io
        println(io, join(csv_header(), ","))
        for row in rows
            vals = map(row) do v
                if v isa AbstractFloat
                    @sprintf("%.9f", v)
                elseif v isa Bool
                    v ? "true" : "false"
                else
                    string(v)
                end
            end
            println(io, join(vals, ","))
        end
    end
end

function write_metadata(path::AbstractString, cfg::Dict{String, Any}, final_info::Dict{String, Any})
    mkpath(dirname(path))
    open(path, "w") do io
        println(io, "SHMPC env baseline verification")
        println(io, "dt_s = $(cfg["dt"])")
        println(io, "tfinal_s = $(cfg["tfinal"])")
        println(io, "target_vx_ms = $(cfg["target_vx_ms"])")
        println(io, "ship_motion_enabled = $(cfg["ship_motion_enabled"])")
        println(io, "enable_ceti = $(cfg["enable_ceti"])")
        println(io, "baseline_mode = shmpc_outerloop")
        println(io, "control_mode = baseline_only")
        println(io, "notes = env-side tuned SHMPC defaults: stage_z=20, terminal=80, input=0.8, delta=40, full_range_time=1.0 s")
        println(io, "final_time_s = $(get(final_info, "time_s", NaN))")
        println(io, "final_reason = $(get(final_info, "terminated_reason", "missing"))")
        println(io, "final_pos_err_norm_m = $(get(final_info, "pos_err_norm", NaN))")
        println(io, "final_att_err_norm_rad = $(get(final_info, "att_err_norm", NaN))")
        println(io, "final_shmpc_status = $(get(final_info, "baseline_shmpc_status", "missing"))")
        println(io, "final_shmpc_feasible = $(get(final_info, "baseline_shmpc_feasible", false))")
    end
end

function main(args::Vector{String})
    cfg = parse_args(args)
    env = TD3OuterLoopEnv.make_env(
        dt=cfg["dt"],
        horizon=cfg["tfinal"],
        target_vx_ms=cfg["target_vx_ms"],
        use_full_order=true,
        frame_skip=1,
        integrator="euler",
        control_mode="baseline_only",
        baseline_mode="shmpc_outerloop",
        enable_ceti=cfg["enable_ceti"],
        ship_motion_enabled=cfg["ship_motion_enabled"],
    )
    TD3OuterLoopEnv.reset!(env; randomize=false)

    rows = Vector{Vector{Any}}()
    final_info = Dict{String, Any}()
    steps = max(1, Int(round(cfg["tfinal"] / cfg["dt"])))
    for _ in 1:steps
        _, reward, terminated, truncated, info = TD3OuterLoopEnv.step!(env, zeros(Float32, 4))
        final_info = info
        u_cmd = info["u_cmd"]
        push!(rows, Any[
            float(info["time_s"]),
            float(reward),
            Bool(terminated),
            Bool(truncated),
            String(info["terminated_reason"]),
            float(info["pos_err_norm"]),
            float(info["att_err_norm"]),
            float(info["vel_err_norm"]),
            String(info["baseline_shmpc_status"]),
            Bool(info["baseline_shmpc_feasible"]),
            float(info["baseline_shmpc_constraint_violation"]),
            float(u_cmd[1]),
            float(u_cmd[2]),
            float(u_cmd[3]),
            float(u_cmd[4]),
        ])
        if terminated || truncated
            break
        end
    end

    write_csv(cfg["output_csv"], rows)
    write_metadata(cfg["metadata_txt"], cfg, final_info)

    println("final_time_s=$(get(final_info, "time_s", NaN))")
    println("final_reason=$(get(final_info, "terminated_reason", "missing"))")
    println("final_pos_err_norm_m=$(get(final_info, "pos_err_norm", NaN))")
    println("final_att_err_norm_rad=$(get(final_info, "att_err_norm", NaN))")
    println("final_shmpc_status=$(get(final_info, "baseline_shmpc_status", "missing"))")
    println("final_shmpc_feasible=$(get(final_info, "baseline_shmpc_feasible", false))")
end

main(ARGS)
