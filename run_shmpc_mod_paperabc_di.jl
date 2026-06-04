const MODPAPER_INVOCATION_DIR = pwd()

if pwd() != @__DIR__
    cd(@__DIR__)
end

using LinearAlgebra
using Printf
using Statistics
using JLD

include("run_shmpc_case_ab.jl")
include("Outerloop_DI.jl")
include("GenHel_DI.jl")
include("shmpc_modified_core.jl")

const MODPAPER_OUTPUT_DIR = joinpath(@__DIR__, "outputs", "shmpc_mod_paperabc_di")
const MODPAPER_NX = 13
const MODPAPER_NU = 3
const MODPAPER_EXTRA_Y = 3
const MODPAPER_NY = MODPAPER_NX + MODPAPER_EXTRA_Y
const MODPAPER_NDISTATES = 11
const NDISTATES = MODPAPER_NDISTATES

const IDX_PX = 1
const IDX_VX = 2
const IDX_ARX = 3
const IDX_JRX = 4
const IDX_DBARX = 5
const IDX_PY = 6
const IDX_VY = 7
const IDX_ARY = 8
const IDX_JRY = 9
const IDX_DBARY = 10
const IDX_H = 11
const IDX_VUP = 12
const IDX_DBARZ = 13

Base.@kwdef mutable struct ModPaperCaseConfig
    case_name::String
    dt_s::Float64 = 0.02
    maneuver_steps::Int = 495
    touchdown_steps::Int = 50
    block_count::Int = 17
    ship_speed_mps::Float64 = 5.0
    mean_wind_mps::Float64 = 8.0
    wind_from_deg::Float64 = 30.0
    trim_speed_mps::Float64 = 5.0
    touchdown_plane_offset_m::Float64 = 0.90
    touchdown_vdown_mps::Float64 = 0.70
    horiz_acc_limit_mps2::Float64 = 9.81 * tan(10.0 * D2R)
    vert_acc_limit_mps2::Float64 = 4.5
    omega_phi::Float64 = 1 / 0.2857142857142857
    omega_theta::Float64 = 1 / 0.2222222222222222
    zeta_phi::Float64 = 1.0
    zeta_theta::Float64 = 1.0
    dbar_alpha::Float64 = 0.03
    observer_alpha::Float64 = 0.45
    collective_accel_to_pct::Float64 = 3.0
    z0_radius::Vector{Float64} = zeros(MODPAPER_NX)
    z0_penalty_diag::Vector{Float64} = [5.0, 2.0, 1.0, 0.2, 0.1, 5.0, 2.0, 1.0, 0.2, 0.1, 8.0, 3.0, 0.1]
    q_stage_diag::Vector{Float64} = [0.02, 0.05, 0.02, 0.002, 0.0, 0.02, 0.05, 0.02, 0.002, 0.0, 0.10, 0.20, 0.0]
    q_terminal_diag::Vector{Float64} = [40.0, 20.0, 5.0, 0.5, 0.0, 40.0, 20.0, 5.0, 0.5, 0.0, 120.0, 80.0, 0.0]
    r_input_diag::Vector{Float64} = [0.20, 0.20, 0.12]
    r_delta_diag::Vector{Float64} = [1.0, 1.0, 0.8]
    slack_quad_weight::Float64 = 1.0e5
    slack_linear_weight::Float64 = 2.0e2
    terminal_xy_tol_m::Float64 = 0.80
    terminal_h_tol_m::Float64 = 0.60
    terminal_vxy_tol_mps::Float64 = 2.50
    terminal_vup_tol_mps::Float64 = 0.60
    terminal_ar_tol_mps2::Float64 = 1.2
    terminal_j_tol_mps3::Float64 = 4.0
    vrs_gamma::Float64 = 0.15
    vrs_b::Float64 = 0.75
    acc_height_gamma::Float64 = 0.06
    output_dir::String = MODPAPER_OUTPUT_DIR
end

Base.@kwdef mutable struct ModPaperModel
    x_trim::Vector{Float64}
    u_trim_pct::Vector{Float64}
    trim_xdot::Vector{Float64}
    trim_phi::Float64
    trim_theta::Float64
    Dx::Float64
    Dy::Float64
    Dz::Float64
    Ac::Matrix{Float64}
    Bc::Matrix{Float64}
    Wc::Matrix{Float64}
    Ad::Matrix{Float64}
    Bd::Matrix{Float64}
    Wd::Matrix{Float64}
    Cd::Matrix{Float64}
    problem::SHMPCProblem
end

Base.@kwdef mutable struct ModPaperRuntime
    x_refdyn::Vector{Float64}
    s_obs::Vector{Float64}
    dbar_est::Vector{Float64}
    dvar_est::Vector{Float64}
    u_prev_acc::Vector{Float64}
    z_nom_prev::Vector{Float64}
    xhat_prev::Vector{Float64}
    touchdown_started::Bool = false
    touchdown_index::Int = 0
    touchdown_time_s::Float64 = NaN
    touchdown_metrics::Dict{String, Float64} = Dict{String, Float64}()
end

function modpaper_default_case(case_name::AbstractString)
    key = lowercase(String(case_name))
    if key == "a"
        return ModPaperCaseConfig(case_name="a")
    elseif key == "b"
        return ModPaperCaseConfig(case_name="b")
    elseif key == "c"
        return ModPaperCaseConfig(case_name="c")
    end
    error("Unknown case $(case_name). Use a, b, c or all.")
end

function modpaper_case_start_rel_m(cfg::ModPaperCaseConfig)
    if cfg.case_name == "a"
        return [-30.0, 0.0, 30.0]
    elseif cfg.case_name == "b"
        return [-15.0, -10.0, 25.0]
    end
    return [0.0, -15.0, 20.0]
end

function modpaper_parse_args(args::Vector{String})
    case_names = ["a", "b", "c"]
    overrides = Dict{String, String}()
    for arg in args
        startswith(arg, "--") || error("Expected --key=value, got $(arg)")
        parts = split(arg[3:end], "="; limit=2)
        length(parts) == 2 || error("Expected --key=value, got $(arg)")
        key, value = parts
        if key == "case"
            val = lowercase(value)
            if val == "all"
                case_names = ["a", "b", "c"]
            elseif val in ("a", "b", "c")
                case_names = [val]
            else
                error("Unknown case $(value)")
            end
        else
            overrides[key] = value
        end
    end
    cfgs = ModPaperCaseConfig[]
    for case_name in case_names
        cfg = modpaper_default_case(case_name)
        for (key, value) in overrides
            if key == "output-dir"
                cfg.output_dir = isabspath(value) ? value : abspath(joinpath(MODPAPER_INVOCATION_DIR, value))
            elseif key == "block-count"
                cfg.block_count = parse(Int, value)
            elseif key == "maneuver-steps"
                cfg.maneuver_steps = parse(Int, value)
            elseif key == "touchdown-steps"
                cfg.touchdown_steps = parse(Int, value)
            elseif key == "mean-wind-mps"
                cfg.mean_wind_mps = parse(Float64, value)
            else
                error("Unknown argument --$(key)")
            end
        end
        push!(cfgs, cfg)
    end
    return cfgs
end

function modpaper_load_di_params!()
    if isdefined(@__MODULE__, :MODPAPER_DI_PARAMS_LOADED) && MODPAPER_DI_PARAMS_LOADED
        return nothing
    end
    di_path = joinpath(@__DIR__, "DI.jld")
    global k_lat = load(di_path, "k_lat")
    global k_lon = load(di_path, "k_lon")
    global k_ped = load(di_path, "k_ped")
    global kp_roll = load(di_path, "kp_roll")
    global ki_roll = load(di_path, "ki_roll")
    global kp_pitch = load(di_path, "kp_pitch")
    global ki_pitch = load(di_path, "ki_pitch")
    global kp_yaw = load(di_path, "kp_yaw")
    global ki_yaw = load(di_path, "ki_yaw")
    global var"τ_p" = load(di_path, "tau_p")
    global var"τ_q" = load(di_path, "tau_q")
    global var"τ_r" = load(di_path, "tau_r")
    global var"τ_u" = load(di_path, "tau_u")
    global 蟿_p = load(di_path, "tau_p")
    global 蟿_q = load(di_path, "tau_q")
    global 蟿_r = load(di_path, "tau_r")
    global 蟿_u = load(di_path, "tau_u")
    global tau_p_trace = load(di_path, "tau_p")
    global tau_q_trace = load(di_path, "tau_q")
    global tau_r_trace = load(di_path, "tau_r")
    global tau_u_trace = load(di_path, "tau_u")
    global CATAB = load(di_path, "CATAB")
    global CBinvTAB = load(di_path, "CBinvTAB")
    global 蟿_p = load(di_path, "tau_p")
    global 蟿_q = load(di_path, "tau_q")
    global 蟿_r = load(di_path, "tau_r")
    global 蟿_u = load(di_path, "tau_u")
    global MODPAPER_DI_PARAMS_LOADED = true
    return nothing
end

function modpaper_body_to_inertial_mps(body_mps::AbstractVector{<:Real}, phi::Real, theta::Real, psi::Real)
    cphi = cos(phi); sphi = sin(phi)
    cth = cos(theta); sth = sin(theta)
    cpsi = cos(psi); spsi = sin(psi)
    Rbi = [
        cth * cpsi  sphi * sth * cpsi - cphi * spsi  cphi * sth * cpsi + sphi * spsi;
        cth * spsi  sphi * sth * spsi + cphi * cpsi  cphi * sth * spsi - sphi * cpsi;
        -sth        sphi * cth                         cphi * cth
    ]
    return Rbi * collect(float.(body_mps))
end

function modpaper_find_touchdown_time(cfg::ModPaperCaseConfig)
    t_nom = cfg.maneuver_steps * cfg.dt_s
    for k in 0:cfg.touchdown_steps
        t = t_nom + k * cfg.dt_s
        if ShipDeckMotion.ship_quiescent(ShipDeckMotion.ship_motion_state(t))
            return t
        end
    end
    return t_nom
end

function modpaper_target_state_abs(cfg::ModPaperCaseConfig, t::Real, touchdown_time_s::Real)
    ship = ShipDeckMotion.ship_motion_state(t)
    x_target = cfg.ship_speed_mps * (t - touchdown_time_s)
    y_target = ship.y_p_m
    z_deck_ned = -ship.h_p_m
    z_plane_ned = z_deck_ned - cfg.touchdown_plane_offset_m
    z_plane_dot_ned = -ship.h_p_dot_mps
    return (
        ship=ship,
        x_target=x_target,
        y_target=y_target,
        z_deck_ned=z_deck_ned,
        z_plane_ned=z_plane_ned,
        z_plane_dot_ned=z_plane_dot_ned,
        vx_target=cfg.ship_speed_mps,
        vy_target=ship.y_p_dot_mps,
        vz_target_ned=z_plane_dot_ned,
    )
end

function modpaper_state_rel_from_full(x_abs::AbstractVector{<:Real}, cfg::ModPaperCaseConfig, touchdown_time_s::Real, t::Real)
    target = modpaper_target_state_abs(cfg, t, touchdown_time_s)
    y_abs = shmpc_output_from_state_si(x_abs)
    vel_ned = modpaper_body_to_inertial_mps(y_abs[1:3], x_abs[7], x_abs[8], x_abs[9])
    return (
        px=y_abs[4] - target.x_target,
        py=y_abs[5] - target.y_target,
        h=target.z_plane_ned - y_abs[6],
        vx=vel_ned[1] - target.vx_target,
        vy=vel_ned[2] - target.vy_target,
        vup=target.z_plane_dot_ned - vel_ned[3],
        ship=target.ship,
        y_abs=y_abs,
        vel_ned=vel_ned,
        target=target,
    )
end

function modpaper_wind_ned_fn(cfg::ModPaperCaseConfig)
    angle = cfg.wind_from_deg * D2R
    # Headwind from 30 deg: project against +x ship heading with positive east component.
    wind_n = -cfg.mean_wind_mps * cos(angle)
    wind_e = cfg.mean_wind_mps * sin(angle)
    return (t, x) -> [wind_n, wind_e, 0.0]
end

function modpaper_build_model(cfg::ModPaperCaseConfig)
    modpaper_load_di_params!()
    target_vx_ft = cfg.trim_speed_mps * CASEAB_M2FT
    x_trim, u_trim_pct, trim_xdot = shmpc_load_or_trim(target_vx_ft; cache_tag="_shmpc_modpaper_trim")
    A_pct, _ = linearize(GenHel!, x_trim, u_trim_pct, trim_xdot, 0.0)
    Dx = max(0.05, -float(A_pct[1, 1]))
    Dy = max(0.05, -float(A_pct[2, 2]))
    Dz = max(0.05, -float(A_pct[3, 3]))

    Ac = zeros(MODPAPER_NX, MODPAPER_NX)
    Bc = zeros(MODPAPER_NX, MODPAPER_NU)
    Wc = zeros(MODPAPER_NX, 3)

    Ac[IDX_PX, IDX_VX] = 1.0
    Ac[IDX_VX, IDX_VX] = -Dx
    Ac[IDX_VX, IDX_ARX] = 1.0
    Ac[IDX_VX, IDX_DBARX] = 1.0
    Ac[IDX_ARX, IDX_JRX] = 1.0
    Ac[IDX_JRX, IDX_ARX] = -2.0 * cfg.omega_theta * cfg.zeta_theta
    Ac[IDX_JRX, IDX_JRX] = -cfg.omega_theta^2
    Bc[IDX_JRX, 1] = 2.0 * cfg.omega_theta * cfg.zeta_theta
    Wc[IDX_VX, 1] = 1.0

    Ac[IDX_PY, IDX_VY] = 1.0
    Ac[IDX_VY, IDX_VY] = -Dy
    Ac[IDX_VY, IDX_ARY] = 1.0
    Ac[IDX_VY, IDX_DBARY] = 1.0
    Ac[IDX_ARY, IDX_JRY] = 1.0
    Ac[IDX_JRY, IDX_ARY] = -2.0 * cfg.omega_phi * cfg.zeta_phi
    Ac[IDX_JRY, IDX_JRY] = -cfg.omega_phi^2
    Bc[IDX_JRY, 2] = 2.0 * cfg.omega_phi * cfg.zeta_phi
    Wc[IDX_VY, 2] = 1.0

    Ac[IDX_H, IDX_VUP] = 1.0
    Ac[IDX_VUP, IDX_VUP] = -Dz
    Ac[IDX_VUP, IDX_DBARZ] = 1.0
    Bc[IDX_VUP, 3] = 1.0
    Wc[IDX_VUP, 3] = 1.0

    Ad, Bd = shmpc_discretize_zoh(Ac, Bc, cfg.dt_s)
    nx = size(Ac, 1)
    nu = size(Bc, 2)
    sysc = ss(Ac, Wc, zeros(1, nx), zeros(1, 3))
    sysd = c2d(sysc, cfg.dt_s)
    Wd = Matrix(sysd.B)

    Cd = zeros(MODPAPER_NY, MODPAPER_NX)
    Cd[1:MODPAPER_NX, 1:MODPAPER_NX] .= Matrix{Float64}(I, MODPAPER_NX, MODPAPER_NX)
    Cd[MODPAPER_NX + 1, IDX_ARX] = 1.0
    Cd[MODPAPER_NX + 1, IDX_H] = -cfg.acc_height_gamma
    Cd[MODPAPER_NX + 2, IDX_ARY] = 1.0
    Cd[MODPAPER_NX + 2, IDX_H] = -cfg.acc_height_gamma
    Cd[MODPAPER_NX + 3, IDX_VX] = cfg.vrs_gamma
    Cd[MODPAPER_NX + 3, IDX_VUP] = 1.0

    q_stage = vcat(cfg.q_stage_diag, zeros(MODPAPER_EXTRA_Y))
    q_terminal = vcat(cfg.q_terminal_diag, zeros(MODPAPER_EXTRA_Y))
    problem = SHMPCProblem(
        Ad=Ad,
        Bd=Bd,
        Cd=Cd,
        weights=SHMPCWeights(
            q_stage_diag=q_stage,
            q_terminal_diag=q_terminal,
            r_input_diag=cfg.r_input_diag,
            r_delta_diag=cfg.r_delta_diag,
        ),
        max_horizon_steps=cfg.maneuver_steps,
        solver=SHMPCSolverConfig(verbose=false, max_iter=400, regularization=1.0e-8, warm_start=false),
    )
    return ModPaperModel(
        x_trim=collect(float.(x_trim)),
        u_trim_pct=collect(float.(u_trim_pct)),
        trim_xdot=collect(float.(trim_xdot)),
        trim_phi=float(x_trim[7]),
        trim_theta=float(x_trim[8]),
        Dx=Dx, Dy=Dy, Dz=Dz,
        Ac=Ac, Bc=Bc, Wc=Wc,
        Ad=Ad, Bd=Bd, Wd=Wd, Cd=Cd,
        problem=problem,
    )
end

function modpaper_runtime(model::ModPaperModel)
    return ModPaperRuntime(
        x_refdyn=zeros(4),
        s_obs=zeros(3),
        dbar_est=zeros(3),
        dvar_est=zeros(3),
        u_prev_acc=zeros(3),
        z_nom_prev=zeros(MODPAPER_NX),
        xhat_prev=zeros(MODPAPER_NX),
    )
end

function modpaper_l_gain()
    L = zeros(3, MODPAPER_NX)
    L[1, IDX_VX] = 0.45
    L[2, IDX_VY] = 0.45
    L[3, IDX_VUP] = 0.45
    return L
end

function modpaper_aw_from_LW(L::AbstractMatrix{<:Real}, Wd::AbstractMatrix{<:Real})
    return Matrix{Float64}(I, 3, 3) .- L * Wd
end

function modpaper_update_refdyn!(rt::ModPaperRuntime, cfg::ModPaperCaseConfig, a_c::AbstractVector{<:Real})
    ax = float(a_c[1]); ay = float(a_c[2])
    arx, jrx, ary, jry = rt.x_refdyn
    arx_dot = jrx
    jrx_dot = -cfg.omega_theta^2 * jrx - 2.0 * cfg.omega_theta * cfg.zeta_theta * (arx - ax)
    ary_dot = jry
    jry_dot = -cfg.omega_phi^2 * jry - 2.0 * cfg.omega_phi * cfg.zeta_phi * (ary - ay)
    rt.x_refdyn .+= cfg.dt_s .* [arx_dot, jrx_dot, ary_dot, jry_dot]
    return nothing
end

function modpaper_build_xhat(rt::ModPaperRuntime, rel_now)
    x = zeros(MODPAPER_NX)
    x[IDX_PX] = rel_now.px
    x[IDX_VX] = rel_now.vx
    x[IDX_ARX] = rt.x_refdyn[1]
    x[IDX_JRX] = rt.x_refdyn[2]
    x[IDX_DBARX] = rt.dbar_est[1]
    x[IDX_PY] = rel_now.py
    x[IDX_VY] = rel_now.vy
    x[IDX_ARY] = rt.x_refdyn[3]
    x[IDX_JRY] = rt.x_refdyn[4]
    x[IDX_DBARY] = rt.dbar_est[2]
    x[IDX_H] = rel_now.h
    x[IDX_VUP] = rel_now.vup
    x[IDX_DBARZ] = rt.dbar_est[3]
    return x
end

function modpaper_update_disturbance_estimates!(
    rt::ModPaperRuntime,
    model::ModPaperModel,
    cfg::ModPaperCaseConfig,
    xhat::AbstractVector{<:Real},
    u_applied::AbstractVector{<:Real},
    xhat_prev::AbstractVector{<:Real},
)
    if !all(isfinite, xhat_prev) || norm(xhat_prev) == 0.0
        return nothing
    end
    vdot_meas = [
        (float(xhat[IDX_VX]) - float(xhat_prev[IDX_VX])) / cfg.dt_s,
        (float(xhat[IDX_VY]) - float(xhat_prev[IDX_VY])) / cfg.dt_s,
        (float(xhat[IDX_VUP]) - float(xhat_prev[IDX_VUP])) / cfg.dt_s,
    ]
    a_model = [
        float(xhat[IDX_ARX]) - model.Dx * float(xhat[IDX_VX]) + float(xhat[IDX_DBARX]),
        float(xhat[IDX_ARY]) - model.Dy * float(xhat[IDX_VY]) + float(xhat[IDX_DBARY]),
        float(u_applied[3]) - model.Dz * float(xhat[IDX_VUP]) + float(xhat[IDX_DBARZ]),
    ]
    d_total = vdot_meas .- a_model

    L = modpaper_l_gain()
    A_W = modpaper_aw_from_LW(L, model.Wd)
    rt.s_obs .= A_W * rt.s_obs .- L * ((model.Ad - Matrix{Float64}(I, MODPAPER_NX, MODPAPER_NX)) * collect(float.(xhat_prev)) + model.Bd * collect(float.(u_applied)) + model.Wd * (L * collect(float.(xhat_prev))))
    rt.dvar_est .= rt.s_obs .+ L * collect(float.(xhat))

    dbar_target = d_total .- rt.dvar_est
    rt.dbar_est .= (1.0 - cfg.dbar_alpha) .* rt.dbar_est .+ cfg.dbar_alpha .* dbar_target
    return nothing
end

function modpaper_reference_and_bounds(cfg::ModPaperCaseConfig, xhat::AbstractVector{<:Real}, H::Integer)
    y_ref = zeros(MODPAPER_NY, H)
    u_ref = zeros(MODPAPER_NU, H)

    u_min, u_max = modpaper_input_limits(cfg)
    du_step = [0.8, 0.8, 1.2]
    y_min = fill(-Inf, MODPAPER_NY)
    y_max = fill(Inf, MODPAPER_NY)
    y_min[IDX_H] = 0.0
    y_max[MODPAPER_NX + 1] = cfg.horiz_acc_limit_mps2
    y_max[MODPAPER_NX + 2] = cfg.horiz_acc_limit_mps2
    y_max[MODPAPER_NX + 3] = cfg.vrs_b
    bounds = shmpc_uniform_bounds(
        u_min, u_max, -du_step, du_step, y_min, y_max, H;
        soften_y_min=falses(MODPAPER_NY),
        soften_y_max=falses(MODPAPER_NY),
        slack_quad_weight=cfg.slack_quad_weight,
        slack_linear_weight=cfg.slack_linear_weight,
    )
    # Terminal entry box before touchdown stage.
    bounds.y_min[IDX_PX, H] = -cfg.terminal_xy_tol_m
    bounds.y_max[IDX_PX, H] = cfg.terminal_xy_tol_m
    bounds.y_min[IDX_PY, H] = -cfg.terminal_xy_tol_m
    bounds.y_max[IDX_PY, H] = cfg.terminal_xy_tol_m
    bounds.y_min[IDX_H, H] = 0.20
    bounds.y_max[IDX_H, H] = cfg.terminal_h_tol_m
    bounds.y_min[IDX_VX, H] = -cfg.terminal_vxy_tol_mps
    bounds.y_max[IDX_VX, H] = cfg.terminal_vxy_tol_mps
    bounds.y_min[IDX_VY, H] = -cfg.terminal_vxy_tol_mps
    bounds.y_max[IDX_VY, H] = cfg.terminal_vxy_tol_mps
    bounds.y_min[IDX_VUP, H] = -(cfg.touchdown_vdown_mps + cfg.terminal_vup_tol_mps)
    bounds.y_max[IDX_VUP, H] = 0.0
    bounds.y_min[IDX_ARX, H] = -cfg.terminal_ar_tol_mps2
    bounds.y_max[IDX_ARX, H] = cfg.terminal_ar_tol_mps2
    bounds.y_min[IDX_ARY, H] = -cfg.terminal_ar_tol_mps2
    bounds.y_max[IDX_ARY, H] = cfg.terminal_ar_tol_mps2
    bounds.y_min[IDX_JRX, H] = -cfg.terminal_j_tol_mps3
    bounds.y_max[IDX_JRX, H] = cfg.terminal_j_tol_mps3
    bounds.y_min[IDX_JRY, H] = -cfg.terminal_j_tol_mps3
    bounds.y_max[IDX_JRY, H] = cfg.terminal_j_tol_mps3
    return SHMPCReference(y_ref=y_ref, u_ref=u_ref), bounds
end

function modpaper_input_limits(cfg::ModPaperCaseConfig)
    u_min = [-cfg.horiz_acc_limit_mps2, -cfg.horiz_acc_limit_mps2, -cfg.vert_acc_limit_mps2]
    u_max = [ cfg.horiz_acc_limit_mps2,  cfg.horiz_acc_limit_mps2,  cfg.vert_acc_limit_mps2]
    return u_min, u_max
end

function modpaper_clip_accel(cfg::ModPaperCaseConfig, u::AbstractVector{<:Real})
    u_min, u_max = modpaper_input_limits(cfg)
    return clamp.(collect(float.(u)), u_min, u_max)
end

function modpaper_k_ancillary()
    Ka = 0.5
    K = zeros(3, MODPAPER_NX)
    K[1, IDX_PX:IDX_DBARX] .= [0.6, 1.4, Ka, 0.0, Ka]
    K[2, IDX_PY:IDX_DBARY] .= [0.4, 1.0, Ka, 0.0, Ka]
    K[3, IDX_H:IDX_DBARZ] .= [2.0, 3.0, 0.0]
    return K
end

function modpaper_kd_ancillary()
    Ka = 0.5
    return Diagonal([1.0 + Ka, 1.0 + Ka, 1.0])
end

function modpaper_acc_to_outer_cmd(a_c::AbstractVector{<:Real}, rel_vup_nom::Real, rel_now, model::ModPaperModel)
    acx = float(a_c[1]); acy = float(a_c[2]); acz = float(a_c[3])
    g = 9.81
    T = sqrt(max(acx^2 + acy^2 + (g - acz)^2, 1.0e-9))
    theta_delta = atan(-acx, g - acz)
    phi_delta = asin(clamp(acy / T, -0.99, 0.99))
    phi_cmd = clamp(model.trim_phi + phi_delta, model.trim_phi - 10.0 * D2R, model.trim_phi + 10.0 * D2R)
    theta_cmd = clamp(model.trim_theta + theta_delta, model.trim_theta - 10.0 * D2R, model.trim_theta + 10.0 * D2R)
    vz_cmd_ned = rel_now.target.vz_target_ned - float(rel_vup_nom)
    return [phi_cmd, theta_cmd, vz_cmd_ned, 0.0]
end

function modpaper_outer_to_genhel_di_u(
    x_full::AbstractVector{<:Real},
    outer_cmd::AbstractVector{<:Real},
    model::ModPaperModel,
    cfg::ModPaperCaseConfig,
    vz_ned_mps::Real,
)
    inner_state = (
        phi = float(x_full[7]),
        theta = float(x_full[8]),
        vz = float(vz_ned_mps),
    )
    delta_cmd = innerloop_uol_to_udelta(inner_state, collect(float.(outer_cmd)))
    u_abs = copy(model.u_trim_pct)
    u_abs[1] = float(x_full[NSTATES + 7]) + float(delta_cmd[1])
    u_abs[2] = float(x_full[NSTATES + 8]) + float(delta_cmd[2])
    u_abs[3] = float(model.u_trim_pct[3]) + cfg.collective_accel_to_pct * float(delta_cmd[3])
    u_abs[4] = float(x_full[NSTATES + 9]) + float(delta_cmd[4])
    return clamp.(u_abs, 0.0, 100.0)
end

function modpaper_td_input(z::AbstractVector{<:Real}, cfg::ModPaperCaseConfig)
    Ka = 0.5
    zr = zeros(MODPAPER_NX)
    zr[IDX_VUP] = -cfg.touchdown_vdown_mps
    u = zeros(3)
    u[1] = -dot([0.6, 1.4, Ka, 0.0, Ka], z[IDX_PX:IDX_DBARX] .- zr[IDX_PX:IDX_DBARX])
    u[2] = -dot([0.4, 1.0, Ka, 0.0, Ka], z[IDX_PY:IDX_DBARY] .- zr[IDX_PY:IDX_DBARY])
    u[3] = -dot([2.0, 3.0, 0.0], z[IDX_H:IDX_DBARZ] .- zr[IDX_H:IDX_DBARZ])
    return u
end

function modpaper_td_propagate_nominal(z::AbstractVector{<:Real}, u_td::AbstractVector{<:Real}, model::ModPaperModel)
    return model.Ad * collect(float.(z)) .+ model.Bd * collect(float.(u_td))
end

function modpaper_initial_state_full(model::ModPaperModel, cfg::ModPaperCaseConfig, touchdown_time_s::Real)
    rel0 = modpaper_case_start_rel_m(cfg)
    target0 = modpaper_target_state_abs(cfg, 0.0, touchdown_time_s)
    x0 = copy(model.x_trim)
    x0[10] = (target0.x_target + rel0[1]) * CASEAB_M2FT
    x0[11] = (target0.y_target + rel0[2]) * CASEAB_M2FT
    x0[12] = (target0.z_plane_ned - rel0[3]) * CASEAB_M2FT
    return [x0; zeros(6); model.u_trim_pct[1]; model.u_trim_pct[2]; model.u_trim_pct[4]; 0.0; 0.0]
end

function modpaper_touchdown_metrics(rel_now, x_abs::AbstractVector{<:Real})
    ship = rel_now.ship
    phi_rel = (x_abs[7] - ship.phi_s_rad) * R2D
    theta_rel = (x_abs[8] - ship.theta_s_rad) * R2D
    p_h = hypot(rel_now.px, rel_now.py)
    v_h = hypot(rel_now.vx, rel_now.vy)
    v_down = -rel_now.vup
    return Dict(
        "abs_delta_phi_deg" => abs(phi_rel),
        "abs_delta_theta_deg" => abs(theta_rel),
        "abs_delta_p_h_m" => abs(p_h),
        "abs_delta_v_h_mps" => abs(v_h),
        "abs_delta_v_z_mps" => abs(v_down),
    )
end

function run_modpaper_case(cfg::ModPaperCaseConfig)
    mkpath(cfg.output_dir)
    model = modpaper_build_model(cfg)
    touchdown_time_s = modpaper_find_touchdown_time(cfg)
    runtime = modpaper_runtime(model)
    Kanc = modpaper_k_ancillary()
    Kdanc = modpaper_kd_ancillary()
    cache = SHMPCModifiedCache(
        problem=model.problem,
        cfg=SHMPCModifiedSolverConfig(
            block_count=cfg.block_count,
            z0_radius=cfg.z0_radius,
            z0_penalty_diag=cfg.z0_penalty_diag,
        ),
    )

    global CETI_INPUT_FN = t -> zeros(4)
    global EXTERNAL_WIND_NED_FN = modpaper_wind_ned_fn(cfg)
    global GE_ENABLED = false
    global GE_GROUND_Z_NED = 0.0
    global GE_MIN_H_OVER_R = 0.5
    global GE_MIN_SCALE = 0.2

    total_steps = cfg.maneuver_steps + cfg.touchdown_steps
    times = collect(0.0:cfg.dt_s:(total_steps * cfg.dt_s))
    x = modpaper_initial_state_full(model, cfg, touchdown_time_s)
    xdot = zeros(length(x))
    u_prev_ctrl = zeros(4)
    theta_cmd_hist = zeros(4, total_steps + 1)
    acc_cmd_hist = zeros(3, total_steps + 1)
    state_hist = zeros(length(x), total_steps + 1)
    rel_hist = zeros(6, total_steps + 1)
    solver_status = fill("stage_init", total_steps + 1)
    solver_feasible = falses(total_steps + 1)
    solver_time_s = fill(NaN, total_steps + 1)
    phase_hist = fill("mpc", total_steps + 1)
    failed_reason = "time_limit"

    rel0 = modpaper_state_rel_from_full(x[1:NSTATES], cfg, touchdown_time_s, 0.0)
    runtime.xhat_prev .= modpaper_build_xhat(runtime, rel0)
    runtime.z_nom_prev .= runtime.xhat_prev
    state_hist[:, 1] .= x
    rel_hist[:, 1] .= [rel0.px, rel0.py, rel0.h, rel0.vx, rel0.vy, rel0.vup]
    solver_feasible[1] = true

    for k in 1:total_steps
        t_now = times[k]
        rel_now = modpaper_state_rel_from_full(x[1:NSTATES], cfg, touchdown_time_s, t_now)
        xhat = modpaper_build_xhat(runtime, rel_now)
        if k > 1
            modpaper_update_disturbance_estimates!(runtime, model, cfg, xhat, runtime.u_prev_acc, runtime.xhat_prev)
            xhat = modpaper_build_xhat(runtime, rel_now)
        end

        if k <= cfg.maneuver_steps
            H = cfg.maneuver_steps - k + 1
            ref, bounds = modpaper_reference_and_bounds(cfg, xhat, H)
            result = shmpc_modified_solve!(cache, xhat, runtime.u_prev_acc, ref, bounds)
            z_nom = result.feasible ? collect(float.(result.z0[1:MODPAPER_NX])) : copy(runtime.z_nom_prev)
            v_nom = result.feasible ? collect(float.(result.u_sequence[:, 1])) : copy(runtime.u_prev_acc)
            u_acc_raw = v_nom .- Kanc * (xhat .- z_nom) .- Matrix(Kdanc) * runtime.dvar_est
            u_acc = result.feasible ? modpaper_clip_accel(cfg, u_acc_raw) : modpaper_clip_accel(cfg, runtime.u_prev_acc)
            solver_status[k] = result.termination_status
            solver_feasible[k] = result.feasible
            solver_time_s[k] = result.solve_time_s
            runtime.z_nom_prev .= z_nom
            runtime.u_prev_acc .= u_acc
            phase_hist[k] = "mpc"
        else
            if !runtime.touchdown_started
                runtime.touchdown_started = true
                runtime.touchdown_index = k
            end
            v_nom = modpaper_td_input(runtime.z_nom_prev, cfg)
            runtime.z_nom_prev .= modpaper_td_propagate_nominal(runtime.z_nom_prev, v_nom, model)
            u_acc = modpaper_clip_accel(cfg, v_nom .- Kanc * (xhat .- runtime.z_nom_prev) .- Matrix(Kdanc) * runtime.dvar_est)
            solver_status[k] = "TD_STAGE"
            solver_feasible[k] = true
            solver_time_s[k] = 0.0
            runtime.u_prev_acc .= u_acc
            phase_hist[k] = "td"
        end

        modpaper_update_refdyn!(runtime, cfg, runtime.u_prev_acc)
        outer_cmd = modpaper_acc_to_outer_cmd(runtime.u_prev_acc, runtime.z_nom_prev[IDX_VUP], rel_now, model)
        u_ctrl = modpaper_outer_to_genhel_di_u(x, outer_cmd, model, cfg, rel_now.vel_ned[3])
        theta_cmd_hist[:, k] .= outer_cmd
        acc_cmd_hist[:, k] .= runtime.u_prev_acc

        try
            finp_step = _t -> u_ctrl
            fdyn = (dx_local, x_local, u_local, t_local) -> vec(GenHel_DI!(dx_local, x_local, u_local, t_local))
            x_next, xdot_next = rk4(fdyn, finp_step, t_now, cfg.dt_s, xdot, x, zeros(4))
            if any(!isfinite, x_next)
                failed_reason = "non_finite_state"
                solver_status[k + 1] = "aborted_non_finite"
                break
            end
            x .= x_next
            xdot .= xdot_next
            u_prev_ctrl .= u_ctrl
        catch err
            failed_reason = "integration_error: $(typeof(err)): $(sprint(showerror, err))"
            solver_status[k + 1] = "integration_error"
            break
        end

        state_hist[:, k + 1] .= x
        rel_next = modpaper_state_rel_from_full(x[1:NSTATES], cfg, touchdown_time_s, times[k + 1])
        rel_hist[:, k + 1] .= [rel_next.px, rel_next.py, rel_next.h, rel_next.vx, rel_next.vy, rel_next.vup]
        runtime.xhat_prev .= xhat
        theta_cmd_hist[:, k + 1] .= outer_cmd
        acc_cmd_hist[:, k + 1] .= runtime.u_prev_acc
        solver_status[k + 1] = solver_status[k]
        solver_feasible[k + 1] = solver_feasible[k]
        solver_time_s[k + 1] = solver_time_s[k]
        phase_hist[k + 1] = phase_hist[k]

        if isnan(runtime.touchdown_time_s) && rel_next.h <= 0.0
            runtime.touchdown_time_s = times[k + 1]
            runtime.touchdown_metrics = modpaper_touchdown_metrics(rel_next, x[1:NSTATES])
        end
    end

    return (
        cfg=cfg,
        model=model,
        touchdown_time_target_s=touchdown_time_s,
        runtime=runtime,
        time_s=times,
        state_hist=state_hist,
        rel_hist=rel_hist,
        theta_cmd_hist=theta_cmd_hist,
        acc_cmd_hist=acc_cmd_hist,
        solver_status=solver_status,
        solver_feasible=solver_feasible,
        solver_time_s=solver_time_s,
        phase_hist=phase_hist,
        failed_reason=failed_reason,
    )
end

function write_modpaper_csv(result)
    cfg = result.cfg
    path = joinpath(cfg.output_dir, "case_$(cfg.case_name)_timeseries.csv")
    mkpath(dirname(path))
    open(path, "w") do io
        println(io, "time_s,phase,rel_x_m,rel_y_m,height_above_plane_m,rel_vx_mps,rel_vy_mps,rel_vup_mps,phi_cmd_rad,theta_cmd_rad,vz_cmd_ned_mps,yawrate_cmd_rps,a_cx_mps2,a_cy_mps2,a_cz_mps2,solver_status,solver_feasible,solver_time_s")
        for i in eachindex(result.time_s)
            rel = result.rel_hist[:, i]
            uo = result.theta_cmd_hist[:, i]
            ua = result.acc_cmd_hist[:, i]
            println(io, @sprintf("%.6f,%s,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.9f,%.9f,%.9f,%.9f,%.6f,%.6f,%.6f,%s,%s,%.6f",
                result.time_s[i],
                result.phase_hist[i],
                rel[1], rel[2], rel[3], rel[4], rel[5], rel[6],
                uo[1], uo[2], uo[3], uo[4],
                ua[1], ua[2], ua[3],
                result.solver_status[i],
                string(result.solver_feasible[i]),
                result.solver_time_s[i],
            ))
        end
    end
    return path
end

function write_modpaper_metadata(result)
    cfg = result.cfg
    path = joinpath(cfg.output_dir, "case_$(cfg.case_name)_metadata.txt")
    mkpath(dirname(path))
    open(path, "w") do io
        println(io, "SHMPC改 paper-style reproduction")
        println(io, "case = $(cfg.case_name)")
        println(io, "dt_s = $(cfg.dt_s)")
        println(io, "maneuver_steps = $(cfg.maneuver_steps)")
        println(io, "touchdown_steps = $(cfg.touchdown_steps)")
        println(io, "block_count = $(cfg.block_count)")
        println(io, "touchdown_time_target_s = $(result.touchdown_time_target_s)")
        println(io, "touchdown_time_actual_s = $(result.runtime.touchdown_time_s)")
        println(io, "failed_reason = $(result.failed_reason)")
        println(io, "mean_wind_mps = $(cfg.mean_wind_mps)")
        println(io, "wind_from_deg = $(cfg.wind_from_deg)")
        println(io, "Dx = $(result.model.Dx)")
        println(io, "Dy = $(result.model.Dy)")
        println(io, "Dz = $(result.model.Dz)")
        if !isempty(result.runtime.touchdown_metrics)
            for key in ("abs_delta_phi_deg", "abs_delta_theta_deg", "abs_delta_p_h_m", "abs_delta_v_h_mps", "abs_delta_v_z_mps")
                println(io, "$(key) = $(result.runtime.touchdown_metrics[key])")
            end
        end
        println(io, "assumption_1 = The original midiARTIS model and identified inner-loop from SHMPC改.md are unavailable; GenHel_DI is used as the nonlinear plant surrogate.")
        println(io, "assumption_2 = Drag coefficients are identified from the current GenHel trim linearization.")
        println(io, "assumption_3 = The disturbance-observer gain L and the linear constraint coefficients gamma/b are chosen as minimal necessary surrogates because the paper does not publish their numeric values.")
    end
    return path
end

function main_modpaper(args::Vector{String})
    for cfg in modpaper_parse_args(args)
        println("running_modpaper_case=$(cfg.case_name)")
        result = run_modpaper_case(cfg)
        csv_path = write_modpaper_csv(result)
        meta_path = write_modpaper_metadata(result)
        println("case=$(cfg.case_name) csv=$(csv_path)")
        println("case=$(cfg.case_name) metadata=$(meta_path)")
        println("case=$(cfg.case_name) touchdown_target_s=$(result.touchdown_time_target_s)")
        println("case=$(cfg.case_name) touchdown_actual_s=$(result.runtime.touchdown_time_s)")
        if !isempty(result.runtime.touchdown_metrics)
            println("case=$(cfg.case_name) delta_p_h_m=$(result.runtime.touchdown_metrics["abs_delta_p_h_m"])")
            println("case=$(cfg.case_name) delta_v_h_mps=$(result.runtime.touchdown_metrics["abs_delta_v_h_mps"])")
            println("case=$(cfg.case_name) delta_v_z_mps=$(result.runtime.touchdown_metrics["abs_delta_v_z_mps"])")
        end
    end
end

if lowercase(basename(PROGRAM_FILE)) == lowercase(basename(@__FILE__))
    main_modpaper(ARGS)
end
