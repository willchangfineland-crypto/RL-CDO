module TD3OuterLoopEnv
# Julia backend for the Python Gym wrapper in `td3_outerloop_env_py.py`.
# Python calls into this module to build/reset/step the environment.

using LinearAlgebra   # vector/matrix math used by the flight model
using SparseArrays    # utilities used by the original GenHel code
using ControlSystems  # linearization helpers and control tooling
using MAT             # load .mat data tables
using Interpolations  # interpolation for aero tables
using ApproxFun       # helper for function approximation
using Printf          # formatted strings for trim cache names
using JLD             # load/save .jld files (trim + DI data)
using Statistics      # mean/std helpers
using Random          # RNG for reset randomization

include("control_mixing.jl")  # control mixing helpers for GenHel
include("table_lookup.jl")    # aero table lookup utilities
include("stabSched.jl")       # stability/trim scheduling helpers
include("atan2.jl")           # custom atan2 helper
include("eqnmot.jl")          # equations of motion
include("interpp1.jl")        # interpolation helper (1D)
include("linearize.jl")       # linearization utilities
include("interpp2.jl")        # interpolation helper (2D)
include("wrapper.jl")         # wrappers used by GenHel core
include("trimmer.jl")         # trim solver
include("ModRed.jl")          # model reduction helpers
include("ModRed8.jl")
include("GenHel.jl")          # base helicopter dynamics
include("GenHel_DI.jl")       # inner-loop (dynamic inversion) dynamics
include("rk4.jl")             # RK4 integrator
include("finp.jl")            # input functions
include("simulate.jl")        # open-loop simulation helper
include("simulate_DI.jl")     # closed-loop simulation helper
include("ground_effect.jl")   # ground effect model
include("CETI.jl")            # turbulence model
include("ship_deck_motion.jl") # ship/deck motion model
include("H60_constants.jl")   # UH-60 constants
include("trim_init_helpers.jl")
include("Outerloop_DI.jl")    # provides inner-loop mapping + constants
include("shmpc_core.jl")       # paper-faithful SHMPC core QP
include("shmpc_forecast_tube.jl") # forecast-error box tube tightening
include("shmpc_adapter.jl")    # GenHel/ship/deck adaptation layer for SHMPC
include("outer_loop_controller.jl")  # baseline hover outer-loop controller
include("residual_outerloop.jl")     # residual mixer + control mode helpers
include("ModRed10.jl")        # reduced-order (10-state) model

const NDISTATES = 11    # number of DI (inner-loop) additional states
const NX10 = 10         # reduced-order state size
const NX_EXT = 14       # extended reduced state (adds psi, x, y, z)
const FT2M = 0.3048     # feet -> meters
const M2FT = 3.28084    # meters -> feet
const INTEGRATOR_RK4 = 1
const INTEGRATOR_EULER = 2
const DI_PARAMS_LOADED = Ref(false)
const CETI_CACHE = Dict{Tuple{Float64, Float64, Int, Float64, Float64, Float64}, Any}()

# These exports are the "API" that Python uses via juliacall.
# `td3_outerloop_env_py.py` calls: make_env(), reset!(), step!()
# and reads OBS_DIM/ACT_DIM to build Gym spaces.
export TD3Env, make_env, reset!, step!, get_obs, get_obs_dim, set_ceti_wind_dir!, set_cost_penalty_weight!, capture_outer_command_trace, identify_outer_indi_closed_loop!, identify_vertical_vz_speed_channel!, OBS_DIM, ACT_DIM

const OBS_DIM = OBS_BASE_DIM  # legacy td3_only observation dim
const ACT_DIM = 4   # action size expected from Python
const OBS_POS_ERR_SCALE_M = 1.0
const OBS_VEL_ERR_SCALE_MPS = 0.5
const OBS_ATT_ERR_SCALE_RAD = 5.0 * D2R
const OBS_RATE_SCALE_RADPS = 0.2
const TERM_ATT_LIMIT_RAD = 10.0 * D2R
const TERM_POS_LIMIT_M = 2.0
const TERM_ALT_LIMIT_M = 2.0
const MIXER_ACTIVE_TOL = 1e-3

mutable struct TD3Env
    dt::Float64                 # simulation time step [s]
    frame_skip::Int             # number of internal steps per RL step
    integrator::Int             # INTEGRATOR_RK4 or INTEGRATOR_EULER
    t::Float64                  # current sim time [s]
    x::Vector{Float64}          # reduced state (extended) + DI states
    xdot::Vector{Float64}       # state derivative cache
    x0_trim::Vector{Float64}    # trim state for given speed
    u0_trim::Vector{Float64}    # trim controls for given speed
    x0_red::Vector{Float64}     # reduced trim state (10-state)
    use_full_order::Bool        # true => propagate full-order GenHel plant
    steps::Int                  # step counter
    max_steps::Int              # episode length in steps
    target_vx_ft::Float64       # target forward velocity [ft/s]
    trim_phi::Float64           # trim roll angle
    trim_theta::Float64         # trim pitch angle
    trim_psi::Float64           # trim yaw angle
    action_scale::Vector{Float64}  # maps [-1,1] action -> stick delta [%]
    action_bias::Vector{Float64}   # optional bias for stick delta [%]
    direct_u_rate_limit::Vector{Float64} # rate limits for direct-control modes
    A10::Matrix{Float64}        # reduced-order A matrix
    B10::Matrix{Float64}        # reduced-order B matrix
    CA10::Matrix{Float64}       # DI CA matrix for reduced model
    CBinv10::Matrix{Float64}    # DI CBinv matrix for reduced model
    CAwPQR::Matrix{Float64}     # DI CA matrix for [w p q r]
    CBinvWPQR::Matrix{Float64}  # DI inverse effectiveness for [w p q r]
    z_di_enabled::Bool          # enable fast heave DI on reduced model
    z_di_cmd_tau_s::Float64     # heave command filter time constant [s]
    z_di_kp::Float64            # heave DI proportional gain [1/s]
    z_di_ki::Float64            # heave DI integral gain [1/s^2]
    z_di_int_limit::Float64     # heave integral clamp [ft*s]
    z_di_wref_limit_fps::Float64 # heave reference clamp [ft/s]
    prev_outer_err::Float64     # previous-step outer-loop tracking error
    outer_err_int::Float64      # integral of outer-loop tracking error
    outer_err0::Float64         # initial outer-loop error of current episode
    enable_ceti::Bool           # whether CETI disturbance is enabled
    ceti_wind_dir_deg::Float64  # current CETI wind direction [deg]
    randomize_ceti_seed::Bool   # whether to resample CETI seed on reset
    base_ceti_seed::Int         # fixed CETI seed used for deterministic evaluation
    ceti_sigma_w::Float64       # CETI turbulence intensity scale [m/s]
    ceti_u_inf::Float64         # CETI mean wind speed [m/s]
    ship_motion_enabled::Bool   # whether moving-deck model is active
    wait_for_quiescent::Bool    # task succeeds only after ship reaches quiescent period
    control_mode::Symbol        # baseline_only / sac_only / residual_sac
    baseline_controller::Union{Nothing, OuterLoopController}
    mixer_cfg::ResidualMixerConfig
    obs_cfg::ResidualObservationConfig
    reward_cfg::HoverRewardConfig
    success_cfg::HoverSuccessConfig
    safety_cfg::SafetyGovernorConfig
    cost_cfg::HoverCostConfig
    failure_cfg::HoverFailureConfig
    ignore_yaw_error::Bool
    goal_offset_ft::Vector{Float64}
    target_jitter_ft::Vector{Float64}
    obs_noise_std::Float64
    bias_estimate_alpha::Float64
    hold_counter::Int
    last_beta::Float64
    last_beta_err_norm::Float64
    last_beta_tracking::Float64
    last_beta_headroom::Float64
    last_beta_safety::Float64
    last_headroom_ratio::Float64
    last_safety_margin::Float64
    shield_memory::Float64
    last_u_base::Vector{Float64}
    last_delta_u_rl::Vector{Float64}
    last_u_cmd::Vector{Float64}
    prev_u_cmd::Vector{Float64}
    bias_estimate_m::Vector{Float64}
    last_reward_terms::Dict{String, Float64}
    last_cost_terms::Dict{String, Float64}
    last_cost::Float64
    last_shield_intervened::Bool
    last_shield_intervention_mag::Float64
    last_beta_clamped::Bool
    safety_intervention_count::Int
    safety_beta_clamp_count::Int
    severe_intervention_streak::Int
    episode_had_shield_intervention::Bool
    episode_had_beta_clamp::Bool
    episode_max_cost::Float64
    episode_safe_steps::Int
    episode_first_exit_step::Int
    episode_peak_pos_deviation::Float64
    episode_peak_att_deviation::Float64
    episode_max_hold_counter::Int
    episode_decision_steps::Int
    episode_residual_norm_sum::Float64
    episode_peak_residual_norm::Float64
    episode_applied_residual_norm_sum::Float64
    episode_peak_applied_residual_norm::Float64
    episode_beta_sum::Float64
    episode_beta_min::Float64
    episode_beta_max::Float64
    episode_u_base_norm_sum::Float64
    episode_peak_u_base_norm::Float64
    episode_mixer_active_steps::Int
    last_done_reason::String
    rng::AbstractRNG            # RNG for reset randomization
end  # module TD3OuterLoopEnv

@inline di_state_offset(env::TD3Env) = env.use_full_order ? NSTATES : NX_EXT

function get_obs_dim(
    control_mode="sac_only";
    obs_include_u_base=true,
    obs_include_prev_cmd=true,
    obs_include_beta=true,
    obs_include_prev_residual=false,
    obs_include_bias_estimate=false,
    obs_include_safety_margin=false,
    obs_include_shield_flag=false,
    obs_include_hold_progress=false,
    obs_include_time_remaining=false,
)
    obs_cfg = ResidualObservationConfig(
        Bool(obs_include_u_base),
        Bool(obs_include_prev_cmd),
        Bool(obs_include_beta),
        Bool(obs_include_prev_residual),
        Bool(obs_include_bias_estimate),
        Bool(obs_include_safety_margin),
        Bool(obs_include_shield_flag),
        Bool(obs_include_hold_progress),
        Bool(obs_include_time_remaining),
    )
    return obs_dim_for_mode(control_mode, obs_cfg)
end

function integrator_code(integrator)
    if integrator isa Symbol
        integrator = String(integrator)
    end
    if integrator == "rk4" || integrator == "RK4" || integrator == INTEGRATOR_RK4
        return INTEGRATOR_RK4
    elseif integrator == "euler" || integrator == "Euler" || integrator == INTEGRATOR_EULER
        return INTEGRATOR_EULER
    else
        error("Unknown integrator: $(integrator). Use \"rk4\" or \"euler\".")
    end
end

function load_di_params!()
    # Load inner-loop (dynamic inversion) gains and tables from DI.jld.
    # These parameters are required by GenHel_DI! and by the inner-loop
    # mapping function `innerloop_uol_to_udelta`.
    if DI_PARAMS_LOADED[]
        return nothing
    end
    di_path = joinpath(@__DIR__, "DI.jld")
    global k_lat = load(di_path, "k_lat")         # lateral gain
    global k_lon = load(di_path, "k_lon")         # longitudinal gain
    global k_ped = load(di_path, "k_ped")         # pedal gain
    global kp_roll = load(di_path, "kp_roll")     # roll P gain
    global ki_roll = load(di_path, "ki_roll")     # roll I gain
    global kp_pitch = load(di_path, "kp_pitch")   # pitch P gain
    global ki_pitch = load(di_path, "ki_pitch")   # pitch I gain
    global kp_yaw = load(di_path, "kp_yaw")       # yaw P gain
    global ki_yaw = load(di_path, "ki_yaw")       # yaw I gain
    global 蟿_p = load(di_path, "tau_p")           # command filter time constant
    global 蟿_q = load(di_path, "tau_q")
    global 蟿_r = load(di_path, "tau_r")
    global 蟿_u = load(di_path, "tau_u")
    global tau_p_trace = load(di_path, "tau_p")
    global tau_q_trace = load(di_path, "tau_q")
    global tau_r_trace = load(di_path, "tau_r")
    global tau_u_trace = load(di_path, "tau_u")
    global CATAB = load(di_path, "CATAB")         # aerodynamic matrices
    global CBinvTAB = load(di_path, "CBinvTAB")   # inverse control effectiveness
    DI_PARAMS_LOADED[] = true
    return nothing
end

function ship_motion_state_for_env(t::Real)
    if isdefined(@__MODULE__, :SHIP_MOTION_STATE_FN)
        return SHIP_MOTION_STATE_FN(float(t))
    end
    return ShipDeckMotion.ship_motion_state(float(t))
end

function ship_motion_quiescent_for_env(state)
    if isdefined(@__MODULE__, :SHIP_MOTION_QUIESCENT_FN)
        return Bool(SHIP_MOTION_QUIESCENT_FN(state))
    end
    return Bool(ShipDeckMotion.ship_quiescent(state))
end

function load_or_trim!(target_vx_ft; cache_tag="")
    # Set global trim targets used by trimInit/trimmer.
    global VXTRIM = target_vx_ft        # desired forward speed [ft/s]
    global VYTRIM = 0.0                 # desired lateral speed
    global VZTRIM = 0.0                 # desired vertical speed
    global PSIDTRIM = 0.0               # desired yaw rate
    global PSITRIM = 0.0 * D2R          # desired yaw angle
    global ALTTRIM = 10.0               # desired altitude [ft]
    global XNTRIM = 0.0                 # desired x position
    global YETRIM = 0.0                 # desired y position

    trim_x0, trim_u0, trim_xdot0, trim_xdot_targ = build_trim_init_state()

    # Build a cache filename based on trim speed.
    VTRIM_KTS = VXTRIM / 1.688          # convert ft/s -> knots
    VTRIM_KTS_STR = @sprintf("%.2f", VTRIM_KTS)
    trim_save_file = joinpath(@__DIR__, "trim_$(VTRIM_KTS_STR)kts_save$(cache_tag).jld")

    # Load cached trim if available; otherwise compute and save.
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

function calc_inertial_vel(x)
    # Convert body-frame velocities (u,v,w) to inertial-frame (vx,vy,vz).
    u = x[1]      # body x velocity
    v = x[2]      # body y velocity
    w = x[3]      # body z velocity
    phi = x[7]    # roll
    theta = x[8]  # pitch
    psi = x[9]    # yaw

    vx = u * cos(theta) * cos(psi) +
         v * (sin(phi) * sin(theta) * cos(psi) - cos(phi) * sin(psi)) +
         w * (cos(phi) * sin(theta) * cos(psi) + sin(phi) * sin(psi))

    vy = u * cos(theta) * sin(psi) +
         v * (sin(phi) * sin(theta) * sin(psi) + cos(phi) * cos(psi)) +
         w * (cos(phi) * sin(theta) * sin(psi) - sin(phi) * cos(psi))

    vz = -u * sin(theta) +
         v * sin(phi) * cos(theta) +
         w * cos(phi) * cos(theta)

    return vx, vy, vz
end

function body_vel_from_inertial(v_ned::AbstractVector{<:Real}, phi::Real, theta::Real, psi::Real)
    cphi = cos(float(phi))
    sphi = sin(float(phi))
    ctheta = cos(float(theta))
    stheta = sin(float(theta))
    cpsi = cos(float(psi))
    spsi = sin(float(psi))

    r_bn = [
        ctheta * cpsi  sphi * stheta * cpsi - cphi * spsi  cphi * stheta * cpsi + sphi * spsi;
        ctheta * spsi  sphi * stheta * spsi + cphi * cpsi  cphi * stheta * spsi - sphi * cpsi;
        -stheta        sphi * ctheta                         cphi * ctheta
    ]
    return vec(r_bn' * collect(float.(v_ned)))
end

function initialize_ship_relative_hover!(env::TD3Env)
    ref = ref_state(env)
    env.x[10] = ref.x
    env.x[11] = ref.y
    env.x[12] = ref.z

    body_v = body_vel_from_inertial([ref.vx, ref.vy, ref.vz], env.x[7], env.x[8], env.x[9])
    env.x[1:3] .= body_v

    off = di_state_offset(env)
    if env.z_di_enabled
        env.x[off + 10] = body_v[3]
        env.x[off + 11] = 0.0
    end

    if env.baseline_controller !== nothing &&
       controller_output_semantics(env.baseline_controller) == BASELINE_OUTPUT_OUTER_CMD
        ctl = env.baseline_controller
        ship_vz_limit = max(abs(ref.vz * FT2M) + 0.6, 3.0)
        ctl.cfg.u_min[3] = min(ctl.cfg.u_min[3], -ship_vz_limit)
        ctl.cfg.u_max[3] = max(ctl.cfg.u_max[3], ship_vz_limit)
        ctl.cfg.u_rate_limit[3] = max(ctl.cfg.u_rate_limit[3], 6.0)
        ctl.cfg.indi_z_vz_limit_inner = max(ctl.cfg.indi_z_vz_limit_inner, ship_vz_limit)
        u_init = controller_reset_command(env.baseline_controller)
        u_init[3] = ref.vz * FT2M
        prime_controller_command_state!(env.baseline_controller, u_init)
        env.prev_u_cmd .= copy(env.baseline_controller.prev_u)
        env.last_u_cmd .= copy(env.baseline_controller.prev_u)
    end
    return nothing
end

function ref_state_at_time(env::TD3Env, t_query::Real)
    # Hover / station-keeping reference: hold trim position and trim yaw.
    x_ref = env.x0_trim[10]
    y_ref = env.x0_trim[11]
    z_ref = env.x0_trim[12]
    vx_ref = env.control_mode == CONTROL_MODE_TD3_ONLY ? env.target_vx_ft : 0.0
    vy_ref = 0.0
    vz_ref = 0.0
    ax_ref = 0.0
    ay_ref = 0.0
    az_ref = 0.0
    psi_ref = env.trim_psi
    psi_dot_ref = 0.0

    if env.ship_motion_enabled
        ship = ship_motion_state_for_env(t_query)
        # Hold a fixed relative hover point over the deck center/landing point
        # while ignoring deck attitude tracking. Positive h_p is interpreted as
        # upward deck motion, so NED z decreases by that amount.
        y_ref += ship.y_p_m * M2FT
        z_ref -= ship.h_p_m * M2FT
        vy_ref = ship.y_p_dot_mps * M2FT
        vz_ref = -ship.h_p_dot_mps * M2FT
        ay_ref = ship.y_p_ddot_mps2 * M2FT
        az_ref = -ship.h_p_ddot_mps2 * M2FT
    end

    x_ref += env.goal_offset_ft[1]
    y_ref += env.goal_offset_ft[2]
    z_ref += env.goal_offset_ft[3]
    return (
        x = x_ref,
        y = y_ref,
        z = z_ref,
        vx = vx_ref,
        vy = vy_ref,
        vz = vz_ref,
        ax = ax_ref,
        ay = ay_ref,
        az = az_ref,
        psi = psi_ref,
        psi_dot = psi_dot_ref,
    )
end

function ref_state(env::TD3Env)
    return ref_state_at_time(env, env.t)
end

function hover_error_terms(env::TD3Env)
    x = env.x
    ref = ref_state(env)
    vx, vy, vz = calc_inertial_vel(x)

    pos_err_m = [
        (x[10] - ref.x) * FT2M,
        (x[11] - ref.y) * FT2M,
        (x[12] - ref.z) * FT2M
    ]
    vel_err_mps = [
        (vx - ref.vx) * FT2M,
        (vy - ref.vy) * FT2M,
        (vz - ref.vz) * FT2M
    ]
    att_err_rad = [
        x[7] - env.trim_phi,
        x[8] - env.trim_theta,
        wrap_angle(x[9] - ref.psi),
    ]
    rate_radps = [x[4], x[5], x[6]]
    return pos_err_m, vel_err_mps, att_err_rad, rate_radps
end

function tracked_attitude_error_norm(env::TD3Env, att_err_rad::AbstractVector{<:Real})
    if env.ignore_yaw_error
        return norm(view(att_err_rad, 1:2))
    end
    return norm(att_err_rad)
end

function yaw_error_abs_rad(att_err_rad::AbstractVector{<:Real})
    return abs(float(att_err_rad[3]))
end

function outer_tracking_error(env::TD3Env)
    pos_err_m, vel_err_mps, _, _ = hover_error_terms(env)
    e_vel = norm(vel_err_mps)
    e_pos = norm(pos_err_m)
    e_outer = e_vel + 0.3 * e_pos
    return e_vel, e_pos, e_outer
end

function current_vertical_speed_mps(env::TD3Env)
    _, _, vz = calc_inertial_vel(env.x)
    return vz * FT2M
end

function command_obs_scale(env::TD3Env)
    if env.baseline_controller !== nothing
        u_max = abs.(env.baseline_controller.cfg.u_max)
        u_min = abs.(env.baseline_controller.cfg.u_min)
        return max.(u_max, max.(u_min, fill(1e-6, 4)))
    end
    return max.(env.action_scale, fill(1e-6, 4))
end

function command_limits(env::TD3Env)
    if env.baseline_controller !== nothing
        return (
            collect(env.baseline_controller.cfg.u_min),
            collect(env.baseline_controller.cfg.u_max),
            collect(env.baseline_controller.cfg.u_rate_limit),
        )
    end
    return (-collect(env.action_scale), collect(env.action_scale), collect(env.direct_u_rate_limit))
end

function residual_obs_scale(env::TD3Env)
    return max.(abs.(env.mixer_cfg.residual_scale), fill(1e-6, 4))
end

function baseline_reference(env::TD3Env)
    ref = ref_state(env)
    return deck_state_from_point(
        [ref.x, ref.y, ref.z];
        v_ned=[ref.vx, ref.vy, ref.vz],
        a_ned=[ref.ax, ref.ay, ref.az],
        psi=ref.psi,
        psi_dot=ref.psi_dot,
    )
end

function baseline_reference_at_time(env::TD3Env, t_query::Real)
    ref = ref_state_at_time(env, t_query)
    return deck_state_from_point(
        [ref.x, ref.y, ref.z];
        v_ned=[ref.vx, ref.vy, ref.vz],
        a_ned=[ref.ax, ref.ay, ref.az],
        psi=ref.psi,
        psi_dot=ref.psi_dot,
    )
end

function ship_attitude_reference_components(state)
    phi = hasproperty(state, :phi_s_rad) ? float(getproperty(state, :phi_s_rad)) : 0.0
    theta = hasproperty(state, :theta_s_rad) ? float(getproperty(state, :theta_s_rad)) : 0.0
    psi = hasproperty(state, :psi_s_rad) ? float(getproperty(state, :psi_s_rad)) : 0.0
    phi_dot = hasproperty(state, :phi_s_dot_radps) ? float(getproperty(state, :phi_s_dot_radps)) : 0.0
    theta_dot = hasproperty(state, :theta_s_dot_radps) ? float(getproperty(state, :theta_s_dot_radps)) : 0.0
    psi_dot = hasproperty(state, :psi_s_dot_radps) ? float(getproperty(state, :psi_s_dot_radps)) : 0.0
    return (phi=phi, theta=theta, psi=psi, phi_dot=phi_dot, theta_dot=theta_dot, psi_dot=psi_dot)
end

function body_rates_from_euler_rates(phi::Real, theta::Real, phi_dot::Real, theta_dot::Real, psi_dot::Real)
    p = float(phi_dot) - float(psi_dot) * sin(float(theta))
    q = float(theta_dot) * cos(float(phi)) + float(psi_dot) * sin(float(phi)) * cos(float(theta))
    r = -float(theta_dot) * sin(float(phi)) + float(psi_dot) * cos(float(phi)) * cos(float(theta))
    return [p, q, r]
end

function rigid_body_reference_output_si_at_time(env::TD3Env, t_query::Real)
    ref = ref_state_at_time(env, t_query)
    ship_state = ship_motion_state_for_env(t_query)
    ship_att = ship_attitude_reference_components(ship_state)

    psi_ref = env.trim_psi + ship_att.psi
    v_body_fps = body_vel_from_inertial(
        [ref.vx, ref.vy, ref.vz],
        ship_att.phi,
        ship_att.theta,
        psi_ref,
    )
    pqr_ref = body_rates_from_euler_rates(
        ship_att.phi,
        ship_att.theta,
        ship_att.phi_dot,
        ship_att.theta_dot,
        ship_att.psi_dot,
    )
    return [
        v_body_fps[1] * FT2M,
        v_body_fps[2] * FT2M,
        v_body_fps[3] * FT2M,
        ref.x * FT2M,
        ref.y * FT2M,
        ref.z * FT2M,
        pqr_ref[1],
        pqr_ref[2],
        pqr_ref[3],
        ship_att.phi,
        ship_att.theta,
        psi_ref,
    ]
end

function controller_command_to_di_input(
    env::TD3Env,
    x_state::AbstractVector{<:Real},
    u_cmd::AbstractVector{<:Real},
)
    ctl = env.baseline_controller
    if ctl === nothing ||
       controller_output_semantics(ctl) == BASELINE_OUTPUT_INNER_DELTA ||
       controller_output_semantics(ctl) == BASELINE_OUTPUT_ABSOLUTE_PLANT_U
        return collect(float.(u_cmd))
    end
    heli = heli_state_from_genhel_state(x_state)
    innerloop_state = (
        phi = heli.euler[1],
        theta = heli.euler[2],
        vz = heli.v_ned[3],
    )
    u_inner = innerloop_uol_to_udelta(innerloop_state, collect(float.(u_cmd)))
    z_di_active = env.z_di_enabled && env.baseline_controller !== nothing &&
        controller_output_semantics(env.baseline_controller) == BASELINE_OUTPUT_OUTER_CMD
    if z_di_active
        u = float(x_state[1])
        v = float(x_state[2])
        phi = float(x_state[7])
        theta = float(x_state[8])
        vz_cmd_fps = float(u_cmd[3]) * M2FT
        denom = cos(phi) * cos(theta)
        if abs(denom) < 0.35
            denom = signbit(denom) ? -0.35 : 0.35
        end
        w_ref_fps = (vz_cmd_fps + u * sin(theta) - v * sin(phi) * cos(theta)) / denom
        u_inner[3] = clamp(w_ref_fps, -env.z_di_wref_limit_fps, env.z_di_wref_limit_fps)
    end
    return u_inner
end

function baseline_uses_direct_plant(env::TD3Env)
    ctl = env.baseline_controller
    return ctl !== nothing && controller_output_semantics(ctl) == BASELINE_OUTPUT_ABSOLUTE_PLANT_U
end

function baseline_updates_each_substep(env::TD3Env)
    ctl = env.baseline_controller
    return ctl !== nothing && ctl.cfg.mode == BASELINE_MODE_INDI
end

function baseline_controller_dt(env::TD3Env)
    return baseline_updates_each_substep(env) ? env.dt : env.dt * env.frame_skip
end

function preview_baseline_command(env::TD3Env)
    if env.baseline_controller === nothing
        return zeros(4)
    end
    ctl_preview = deepcopy(env.baseline_controller)
    heli = heli_state_from_genhel_state(env.x)
    deck = baseline_reference(env)
    x_full = env.use_full_order ? env.x[1:NSTATES] : nothing
    return update!(ctl_preview, heli, deck, baseline_controller_dt(env); x_full_state=x_full, t_now=env.t)
end

function update_bias_estimate!(env::TD3Env, pos_err_m::AbstractVector{<:Real})
    alpha = clamp(env.bias_estimate_alpha, 0.0, 0.999)
    pos_vec = collect(float.(pos_err_m))
    env.bias_estimate_m .= alpha .* env.bias_estimate_m .+ (1.0 - alpha) .* pos_vec
    return env.bias_estimate_m
end

function compute_beta_components(
    env::TD3Env,
    pos_err_m::AbstractVector{<:Real},
    vel_err_mps::AbstractVector{<:Real},
    att_err_rad::AbstractVector{<:Real},
    u_base::AbstractVector{<:Real},
)
    beta_tracking, beta_err_norm = compute_beta(env.mixer_cfg, pos_err_m, vel_err_mps)
    u_lower, u_upper, _ = command_limits(env)
    beta_headroom, headroom_ratio = compute_beta_headroom(env.mixer_cfg, u_base, u_lower, u_upper)
    beta_safety, safety_margin = compute_beta_safety(
        env.safety_cfg,
        beta_upper_bound(env.mixer_cfg),
        norm(pos_err_m),
        tracked_attitude_error_norm(env, att_err_rad),
        env.shield_memory,
    )
    beta_eff = min(beta_tracking, beta_headroom, beta_safety)
    return (
        beta_eff,
        beta_tracking,
        beta_headroom,
        beta_safety,
        beta_err_norm,
        headroom_ratio,
        safety_margin,
    )
end

function refresh_obs_context!(env::TD3Env)
    if env.control_mode == CONTROL_MODE_TD3_ONLY || env.baseline_controller === nothing
        env.last_u_base .= 0.0
        env.last_beta = 0.0
        env.last_beta_err_norm = 0.0
        env.last_beta_tracking = 0.0
        env.last_beta_headroom = 0.0
        env.last_beta_safety = 0.0
        env.last_headroom_ratio = 1.0
        env.last_safety_margin = 1.0
        return env
    end

    env.last_u_base .= preview_baseline_command(env)
    if env.control_mode == CONTROL_MODE_RESIDUAL_TD3
        pos_err_m, vel_err_mps, att_err_rad, _ = hover_error_terms(env)
        (
            env.last_beta,
            env.last_beta_tracking,
            env.last_beta_headroom,
            env.last_beta_safety,
            beta_err_norm,
            env.last_headroom_ratio,
            env.last_safety_margin,
        ) = compute_beta_components(env, pos_err_m, vel_err_mps, att_err_rad, env.last_u_base)
        env.last_beta_err_norm = beta_err_norm
    else
        env.last_beta = 0.0
        env.last_beta_err_norm = 0.0
        env.last_beta_tracking = 0.0
        env.last_beta_headroom = 0.0
        env.last_beta_safety = 0.0
        env.last_headroom_ratio = 1.0
        env.last_safety_margin = 1.0
    end
    return env
end

function get_obs(env::TD3Env)
    x = env.x
    ref = ref_state(env)
    vx, vy, vz = calc_inertial_vel(x)

    ex = (x[10] - ref.x) * FT2M
    ey = (x[11] - ref.y) * FT2M
    ez = (x[12] - ref.z) * FT2M
    evx = (vx - ref.vx) * FT2M
    evy = (vy - ref.vy) * FT2M
    evz = (vz - ref.vz) * FT2M
    dphi = x[7] - env.trim_phi
    dtheta = x[8] - env.trim_theta
    dpsi = wrap_angle(x[9] - ref.psi)

    obs = Float32[
        ex / OBS_POS_ERR_SCALE_M,
        ey / OBS_POS_ERR_SCALE_M,
        ez / OBS_POS_ERR_SCALE_M,
        evx / OBS_VEL_ERR_SCALE_MPS,
        evy / OBS_VEL_ERR_SCALE_MPS,
        evz / OBS_VEL_ERR_SCALE_MPS,
        dphi / OBS_ATT_ERR_SCALE_RAD,
        dtheta / OBS_ATT_ERR_SCALE_RAD,
        dpsi / OBS_ATT_ERR_SCALE_RAD,
        x[4] / OBS_RATE_SCALE_RADPS,
        x[5] / OBS_RATE_SCALE_RADPS,
        x[6] / OBS_RATE_SCALE_RADPS
    ]
    u_scale = command_obs_scale(env)
    residual_scale = residual_obs_scale(env)
    extra = Float32[]
    if env.obs_cfg.include_u_base
        append!(extra, Float32.([
            env.last_u_base[1] / u_scale[1],
            env.last_u_base[2] / u_scale[2],
            env.last_u_base[3] / u_scale[3],
            env.last_u_base[4] / u_scale[4],
        ]))
    end
    if env.obs_cfg.include_prev_cmd
        append!(extra, Float32.([
            env.prev_u_cmd[1] / u_scale[1],
            env.prev_u_cmd[2] / u_scale[2],
            env.prev_u_cmd[3] / u_scale[3],
            env.prev_u_cmd[4] / u_scale[4],
        ]))
    end
    if env.obs_cfg.include_beta
        push!(extra, Float32(env.last_beta))
    end
    if env.obs_cfg.include_prev_residual
        append!(extra, Float32.([
            env.last_delta_u_rl[1] / residual_scale[1],
            env.last_delta_u_rl[2] / residual_scale[2],
            env.last_delta_u_rl[3] / residual_scale[3],
            env.last_delta_u_rl[4] / residual_scale[4],
        ]))
    end
    if env.obs_cfg.include_bias_estimate
        append!(extra, Float32.([
            env.bias_estimate_m[1] / OBS_POS_ERR_SCALE_M,
            env.bias_estimate_m[2] / OBS_POS_ERR_SCALE_M,
            env.bias_estimate_m[3] / OBS_POS_ERR_SCALE_M,
        ]))
    end
    if env.obs_cfg.include_safety_margin
        push!(extra, Float32(env.last_safety_margin))
    end
    if env.obs_cfg.include_shield_flag
        push!(extra, Float32(env.last_shield_intervened ? 1.0 : 0.0))
    end
    if env.obs_cfg.include_hold_progress
        hold_steps = max(env.success_cfg.hold_steps, 1)
        hold_progress = clamp(env.hold_counter / hold_steps, 0.0, 1.0)
        push!(extra, Float32(hold_progress))
    end
    if env.obs_cfg.include_time_remaining
        max_steps = max(env.max_steps, 1)
        time_remaining = clamp((env.max_steps - env.steps) / max_steps, 0.0, 1.0)
        push!(extra, Float32(time_remaining))
    end
    obs_full = vcat(obs, extra)
    if env.obs_noise_std > 0
        obs_full .+= Float32(env.obs_noise_std) .* Float32.(randn(env.rng, length(obs_full)))
    end
    return obs_full
end

function zero_reward_terms()
    return Dict{String, Float64}(
        "pos_penalty" => 0.0,
        "vel_penalty" => 0.0,
        "att_penalty" => 0.0,
        "yaw_penalty" => 0.0,
        "rate_penalty" => 0.0,
        "rl_penalty" => 0.0,
        "smooth_penalty" => 0.0,
        "idle_bonus" => 0.0,
        "tail_bonus" => 0.0,
        "progress_bonus" => 0.0,
        "bonus_near_1" => 0.0,
        "bonus_near_2" => 0.0,
        "bonus_near_3" => 0.0,
        "hold_bonus" => 0.0,
        "success_bonus" => 0.0,
        "crash_penalty" => 0.0,
        "bounds_penalty" => 0.0,
        "cost_penalty" => 0.0,
        "total" => 0.0,
    )
end

function zero_cost_terms()
    return Dict{String, Float64}(
        "cost_attitude_violation" => 0.0,
        "cost_position_violation" => 0.0,
        "cost_descent_violation" => 0.0,
        "cost_command_saturation" => 0.0,
        "cost_shield_intervention" => 0.0,
        "total" => 0.0,
    )
end

function decision_horizon_steps(env::TD3Env)
    return max(1, Int(cld(env.max_steps, max(env.frame_skip, 1))))
end

function first_exit_step_or_horizon(env::TD3Env)
    return env.episode_first_exit_step > 0 ? env.episode_first_exit_step : decision_horizon_steps(env)
end

function first_exit_time_s(env::TD3Env)
    return first_exit_step_or_horizon(env) * env.dt * env.frame_skip
end

function whole_episode_safe(env::TD3Env)
    return env.episode_safe_steps >= decision_horizon_steps(env)
end

function set_ceti_input!(env::TD3Env, wind_dir_deg::Real; seed::Union{Nothing, Int}=nothing)
    ceti_seed = isnothing(seed) ? env.base_ceti_seed : Int(seed)
    ceti_wind_dir = float(wind_dir_deg)
    horizon = env.max_steps * env.dt
    ceti_key = (
        float(env.dt),
        float(horizon),
        ceti_seed,
        float(ceti_wind_dir),
        float(env.ceti_sigma_w),
        float(env.ceti_u_inf),
    )
    ceti_input_fn = get(CETI_CACHE, ceti_key, nothing)
    if ceti_input_fn === nothing
        ceti_params = CETI.CETIParams(
            sigma_w = env.ceti_sigma_w,
            U_inf = env.ceti_u_inf,
            R_m = R * FT2M,
            R_t = RTR * FT2M,
            OMEGA_mr = OMEGA,
            OMEGA_tr = OmegaTR,
            wind_dir_deg = ceti_wind_dir
        )
        ceti_input_fn, _, _, _ = Base.invokelatest(
            CETI.build_ceti_input, ceti_params; dt=env.dt, Tsim=horizon, seed=ceti_seed, scale_white=true
        )
        CETI_CACHE[ceti_key] = ceti_input_fn
    end
    env.ceti_wind_dir_deg = ceti_wind_dir
    global CETI_INPUT_FN = ceti_input_fn
    return ceti_wind_dir, ceti_seed
end

function set_ceti_wind_dir!(env::TD3Env, wind_dir_deg::Real)
    # Update CETI wind direction; the actual disturbance realization is refreshed on reset.
    env.ceti_wind_dir_deg = float(wind_dir_deg)
    return env.ceti_wind_dir_deg
end

function set_cost_penalty_weight!(env::TD3Env, penalty_weight::Real)
    env.cost_cfg = HoverCostConfig(
        float(penalty_weight),
        env.cost_cfg.position_violation_thresh_m,
        env.cost_cfg.attitude_violation_thresh_rad,
        env.cost_cfg.descent_violation_mps,
    )
    return env.cost_cfg.penalty_weight
end

function reset!(env::TD3Env; randomize=true)
    # Reset state at the start of an episode.
    # This function is called by Python's Gym wrapper in GenHelTD3Env.reset().
    # build extended reduced state from trim (u v w p q r phi theta psi x y z b1s b0d)
    x0_DI = if env.use_full_order
        [env.x0_trim; zeros(6); env.u0_trim[1]; env.u0_trim[2]; env.u0_trim[4]; 0.0; 0.0]
    else
        x0_ext = [
            env.x0_trim[1:8];
            env.x0_trim[9];
            env.x0_trim[10:12];
            env.x0_trim[15:16];
        ]
        [x0_ext; zeros(NDISTATES)]
    end
    if env.enable_ceti
        ceti_seed = env.randomize_ceti_seed ? rand(env.rng, 1:typemax(Int32)) : env.base_ceti_seed
        set_ceti_input!(env, env.ceti_wind_dir_deg; seed=ceti_seed)
    elseif isdefined(@__MODULE__, :CETI_INPUT_FN)
        global CETI_INPUT_FN = t -> zeros(4)
    end
    if randomize && env.control_mode != CONTROL_MODE_TD3_ONLY
        # Add small perturbations so RL sees varied initial conditions.
        x0_DI[1] += 0.5 * randn(env.rng)
        x0_DI[2] += 0.5 * randn(env.rng)
        x0_DI[3] += 0.5 * randn(env.rng)
        x0_DI[7] += clamp(2.0 * D2R * randn(env.rng), -2.0 * D2R, 2.0 * D2R)
        x0_DI[8] += clamp(2.0 * D2R * randn(env.rng), -2.0 * D2R, 2.0 * D2R)
        x0_DI[9] += clamp(2.0 * D2R * randn(env.rng), -2.0 * D2R, 2.0 * D2R)
        x0_DI[10] += clamp(1.0 * randn(env.rng), -0.5, 0.5)
        x0_DI[11] += clamp(1.0 * randn(env.rng), -0.5, 0.5)
    end
    if env.control_mode != CONTROL_MODE_TD3_ONLY && any(env.target_jitter_ft .> 0.0)
        env.goal_offset_ft .= [
            (2.0 * rand(env.rng) - 1.0) * env.target_jitter_ft[1],
            (2.0 * rand(env.rng) - 1.0) * env.target_jitter_ft[2],
            (2.0 * rand(env.rng) - 1.0) * env.target_jitter_ft[3],
        ]
    else
        env.goal_offset_ft .= 0.0
    end

    # Reset time and step counter
    env.t = 0.0
    env.steps = 0
    env.hold_counter = 0
    env.last_done_reason = "reset"
    # Reset state vectors
    env.x .= x0_DI
    env.xdot .= 0.0
    env.last_u_base .= 0.0
    env.last_delta_u_rl .= 0.0
    env.last_u_cmd .= 0.0
    env.prev_u_cmd .= 0.0
    env.last_reward_terms = zero_reward_terms()
    env.last_cost_terms = zero_cost_terms()
    env.last_cost = 0.0
    env.last_beta = 0.0
    env.last_beta_err_norm = 0.0
    env.last_beta_tracking = 0.0
    env.last_beta_headroom = 0.0
    env.last_beta_safety = 0.0
    env.last_headroom_ratio = 1.0
    env.last_safety_margin = 1.0
    env.shield_memory = 0.0
    env.last_shield_intervened = false
    env.last_shield_intervention_mag = 0.0
    env.last_beta_clamped = false
    env.safety_intervention_count = 0
    env.safety_beta_clamp_count = 0
    env.severe_intervention_streak = 0
    env.episode_had_shield_intervention = false
    env.episode_had_beta_clamp = false
    env.episode_max_cost = 0.0
    env.episode_safe_steps = 0
    env.episode_first_exit_step = 0
    env.episode_peak_pos_deviation = 0.0
    env.episode_peak_att_deviation = 0.0
    env.episode_max_hold_counter = 0
    env.episode_decision_steps = 0
    env.episode_residual_norm_sum = 0.0
    env.episode_peak_residual_norm = 0.0
    env.episode_applied_residual_norm_sum = 0.0
    env.episode_peak_applied_residual_norm = 0.0
    env.episode_beta_sum = 0.0
    env.episode_beta_min = 0.0
    env.episode_beta_max = 0.0
    env.episode_u_base_norm_sum = 0.0
    env.episode_peak_u_base_norm = 0.0
    env.episode_mixer_active_steps = 0
    env.bias_estimate_m .= 0.0
    if env.baseline_controller !== nothing
        reset_controller_state!(env.baseline_controller)
        u_init = controller_reset_command(env.baseline_controller)
        env.last_u_base .= u_init
        env.last_u_cmd .= u_init
        env.prev_u_cmd .= u_init
    end
    if env.ship_motion_enabled
        initialize_ship_relative_hover!(env)
    end

    # Reset staged-reward memory terms.
    _, _, e_outer = outer_tracking_error(env)
    env.prev_outer_err = e_outer
    env.outer_err_int = 0.0
    env.outer_err0 = max(e_outer, 0.3)
    pos_err_m, _, _, _ = hover_error_terms(env)
    update_bias_estimate!(env, pos_err_m)

    refresh_obs_context!(env)
    return get_obs(env)  # Gym expects initial observation
end

function a10_di!(dx, x, u_curr, t, env::TD3Env)
    u_b = x[1]; v = x[2]; w = x[3]
    p = x[4]; q = x[5]; r = x[6]
    phi = x[7]; theta = x[8]; psi = x[9]
    b1s = x[13]; b0d = x[14]

    x10_abs = [u_b, v, w, p, q, r, phi, theta, b1s, b0d]
    x10 = x10_abs .- env.x0_red

    off = NX_EXT
    p_cmd = x[off + 1]
    intperr = x[off + 2]
    q_cmd = x[off + 3]
    intqerr = x[off + 4]
    r_cmd = x[off + 5]
    intrerr = x[off + 6]
    delta_lat_f = x[off + 7]
    delta_lon_f = x[off + 8]
    delta_ped_f = x[off + 9]
    w_cmd = x[off + 10]
    intwerr = x[off + 11]

    delta_lat_cmd = u_curr[1] - delta_lat_f
    delta_lon_cmd = u_curr[2] - delta_lon_f
    delta_ped_cmd = u_curr[4] - delta_ped_f

    pdot_cmd = -p_cmd / 蟿_p + k_lat * delta_lat_cmd / 蟿_p
    qdot_cmd = -q_cmd / 蟿_q + k_lon * delta_lon_cmd / 蟿_q
    rdot_cmd = -r_cmd / 蟿_r + k_ped * delta_ped_cmd / 蟿_r

    nu_p = pdot_cmd + kp_roll * (p_cmd - p) + ki_roll * intperr
    nu_q = qdot_cmd + kp_pitch * (q_cmd - q) + ki_pitch * intqerr
    nu_r = rdot_cmd + kp_yaw * (r_cmd - r) + ki_yaw * intrerr

    z_di_active = env.z_di_enabled && env.baseline_controller !== nothing &&
        controller_output_semantics(env.baseline_controller) == BASELINE_OUTPUT_OUTER_CMD
    if z_di_active
        w_ref = clamp(float(u_curr[3]), -env.z_di_wref_limit_fps, env.z_di_wref_limit_fps)
        tau_w = max(env.z_di_cmd_tau_s, 1e-3)
        intwerr_eff = clamp(float(intwerr), -env.z_di_int_limit, env.z_di_int_limit)
        wdot_cmd = (w_ref - w_cmd) / tau_w
        nu_w = wdot_cmd + env.z_di_kp * (w_cmd - w) + env.z_di_ki * intwerr_eff
        nu_wpqr = [nu_w, nu_p, nu_q, nu_r]
        delta_u_wpqr = env.CBinvWPQR * (nu_wpqr - env.CAwPQR * [w, p, q, r])
        u_ctrl = [
            delta_u_wpqr[1] + delta_lat_f,
            delta_u_wpqr[2] + delta_lon_f,
            delta_u_wpqr[3],
            delta_u_wpqr[4] + delta_ped_f,
        ]
    else
        nu = [nu_p, nu_q, nu_r]
        delta_u_pqr = env.CBinv10 * (nu - env.CA10 * [p, q, r])
        u_ctrl = [
            delta_u_pqr[1] + delta_lat_f,
            delta_u_pqr[2] + delta_lon_f,
            float(u_curr[3]),
            delta_u_pqr[3] + delta_ped_f,
        ]
        wdot_cmd = 0.0
    end

    if isdefined(@__MODULE__, :CETI_INPUT_FN)
        u_ceti = CETI_INPUT_FN(t)
        u_ctrl = u_ctrl .+ [u_ceti[2], u_ceti[1], u_ceti[3], u_ceti[4]]
    end

    xdot10 = env.A10 * x10 + env.B10 * u_ctrl

    vx = u_b * cos(theta) * cos(psi) +
         v * (sin(phi) * sin(theta) * cos(psi) - cos(phi) * sin(psi)) +
         w * (cos(phi) * sin(theta) * cos(psi) + sin(phi) * sin(psi))
    vy = u_b * cos(theta) * sin(psi) +
         v * (sin(phi) * sin(theta) * sin(psi) + cos(phi) * cos(psi)) +
         w * (cos(phi) * sin(theta) * sin(psi) - sin(phi) * cos(psi))
    vz = -u_b * sin(theta) +
         v * sin(phi) * cos(theta) +
         w * cos(phi) * cos(theta)

    V = sqrt(u_b^2 + v^2 + w^2) / 1.688
    q_cmd_dot = if V < 40
        qdot_cmd
    elseif V < 60
        qdot_cmd + r * sin(phi) * ((V - 40) / (60 - 40))
    else
        qdot_cmd + r * sin(phi)
    end
    r_cmd_dot = if V < 40
        rdot_cmd
    elseif V < 60
        rdot_cmd + g / (V * 1.688) * phi * ((V - 40) / (60 - 40))
    else
        rdot_cmd + g / (V * 1.688) * phi
    end

    dx .= 0.0
    dx[1:8] = xdot10[1:8]
    dx[9] = r
    dx[10] = vx
    dx[11] = vy
    dx[12] = vz
    dx[13] = xdot10[9]
    dx[14] = xdot10[10]
    dx[off + 1] = pdot_cmd
    dx[off + 2] = p_cmd - p
    dx[off + 3] = q_cmd_dot
    dx[off + 4] = q_cmd - q
    dx[off + 5] = r_cmd_dot
    dx[off + 6] = r_cmd - r
    dx[off + 7] = (u_curr[1] - delta_lat_f) / 蟿_u
    dx[off + 8] = (u_curr[2] - delta_lon_f) / 蟿_u
    dx[off + 9] = (u_curr[4] - delta_ped_f) / 蟿_u
    dx[off + 10] = z_di_active ? wdot_cmd : 0.0
    dx[off + 11] = z_di_active ? clamp(w_cmd - w, -5.0, 5.0) : 0.0
    return dx
end

function compute_baseline_command!(env::TD3Env)
    if env.baseline_controller === nothing
        return zeros(4)
    end
    ctl_work = env.baseline_controller
    heli = heli_state_from_genhel_state(env.x)
    deck = baseline_reference(env)
    x_full = env.use_full_order ? env.x[1:NSTATES] : nothing
    u_base = update!(ctl_work, heli, deck, baseline_controller_dt(env); x_full_state=x_full, t_now=env.t)
    return u_base
end

function trim_extended_state(env::TD3Env)
    x_trim_ext = [
        env.x0_trim[1:8];
        env.x0_trim[9];
        env.x0_trim[10:12];
        env.x0_trim[15:16];
    ]
    return [x_trim_ext; zeros(NDISTATES)]
end

function simulate_outer_command_trial(
    env::TD3Env,
    u_outer::AbstractVector{<:Real},
    duration_s::Real,
    vel_tau_s::Real,
    acc_tau_s::Real,
)
    dt_trial = max(env.dt, 1e-6)
    steps = max(1, Int(cld(duration_s, dt_trial)))
    x_local = trim_extended_state(env)
    xdot_local = zeros(length(x_local))
    u_outer_vec = collect(float.(u_outer))
    t_local = 0.0
    v_f = zeros(3)
    a_f = zeros(3)
    a_series = zeros(steps, 3)
    伪v = clamp(dt_trial / (max(float(vel_tau_s), 0.0) + dt_trial), 0.0, 1.0)
    伪a = clamp(dt_trial / (max(float(acc_tau_s), 0.0) + dt_trial), 0.0, 1.0)

    for k in 1:steps
        v_raw = collect(calc_inertial_vel(x_local)) .* FT2M
        if k == 1
            v_f .= v_raw
            a_f .= 0.0
        else
            v_prev = copy(v_f)
            v_f .+= 伪v .* (v_raw .- v_f)
            a_raw = (v_f .- v_prev) ./ dt_trial
            a_f .+= 伪a .* (a_raw .- a_f)
        end
        a_series[k, :] .= a_f

        u_cmd_di = controller_command_to_di_input(env, x_local, u_outer_vec)
        if env.integrator == INTEGRATOR_RK4
            finp_step = t -> u_cmd_di
            fdyn_return = (dx, x, u, t) -> vec(a10_di!(dx, x, u, t, env))
            x_next, xdot_next = rk4(fdyn_return, finp_step, t_local, dt_trial, xdot_local, x_local, zeros(4))
            x_local .= x_next
            xdot_local .= xdot_next
        else
            a10_di!(xdot_local, x_local, u_cmd_di, t_local, env)
            x_local .+= dt_trial .* xdot_local
        end
        t_local += dt_trial
    end

    return a_series, collect(0.0:dt_trial:(steps - 1) * dt_trial)
end

function estimate_indi_lag_s(
    time_vec::AbstractVector{<:Real},
    series::AbstractVector{<:Real},
    target_val::Real,
    t_ignore::Real,
)
    if abs(float(target_val)) <= 1e-6
        return NaN
    end
    target_mag = 0.632 * abs(float(target_val))
    for (idx, t_val) in enumerate(time_vec)
        if float(t_val) < float(t_ignore)
            continue
        end
        if abs(float(series[idx])) >= target_mag
            return float(t_val)
        end
    end
    return NaN
end

function calibrate_outer_indi_effectiveness!(env::TD3Env)
    ctl = env.baseline_controller
    if ctl === nothing || ctl.cfg.mode != BASELINE_MODE_INDI
        return nothing
    end

    saved_ceti_input = isdefined(@__MODULE__, :CETI_INPUT_FN) ? CETI_INPUT_FN : (t -> zeros(4))
    saved_ge_enabled = isdefined(@__MODULE__, :GE_ENABLED) ? GE_ENABLED : false
    u_trim = controller_reset_command(ctl)
    G_hat = zeros(3, 3)
    lag_est = fill(NaN, 3)
    sign_sanity = zeros(3)

    try
        global CETI_INPUT_FN = t -> zeros(4)
        global GE_ENABLED = false

        base_series, time_vec = simulate_outer_command_trial(
            env,
            u_trim,
            ctl.cfg.indi_calib_duration_s,
            ctl.cfg.indi_vel_lpf_tau_s,
            ctl.cfg.indi_acc_lpf_tau_s,
        )
        t0 = ctl.cfg.indi_calib_window_s[1]
        t1 = ctl.cfg.indi_calib_window_s[2]
        window_idx = findall(t -> t >= t0 && t <= t1, time_vec)
        if isempty(window_idx)
            error("indi_outerloop calibration window [$(t0), $(t1)] produced no samples at dt=$(env.dt)")
        end
        base_mean = vec(mean(base_series[window_idx, :], dims=1))

        for (col_idx, delta_cmd) in enumerate(ctl.cfg.indi_calib_delta_cmd)
            up = copy(u_trim)
            um = copy(u_trim)
            up[col_idx] += delta_cmd
            um[col_idx] -= delta_cmd
            plus_series, plus_time = simulate_outer_command_trial(
                env,
                up,
                ctl.cfg.indi_calib_duration_s,
                ctl.cfg.indi_vel_lpf_tau_s,
                ctl.cfg.indi_acc_lpf_tau_s,
            )
            minus_series, _ = simulate_outer_command_trial(
                env,
                um,
                ctl.cfg.indi_calib_duration_s,
                ctl.cfg.indi_vel_lpf_tau_s,
                ctl.cfg.indi_acc_lpf_tau_s,
            )
            plus_mean = vec(mean(plus_series[window_idx, :], dims=1))
            minus_mean = vec(mean(minus_series[window_idx, :], dims=1))
            G_hat[:, col_idx] .= (plus_mean .- minus_mean) ./ (2.0 * delta_cmd)

            dom_row = col_idx == 1 ? 2 : (col_idx == 2 ? 1 : 3)
            dom_resp = plus_series[:, dom_row] .- base_mean[dom_row]
            dom_gain = (plus_mean[dom_row] - base_mean[dom_row])
            lag_est[col_idx] = estimate_indi_lag_s(plus_time, dom_resp, dom_gain, ctl.cfg.indi_calib_ignore_s)
        end

        sign_sanity .= [sign(G_hat[2, 1]), sign(G_hat[1, 2]), sign(G_hat[3, 3])]
        use_fallback = any(!isfinite, G_hat)
        if !use_fallback
            sv = svd(G_hat).S
            use_fallback = minimum(abs.(sv)) < 0.15 || maximum(abs.(sv)) / max(minimum(abs.(sv)), 1e-6) > 80.0
        end

        if use_fallback
            set_indi_effectiveness!(ctl, fallback_outer_indi_effectiveness(); status="fallback", sign_sanity=sign_sanity, lag_estimate_s=lag_est)
        else
            set_indi_effectiveness!(ctl, G_hat; status="calibrated", sign_sanity=sign_sanity, lag_estimate_s=lag_est)
        end
        return (
            G_hat=copy(ctl.indi_G_hat),
            G_inv=copy(ctl.indi_G_inv),
            status=ctl.indi_calibration_status,
            sign_sanity=copy(ctl.indi_sign_sanity),
            lag_estimate_s=copy(ctl.indi_lag_estimate_s),
        )
    catch err
        set_indi_effectiveness!(ctl, fallback_outer_indi_effectiveness(); status="fallback_error")
        @warn "indi_outerloop calibration failed; using fallback outer effectiveness." exception=(err, catch_backtrace())
        return (
            G_hat=copy(ctl.indi_G_hat),
            G_inv=copy(ctl.indi_G_inv),
            status=ctl.indi_calibration_status,
            sign_sanity=copy(ctl.indi_sign_sanity),
            lag_estimate_s=copy(ctl.indi_lag_estimate_s),
        )
    finally
        global CETI_INPUT_FN = saved_ceti_input
        global GE_ENABLED = saved_ge_enabled
        reset_controller_state!(ctl)
    end
end

function reduced_di_substep_terms(
    x::AbstractVector{<:Real},
    u_curr::AbstractVector{<:Real},
    t::Real,
    env::TD3Env,
)
    u_b = float(x[1]); v = float(x[2]); w = float(x[3])
    p = float(x[4]); q = float(x[5]); r = float(x[6])
    phi = float(x[7]); theta = float(x[8]); psi = float(x[9])
    b1s = float(x[13]); b0d = float(x[14])

    x10_abs = [u_b, v, w, p, q, r, phi, theta, b1s, b0d]
    x10 = x10_abs .- env.x0_red

    off = NX_EXT
    p_cmd = float(x[off + 1])
    intperr = float(x[off + 2])
    q_cmd = float(x[off + 3])
    intqerr = float(x[off + 4])
    r_cmd = float(x[off + 5])
    intrerr = float(x[off + 6])
    delta_lat_f = float(x[off + 7])
    delta_lon_f = float(x[off + 8])
    delta_ped_f = float(x[off + 9])
    w_cmd = float(x[off + 10])
    intwerr = float(x[off + 11])

    delta_lat_cmd = float(u_curr[1]) - delta_lat_f
    delta_lon_cmd = float(u_curr[2]) - delta_lon_f
    delta_ped_cmd = float(u_curr[4]) - delta_ped_f

    pdot_cmd = -p_cmd / tau_p_trace + k_lat * delta_lat_cmd / tau_p_trace
    qdot_cmd = -q_cmd / tau_q_trace + k_lon * delta_lon_cmd / tau_q_trace
    rdot_cmd = -r_cmd / tau_r_trace + k_ped * delta_ped_cmd / tau_r_trace

    nu_p = pdot_cmd + kp_roll * (p_cmd - p) + ki_roll * intperr
    nu_q = qdot_cmd + kp_pitch * (q_cmd - q) + ki_pitch * intqerr
    nu_r = rdot_cmd + kp_yaw * (r_cmd - r) + ki_yaw * intrerr

    if env.z_di_enabled
        w_ref = clamp(float(u_curr[3]), -env.z_di_wref_limit_fps, env.z_di_wref_limit_fps)
        tau_w = max(env.z_di_cmd_tau_s, 1e-3)
        intwerr_eff = clamp(float(intwerr), -env.z_di_int_limit, env.z_di_int_limit)
        wdot_cmd = (w_ref - w_cmd) / tau_w
        nu_w = wdot_cmd + env.z_di_kp * (w_cmd - w) + env.z_di_ki * intwerr_eff
        nu_wpqr = [nu_w, nu_p, nu_q, nu_r]
        delta_u_wpqr = env.CBinvWPQR * (nu_wpqr - env.CAwPQR * [w, p, q, r])
        u_ctrl = [delta_u_wpqr[1] + delta_lat_f; delta_u_wpqr[2] + delta_lon_f; delta_u_wpqr[3]; delta_u_wpqr[4] + delta_ped_f]
    else
        nu = [nu_p, nu_q, nu_r]
        delta_u_pqr = env.CBinv10 * (nu - env.CA10 * [p, q, r])
        u_ctrl = [delta_u_pqr[1] + delta_lat_f; delta_u_pqr[2] + delta_lon_f; float(u_curr[3]); delta_u_pqr[3] + delta_ped_f]
        w_ref = float(u_curr[3])
        wdot_cmd = 0.0
        nu_w = 0.0
    end

    if isdefined(@__MODULE__, :CETI_INPUT_FN)
        u_ceti = CETI_INPUT_FN(float(t))
        u_ctrl = u_ctrl .+ [u_ceti[2], u_ceti[1], u_ceti[3], u_ceti[4]]
    end

    xdot10 = env.A10 * x10 + env.B10 * u_ctrl
    vx = u_b * cos(theta) * cos(psi) +
         v * (sin(phi) * sin(theta) * cos(psi) - cos(phi) * sin(psi)) +
         w * (cos(phi) * sin(theta) * cos(psi) + sin(phi) * sin(psi))
    vy = u_b * cos(theta) * sin(psi) +
         v * (sin(phi) * sin(theta) * sin(psi) + cos(phi) * cos(psi)) +
         w * (cos(phi) * sin(theta) * sin(psi) - sin(phi) * cos(psi))
    vz = -u_b * sin(theta) +
         v * sin(phi) * cos(theta) +
         w * cos(phi) * cos(theta)

    return (
        xdot10=xdot10,
        u_ctrl=u_ctrl,
        v_inertial=[vx, vy, vz],
        w_ref=w_ref,
        w_cmd=w_cmd,
        nu_w=nu_w,
        wdot_cmd=wdot_cmd,
    )
end

function fullorder_di_substep_terms(
    x::AbstractVector{<:Real},
    u_curr::AbstractVector{<:Real},
    t::Real,
    env::TD3Env,
)
    u_b = float(x[1]); v = float(x[2]); w = float(x[3])
    p = float(x[4]); q = float(x[5]); r = float(x[6])
    phi = float(x[7]); theta = float(x[8]); psi = float(x[9])

    off = NSTATES
    p_cmd = float(x[off + 1])
    intperr = float(x[off + 2])
    q_cmd = float(x[off + 3])
    intqerr = float(x[off + 4])
    r_cmd = float(x[off + 5])
    intrerr = float(x[off + 6])
    delta_lat_f = float(x[off + 7])
    delta_lon_f = float(x[off + 8])
    delta_ped_f = float(x[off + 9])
    w_cmd = float(x[off + 10])
    intwerr = float(x[off + 11])

    delta_lat_cmd = float(u_curr[1]) - delta_lat_f
    delta_lon_cmd = float(u_curr[2]) - delta_lon_f
    delta_ped_cmd = float(u_curr[4]) - delta_ped_f

    pdot_cmd = -p_cmd / tau_p_trace + k_lat * delta_lat_cmd / tau_p_trace
    qdot_cmd = -q_cmd / tau_q_trace + k_lon * delta_lon_cmd / tau_q_trace
    rdot_cmd = -r_cmd / tau_r_trace + k_ped * delta_ped_cmd / tau_r_trace

    nu_p = pdot_cmd + kp_roll * (p_cmd - p) + ki_roll * intperr
    nu_q = qdot_cmd + kp_pitch * (q_cmd - q) + ki_pitch * intqerr
    nu_r = rdot_cmd + kp_yaw * (r_cmd - r) + ki_yaw * intrerr

    z_di_active = env.z_di_enabled && env.baseline_controller !== nothing &&
        controller_output_semantics(env.baseline_controller) == BASELINE_OUTPUT_OUTER_CMD
    if z_di_active
        w_ref = clamp(float(u_curr[3]), -env.z_di_wref_limit_fps, env.z_di_wref_limit_fps)
        tau_w = max(env.z_di_cmd_tau_s, 1e-3)
        intwerr_eff = clamp(float(intwerr), -env.z_di_int_limit, env.z_di_int_limit)
        wdot_cmd = (w_ref - w_cmd) / tau_w
        nu_w = wdot_cmd + env.z_di_kp * (w_cmd - w) + env.z_di_ki * intwerr_eff
        nu_wpqr = [nu_w, nu_p, nu_q, nu_r]
        delta_u_wpqr = env.CBinvWPQR * (nu_wpqr - env.CAwPQR * [w, p, q, r])
        u_ctrl_nominal = [
            delta_u_wpqr[1] + delta_lat_f,
            delta_u_wpqr[2] + delta_lon_f,
            delta_u_wpqr[3],
            delta_u_wpqr[4] + delta_ped_f,
        ]
    else
        nu = [nu_p, nu_q, nu_r]
        delta_u_pqr = env.CBinv10 * (nu - env.CA10 * [p, q, r])
        u_ctrl_nominal = [
            delta_u_pqr[1] + delta_lat_f,
            delta_u_pqr[2] + delta_lon_f,
            float(u_curr[3]),
            delta_u_pqr[3] + delta_ped_f,
        ]
        w_ref = float(u_curr[3])
        wdot_cmd = 0.0
        nu_w = 0.0
    end

    u_ctrl = copy(u_ctrl_nominal)
    if isdefined(@__MODULE__, :CETI_INPUT_FN)
        u_ceti = CETI_INPUT_FN(float(t))
        u_ctrl = u_ctrl .+ [u_ceti[2], u_ceti[1], u_ceti[3], u_ceti[4]]
    end

    vx = u_b * cos(theta) * cos(psi) +
         v * (sin(phi) * sin(theta) * cos(psi) - cos(phi) * sin(psi)) +
         w * (cos(phi) * sin(theta) * cos(psi) + sin(phi) * sin(psi))
    vy = u_b * cos(theta) * sin(psi) +
         v * (sin(phi) * sin(theta) * sin(psi) + cos(phi) * cos(psi)) +
         w * (cos(phi) * sin(theta) * sin(psi) - sin(phi) * cos(psi))
    vz = -u_b * sin(theta) +
         v * sin(phi) * cos(theta) +
         w * cos(phi) * cos(theta)

    V = sqrt(u_b^2 + v^2 + w^2) / 1.688
    q_cmd_dot = if V < 40
        qdot_cmd
    elseif V < 60
        qdot_cmd + r * sin(phi) * ((V - 40) / (60 - 40))
    else
        qdot_cmd + r * sin(phi)
    end
    r_cmd_dot = if V < 40
        rdot_cmd
    elseif V < 60
        rdot_cmd + g / (V * 1.688) * phi * ((V - 40) / (60 - 40))
    else
        rdot_cmd + g / (V * 1.688) * phi
    end

    return (
        u_ctrl=u_ctrl,
        u_ctrl_nominal=u_ctrl_nominal,
        v_inertial=[vx, vy, vz],
        w_ref=w_ref,
        w_cmd=w_cmd,
        nu_w=nu_w,
        wdot_cmd=wdot_cmd,
        pdot_cmd=pdot_cmd,
        q_cmd=q_cmd,
        q_cmd_dot=q_cmd_dot,
        p_cmd=p_cmd,
        r_cmd=r_cmd,
        r_cmd_dot=r_cmd_dot,
        delta_lat_f=delta_lat_f,
        delta_lon_f=delta_lon_f,
        delta_ped_f=delta_ped_f,
        p=p,
        q=q,
        r=r,
        w=w,
    )
end

function fullorder_direct_plant_terms(
    x::AbstractVector{<:Real},
    u_curr::AbstractVector{<:Real},
    t::Real,
    env::TD3Env,
)
    vx, vy, vz = calc_inertial_vel(x)
    return (
        u_ctrl=collect(float.(u_curr)),
        u_ctrl_nominal=collect(float.(u_curr)),
        v_inertial=[vx, vy, vz],
        w_ref=float(u_curr[3]),
        w_cmd=float(u_curr[3]),
        nu_w=0.0,
        wdot_cmd=0.0,
        pdot_cmd=0.0,
        q_cmd=0.0,
        q_cmd_dot=0.0,
        p_cmd=0.0,
        r_cmd=0.0,
        r_cmd_dot=0.0,
        delta_lat_f=float(u_curr[1]),
        delta_lon_f=float(u_curr[2]),
        delta_ped_f=float(u_curr[4]),
        p=float(x[4]),
        q=float(x[5]),
        r=float(x[6]),
        w=float(x[3]),
    )
end

function fullorder_di!(dx, x, u_curr, t, env::TD3Env)
    terms = fullorder_di_substep_terms(x, u_curr, t, env)
    der = GenHel!(dx[1:NSTATES], x[1:NSTATES], terms.u_ctrl_nominal, t)
    off = NSTATES

    dx .= 0.0
    dx[1:NSTATES] = der
    dx[off + 1] = terms.pdot_cmd
    dx[off + 2] = terms.p_cmd - terms.p
    dx[off + 3] = terms.q_cmd_dot
    dx[off + 4] = terms.q_cmd - terms.q
    dx[off + 5] = terms.r_cmd_dot
    dx[off + 6] = terms.r_cmd - terms.r
    dx[off + 7] = (float(u_curr[1]) - terms.delta_lat_f) / tau_u_trace
    dx[off + 8] = (float(u_curr[2]) - terms.delta_lon_f) / tau_u_trace
    dx[off + 9] = (float(u_curr[4]) - terms.delta_ped_f) / tau_u_trace
    dx[off + 10] = env.z_di_enabled ? terms.wdot_cmd : 0.0
    dx[off + 11] = env.z_di_enabled ? clamp(terms.w_cmd - terms.w, -5.0, 5.0) : 0.0
    return dx
end

function fullorder_direct_plant!(dx, x, u_curr, t, env::TD3Env)
    dx .= 0.0
    dx[1:NSTATES] .= GenHel!(dx[1:NSTATES], x[1:NSTATES], collect(float.(u_curr)), t)
    return dx
end

function integrate_reduced_trial_step!(
    x_local::Vector{Float64},
    xdot_local::Vector{Float64},
    u_cmd_di::AbstractVector{<:Real},
    t_local::Real,
    env::TD3Env,
)
    if env.integrator == INTEGRATOR_RK4
        finp_step = t -> collect(float.(u_cmd_di))
        fdyn_return = (dx, x, u, t) -> vec(a10_di!(dx, x, u, t, env))
        x_next, xdot_next = rk4(fdyn_return, finp_step, float(t_local), env.dt, xdot_local, x_local, zeros(4))
        x_local .= x_next
        xdot_local .= xdot_next
    else
        a10_di!(xdot_local, x_local, u_cmd_di, float(t_local), env)
        x_local .+= env.dt .* xdot_local
    end
    return x_local, xdot_local
end

function capture_outer_command_trace(
    env::TD3Env,
    u_outer_target::AbstractVector{<:Real};
    duration_s::Real=0.80,
    tau_v_s::Real=0.06,
    tau_a_s::Real=0.08,
    trial_tag::AbstractString="trial",
    trial_seed::Int=0,
)
    ctl = env.baseline_controller
    ctl !== nothing || error("capture_outer_command_trace requires a baseline controller")
    steps = max(1, Int(cld(float(duration_s), max(env.dt, 1e-6))))
    x_local = trim_extended_state(env)
    xdot_local = zeros(length(x_local))
    t_local = 0.0
    u_target = collect(float.(u_outer_target))
    u_lower, u_upper, u_rate = command_limits(env)
    u_prev = controller_reset_command(ctl)
    alpha_v = clamp(env.dt / (max(float(tau_v_s), 0.0) + env.dt), 0.0, 1.0)
    alpha_a = clamp(env.dt / (max(float(tau_a_s), 0.0) + env.dt), 0.0, 1.0)
    v_f = zeros(3)
    a_f = zeros(3)
    have_filter_state = false

    time_s = zeros(steps)
    u_outer_raw = zeros(steps, 4)
    u_outer_proj = zeros(steps, 4)
    u_cmd_di_hist = zeros(steps, 4)
    u_ctrl_hist = zeros(steps, 4)
    v_raw_hist = zeros(steps, 3)
    v_f_hist = zeros(steps, 3)
    a_raw_hist = zeros(steps, 3)
    a_f_hist = zeros(steps, 3)
    xdot10_hist = zeros(steps, 6)
    rate_flag_hist = falses(steps, 4)
    mag_flag_hist = falses(steps, 4)

    for k in 1:steps
        du_max = u_rate .* env.dt
        u_rate_limited = clamp.(u_target, u_prev .- du_max, u_prev .+ du_max)
        u_proj = clamp.(u_rate_limited, u_lower, u_upper)
        rate_flags = abs.(u_rate_limited .- u_target) .> 1e-9
        mag_flags = abs.(u_proj .- u_rate_limited) .> 1e-9
        u_cmd_di = controller_command_to_di_input(env, x_local, u_proj)
        terms = reduced_di_substep_terms(x_local, u_cmd_di, t_local, env)

        v_raw = collect(float.(terms.v_inertial)) .* FT2M
        if !have_filter_state
            v_f .= v_raw
            a_f .= 0.0
            a_raw = zeros(3)
            have_filter_state = true
        else
            v_prev = copy(v_f)
            v_f .+= alpha_v .* (v_raw .- v_f)
            a_raw = (v_f .- v_prev) ./ env.dt
            a_f .+= alpha_a .* (a_raw .- a_f)
        end

        time_s[k] = t_local
        u_outer_raw[k, :] .= u_target
        u_outer_proj[k, :] .= u_proj
        u_cmd_di_hist[k, :] .= u_cmd_di
        u_ctrl_hist[k, :] .= terms.u_ctrl
        v_raw_hist[k, :] .= v_raw
        v_f_hist[k, :] .= v_f
        a_raw_hist[k, :] .= a_raw
        a_f_hist[k, :] .= a_f
        xdot10_hist[k, :] .= terms.xdot10[1:6]
        rate_flag_hist[k, :] .= rate_flags
        mag_flag_hist[k, :] .= mag_flags

        integrate_reduced_trial_step!(x_local, xdot_local, u_cmd_di, t_local, env)
        u_prev .= u_proj
        t_local += env.dt
    end

    metadata = Dict(
        "trial_tag" => String(trial_tag),
        "trial_seed" => Int(trial_seed),
        "dt" => float(env.dt),
        "frame_skip" => Int(env.frame_skip),
        "enable_ceti" => Bool(env.enable_ceti),
        "enable_ground_effect" => Bool(isdefined(@__MODULE__, :GE_ENABLED) ? GE_ENABLED : false),
        "trim_state" => collect(float.(env.x0_trim)),
        "trim_outer_cmd" => controller_reset_command(ctl),
    )

    return Dict(
        "metadata" => metadata,
        "time_s" => time_s,
        "u_outer_raw" => u_outer_raw,
        "u_outer_proj" => u_outer_proj,
        "u_cmd_di" => u_cmd_di_hist,
        "u_ctrl" => u_ctrl_hist,
        "v_raw" => v_raw_hist,
        "v_f" => v_f_hist,
        "a_raw" => a_raw_hist,
        "a_f" => a_f_hist,
        "xdot10_1_6" => xdot10_hist,
        "rate_limit_flags" => rate_flag_hist,
        "magnitude_limit_flags" => mag_flag_hist,
    )
end

function window_indices(time_vec::AbstractVector{<:Real}, window_s::AbstractVector{<:Real})
    t0 = float(window_s[1]); t1 = float(window_s[2])
    return findall(t -> float(t) >= t0 && float(t) <= t1, time_vec)
end

function fit_error_for_model(
    G_model::AbstractMatrix{<:Real},
    samples::Vector{NamedTuple},
)
    isempty(samples) && return Inf
    sq_err = 0.0
    sq_ref = 0.0
    count = 0
    for sample in samples
        pred = collect(float.(G_model[:, sample.channel])) .* float(sample.delta_u_applied)
        meas = collect(float.(sample.delta_a))
        sq_err += sum((meas .- pred) .^ 2)
        sq_ref += sum(meas .^ 2)
        count += length(meas)
    end
    return sqrt(sq_err / max(count, 1)) / max(sqrt(sq_ref / max(count, 1)), 1e-6)
end

function dominant_output_index(input_idx::Int)
    return input_idx == 1 ? 2 : (input_idx == 2 ? 1 : 3)
end

function identify_outer_indi_closed_loop!(
    env::TD3Env;
    repeats::Int=3,
    phi_amplitudes_deg::AbstractVector{<:Real}=[1.5, 2.0, 2.5],
    theta_amplitudes_deg::AbstractVector{<:Real}=[1.5, 2.0, 2.5],
    vz_amplitudes_mps::AbstractVector{<:Real}=[0.05, 0.08, 0.12],
    duration_s::Real=0.80,
    ignore_s::Real=0.10,
    window_s::AbstractVector{<:Real}=[0.16, 0.36],
    tau_v_s::Real=0.06,
    tau_a_s::Real=0.08,
)
    ctl = env.baseline_controller
    ctl !== nothing || error("identify_outer_indi_closed_loop! requires a baseline controller")

    saved_ceti_input = isdefined(@__MODULE__, :CETI_INPUT_FN) ? CETI_INPUT_FN : (t -> zeros(4))
    saved_ge_enabled = isdefined(@__MODULE__, :GE_ENABLED) ? GE_ENABLED : false
    u_trim = controller_reset_command(ctl)
    traces = Vector{Dict{String, Any}}()
    samples = NamedTuple[]
    per_element_values = [Float64[] for _ in 1:9]
    tau_samples = [Float64[] for _ in 1:3]

    amplitudes = (
        collect(float.(phi_amplitudes_deg)) .* D2R,
        collect(float.(theta_amplitudes_deg)) .* D2R,
        collect(float.(vz_amplitudes_mps)),
    )

    try
        global CETI_INPUT_FN = t -> zeros(4)
        global GE_ENABLED = false

        base_trace = capture_outer_command_trace(
            env,
            u_trim;
            duration_s=duration_s,
            tau_v_s=tau_v_s,
            tau_a_s=tau_a_s,
            trial_tag="base",
            trial_seed=0,
        )
        push!(traces, base_trace)
        idx_window = window_indices(base_trace["time_s"], window_s)
        isempty(idx_window) && error("identification window $(window_s) produced no samples")
        a_base = vec(mean(base_trace["a_f"][idx_window, :], dims=1))

        for channel in 1:3
            for amp in amplitudes[channel]
                for rep in 1:max(repeats, 1)
                    u_plus = copy(u_trim)
                    u_minus = copy(u_trim)
                    u_plus[channel] += amp
                    u_minus[channel] -= amp

                    trace_plus = capture_outer_command_trace(
                        env,
                        u_plus;
                        duration_s=duration_s,
                        tau_v_s=tau_v_s,
                        tau_a_s=tau_a_s,
                        trial_tag="ch$(channel)_amp$(round(amp, digits=6))_plus_rep$(rep)",
                        trial_seed=rep,
                    )
                    trace_minus = capture_outer_command_trace(
                        env,
                        u_minus;
                        duration_s=duration_s,
                        tau_v_s=tau_v_s,
                        tau_a_s=tau_a_s,
                        trial_tag="ch$(channel)_amp$(round(amp, digits=6))_minus_rep$(rep)",
                        trial_seed=rep,
                    )
                    push!(traces, trace_plus)
                    push!(traces, trace_minus)

                    a_plus = vec(mean(trace_plus["a_f"][idx_window, :], dims=1))
                    a_minus = vec(mean(trace_minus["a_f"][idx_window, :], dims=1))
                    u_plus_mean = vec(mean(trace_plus["u_outer_proj"][idx_window, 1:3], dims=1))
                    u_minus_mean = vec(mean(trace_minus["u_outer_proj"][idx_window, 1:3], dims=1))
                    delta_u_applied = u_plus_mean[channel] - u_minus_mean[channel]
                    abs(delta_u_applied) <= 1e-8 && continue

                    delta_a = a_plus .- a_minus
                    g_col = delta_a ./ delta_u_applied
                    for row in 1:3
                        push!(per_element_values[(channel - 1) * 3 + row], g_col[row])
                    end

                    dom_out = dominant_output_index(channel)
                    tau_plus = estimate_indi_lag_s(
                        trace_plus["time_s"],
                        trace_plus["a_f"][:, dom_out] .- a_base[dom_out],
                        a_plus[dom_out] - a_base[dom_out],
                        ignore_s,
                    )
                    tau_minus = estimate_indi_lag_s(
                        trace_minus["time_s"],
                        trace_minus["a_f"][:, dom_out] .- a_base[dom_out],
                        a_minus[dom_out] - a_base[dom_out],
                        ignore_s,
                    )
                    tau_candidates = filter(isfinite, [tau_plus, tau_minus])
                    !isempty(tau_candidates) && push!(tau_samples[channel], median(tau_candidates))

                    push!(samples, (
                        channel=channel,
                        amplitude=amp,
                        repeat=rep,
                        delta_u_applied=delta_u_applied,
                        delta_a=delta_a,
                        g_col=g_col,
                    ))
                end
            end
        end

        G_full = zeros(3, 3)
        G_full_std = zeros(3, 3)
        for channel in 1:3
            for row in 1:3
                vals = per_element_values[(channel - 1) * 3 + row]
                if isempty(vals)
                    G_full[row, channel] = ctl.cfg.indi_g_hat_default[row, channel]
                    G_full_std[row, channel] = NaN
                else
                    G_full[row, channel] = median(vals)
                    G_full_std[row, channel] = length(vals) > 1 ? std(vals) : 0.0
                end
            end
        end

        g_phi = G_full[2, 1]
        g_theta = G_full[1, 2]
        k_vz = G_full[3, 3]
        G_struct = [
            0.0 g_theta 0.0;
            g_phi 0.0 0.0;
            0.0 0.0 k_vz
        ]
        G_diaglike = copy(G_struct)
        fit_full = fit_error_for_model(G_full, samples)
        fit_struct = fit_error_for_model(G_struct, samples)
        fit_diaglike = fit_error_for_model(G_diaglike, samples)
        offdiag_ratio = [
            maximum(abs.([G_full[1, 1], G_full[3, 1]])) / max(abs(g_phi), 1e-6),
            maximum(abs.([G_full[2, 2], G_full[3, 2]])) / max(abs(g_theta), 1e-6),
            maximum(abs.([G_full[1, 3], G_full[2, 3]])) / max(abs(k_vz), 1e-6),
        ]

        chosen_model = if maximum(offdiag_ratio) <= 0.18 && fit_struct <= 1.15 * fit_full
            "structured"
        else
            "full"
        end
        G_candidate = chosen_model == "structured" ? G_struct : G_full
        tau_xyz = [
            isempty(tau_samples[1]) ? ctl.cfg.indi_tau_xyz_s[1] : median(tau_samples[1]),
            isempty(tau_samples[2]) ? ctl.cfg.indi_tau_xyz_s[2] : median(tau_samples[2]),
            isempty(tau_samples[3]) ? ctl.cfg.indi_tau_xyz_s[3] : median(tau_samples[3]),
        ]
        tau_candidate_xyz = copy(tau_xyz)
        delay_steps_xyz = round.(Int, tau_xyz ./ max(env.dt, 1e-6))
        sign_sanity = [sign(G_candidate[2, 1]), sign(G_candidate[1, 2]), sign(G_candidate[3, 3])]
        # Repo-consistent hover sign check:
        # positive phi_c mainly drives +a_y, positive theta_c mainly drives -a_x,
        # and positive vz_c should drive +a_z in the NED convention used here.
        expected_signs = [1.0, -1.0, 1.0]
        trustworthy_xy = all(isfinite, G_candidate[:, 1:2]) &&
            sign_sanity[1] == expected_signs[1] &&
            sign_sanity[2] == expected_signs[2] &&
            abs(G_candidate[2, 1]) > 1.0 &&
            abs(G_candidate[1, 2]) > 1.0
        trustworthy_z = isfinite(G_candidate[3, 3]) &&
            sign_sanity[3] == expected_signs[3] &&
            abs(G_candidate[3, 3]) > 0.3

        G_hat = copy(G_candidate)
        if trustworthy_xy
            status = "identified_$(chosen_model)"
            if !trustworthy_z
                G_hat[1, 3] = 0.0
                G_hat[2, 3] = 0.0
                G_hat[3, 3] = ctl.cfg.indi_g_hat_default[3, 3]
                tau_xyz[3] = ctl.cfg.indi_tau_xyz_s[3]
                delay_steps_xyz = round.(Int, tau_xyz ./ max(env.dt, 1e-6))
                status *= "_xy_default_z"
            end
            ctl.cfg.indi_vel_lpf_tau_s = float(tau_v_s)
            ctl.cfg.indi_acc_lpf_tau_s = float(tau_a_s)
            ctl.cfg.indi_lambda_reg = 0.10
            ctl.cfg.indi_k_indi .= [0.18, 0.14, 0.12]
            ctl.cfg.indi_g_hat_default .= G_hat
            ctl.cfg.indi_tau_xyz_s .= tau_xyz
            set_indi_effectiveness!(ctl, G_hat; status=status, sign_sanity=sign_sanity, lag_estimate_s=tau_xyz)
        else
            G_hat = copy(ctl.cfg.indi_g_hat_default)
            tau_xyz = copy(ctl.cfg.indi_tau_xyz_s)
            delay_steps_xyz = round.(Int, tau_xyz ./ max(env.dt, 1e-6))
            chosen_model = "fallback_default"
            set_indi_effectiveness!(ctl, G_hat; status="fallback_identification_untrusted", sign_sanity=sign_sanity, lag_estimate_s=tau_xyz)
        end

        return Dict(
            "traces" => traces,
            "samples" => samples,
            "tested_amplitudes" => Dict(
                "phi_deg" => collect(float.(phi_amplitudes_deg)),
                "theta_deg" => collect(float.(theta_amplitudes_deg)),
                "vz_mps" => collect(float.(vz_amplitudes_mps)),
            ),
            "repeats" => Int(repeats),
            "duration_s" => float(duration_s),
            "ignore_s" => float(ignore_s),
            "window_s" => collect(float.(window_s)),
            "tau_filters_s" => [float(tau_v_s), float(tau_a_s)],
            "G_full" => G_full,
            "G_full_std" => G_full_std,
            "G_struct" => G_struct,
            "G_diaglike" => G_diaglike,
            "fit_full" => fit_full,
            "fit_struct" => fit_struct,
            "fit_diaglike" => fit_diaglike,
            "offdiag_ratio" => offdiag_ratio,
            "sign_sanity" => sign_sanity,
            "expected_signs" => expected_signs,
            "trustworthy_xy" => trustworthy_xy,
            "trustworthy_z" => trustworthy_z,
            "G_candidate" => G_candidate,
            "tau_xyz_s" => tau_xyz,
            "tau_candidate_xyz_s" => tau_candidate_xyz,
            "delay_steps_xyz" => delay_steps_xyz,
            "chosen_model" => chosen_model,
            "chosen_G_hat" => G_hat,
            "status" => String(ctl.indi_calibration_status),
        )
    finally
        global CETI_INPUT_FN = saved_ceti_input
        global GE_ENABLED = saved_ge_enabled
        reset_controller_state!(ctl)
    end
end

function identify_vertical_vz_speed_channel!(
    env::TD3Env;
    repeats::Int=3,
    vz_amplitudes_mps::AbstractVector{<:Real}=[0.04, 0.06, 0.08, 0.12],
    duration_s::Real=1.60,
    ignore_s::Real=0.15,
    window_s::AbstractVector{<:Real}=[0.35, 1.10],
    tau_v_s::Real=0.06,
    tau_a_s::Real=0.08,
)
    ctl = env.baseline_controller
    ctl !== nothing || error("identify_vertical_vz_speed_channel! requires a baseline controller")

    saved_ceti_input = isdefined(@__MODULE__, :CETI_INPUT_FN) ? CETI_INPUT_FN : (t -> zeros(4))
    saved_ge_enabled = isdefined(@__MODULE__, :GE_ENABLED) ? GE_ENABLED : false
    u_trim = controller_reset_command(ctl)
    traces = Vector{Dict{String, Any}}()
    kvz_samples = Float64[]
    tau_samples = Float64[]

    try
        global CETI_INPUT_FN = t -> zeros(4)
        global GE_ENABLED = false

        base_trace = capture_outer_command_trace(
            env,
            u_trim;
            duration_s=duration_s,
            tau_v_s=tau_v_s,
            tau_a_s=tau_a_s,
            trial_tag="vz_speed_base",
            trial_seed=0,
        )
        push!(traces, base_trace)
        idx_window = window_indices(base_trace["time_s"], window_s)
        isempty(idx_window) && error("vertical identification window $(window_s) produced no samples")
        vz_base = vec(mean(base_trace["v_f"][idx_window, :], dims=1))[3]

        for amp in collect(float.(vz_amplitudes_mps))
            for rep in 1:max(repeats, 1)
                u_plus = copy(u_trim)
                u_minus = copy(u_trim)
                u_plus[3] += amp
                u_minus[3] -= amp

                trace_plus = capture_outer_command_trace(
                    env,
                    u_plus;
                    duration_s=duration_s,
                    tau_v_s=tau_v_s,
                    tau_a_s=tau_a_s,
                    trial_tag="vz_speed_amp$(round(amp, digits=6))_plus_rep$(rep)",
                    trial_seed=rep,
                )
                trace_minus = capture_outer_command_trace(
                    env,
                    u_minus;
                    duration_s=duration_s,
                    tau_v_s=tau_v_s,
                    tau_a_s=tau_a_s,
                    trial_tag="vz_speed_amp$(round(amp, digits=6))_minus_rep$(rep)",
                    trial_seed=rep,
                )
                push!(traces, trace_plus)
                push!(traces, trace_minus)

                vz_plus = vec(mean(trace_plus["v_f"][idx_window, :], dims=1))[3]
                vz_minus = vec(mean(trace_minus["v_f"][idx_window, :], dims=1))[3]
                u_plus_mean = vec(mean(trace_plus["u_outer_proj"][idx_window, 1:3], dims=1))[3]
                u_minus_mean = vec(mean(trace_minus["u_outer_proj"][idx_window, 1:3], dims=1))[3]
                delta_u = u_plus_mean - u_minus_mean
                abs(delta_u) <= 1e-8 && continue

                push!(kvz_samples, (vz_plus - vz_minus) / delta_u)

                tau_plus = estimate_indi_lag_s(
                    trace_plus["time_s"],
                    trace_plus["v_f"][:, 3] .- vz_base,
                    vz_plus - vz_base,
                    ignore_s,
                )
                tau_minus = estimate_indi_lag_s(
                    trace_minus["time_s"],
                    trace_minus["v_f"][:, 3] .- vz_base,
                    vz_minus - vz_base,
                    ignore_s,
                )
                for tau_val in (tau_plus, tau_minus)
                    isfinite(tau_val) && push!(tau_samples, tau_val)
                end
            end
        end

        kvz_ident = isempty(kvz_samples) ? NaN : median(kvz_samples)
        tau_ident = isempty(tau_samples) ? NaN : median(tau_samples)
        ctl.indi_kvz_speed_ident = kvz_ident
        ctl.indi_tau_vz_speed_ident = tau_ident

        return Dict(
            "traces" => traces,
            "tested_amplitudes_mps" => collect(float.(vz_amplitudes_mps)),
            "repeats" => Int(repeats),
            "duration_s" => float(duration_s),
            "ignore_s" => float(ignore_s),
            "window_s" => collect(float.(window_s)),
            "tau_filters_s" => [float(tau_v_s), float(tau_a_s)],
            "kvz_speed" => kvz_ident,
            "tau_vz_speed_s" => tau_ident,
            "kvz_samples" => copy(kvz_samples),
            "tau_samples" => copy(tau_samples),
            "kvz_spread_iqr" => isempty(kvz_samples) ? NaN : (quantile(kvz_samples, 0.75) - quantile(kvz_samples, 0.25)),
            "tau_spread_iqr" => isempty(tau_samples) ? NaN : (quantile(tau_samples, 0.75) - quantile(tau_samples, 0.25)),
        )
    finally
        global CETI_INPUT_FN = saved_ceti_input
        global GE_ENABLED = saved_ge_enabled
        reset_controller_state!(ctl)
    end
end

function simulate_outer_command_trial(
    env::TD3Env,
    u_outer::AbstractVector{<:Real},
    duration_s::Real,
    vel_tau_s::Real,
    acc_tau_s::Real,
)
    trace = capture_outer_command_trace(
        env,
        u_outer;
        duration_s=duration_s,
        tau_v_s=vel_tau_s,
        tau_a_s=acc_tau_s,
        trial_tag="legacy_calibration",
        trial_seed=0,
    )
    return trace["a_f"], trace["time_s"]
end

function calibrate_outer_indi_effectiveness!(env::TD3Env)
    ctl = env.baseline_controller
    if ctl === nothing || ctl.cfg.mode != BASELINE_MODE_INDI
        return nothing
    end
    try
        sign_sanity = [sign(ctl.cfg.indi_g_hat_default[2, 1]), sign(ctl.cfg.indi_g_hat_default[1, 2]), sign(ctl.cfg.indi_g_hat_default[3, 3])]
        set_indi_effectiveness!(
            ctl,
            ctl.cfg.indi_g_hat_default;
            status="configured_xy_fixed_zhybrid",
            sign_sanity=sign_sanity,
            lag_estimate_s=ctl.cfg.indi_tau_xyz_s,
        )
        return Dict(
            "chosen_G_hat" => copy(ctl.indi_G_hat),
            "tau_xyz_s" => copy(ctl.cfg.indi_tau_xyz_s),
            "delay_steps_xyz" => round.(Int, ctl.cfg.indi_tau_xyz_s ./ max(env.dt, 1e-6)),
            "chosen_model" => "configured_xy_fixed_zhybrid",
            "status" => String(ctl.indi_calibration_status),
        )
    catch err
        set_indi_effectiveness!(ctl, ctl.cfg.indi_g_hat_default; status="fallback_error")
        @warn "indi_outerloop identification failed; using configured default outer effectiveness." exception=(err, catch_backtrace())
        return Dict(
            "chosen_G_hat" => copy(ctl.indi_G_hat),
            "tau_xyz_s" => copy(ctl.cfg.indi_tau_xyz_s),
            "delay_steps_xyz" => round.(Int, ctl.cfg.indi_tau_xyz_s ./ max(env.dt, 1e-6)),
            "chosen_model" => "fallback_default",
            "status" => String(ctl.indi_calibration_status),
        )
    end
end

function initialize_shmpc_controller_for_env!(env::TD3Env)
    ctl = env.baseline_controller
    ctl === nothing && return nothing
    ctl.cfg.mode == BASELINE_MODE_SHMPC || return nothing

    ship_fn = t -> ship_motion_state_for_env(t)
    terminal_fn = function (t_touchdown, rt)
        y = rigid_body_reference_output_si_at_time(env, t_touchdown)
        y[6] -= rt.cfg.touchdown_plane.cg_to_touchdown_plane_m
        return y
    end
    stage_fn = function (y_now, t_now, H, rt)
        t_touchdown = rt.mission_start_time_s + rt.cfg.maneuver_horizon_steps * rt.cfg.model_dt_s
        y_terminal = terminal_fn(t_touchdown, rt)
        y_ref = repeat(reshape(y_terminal, :, 1), 1, H)
        for k in 1:H
            alpha = clamp(float(k) / float(H), 0.0, 1.0)
            y_future = rigid_body_reference_output_si_at_time(env, t_now + k * rt.cfg.model_dt_s)
            y_ref[6, k] = (1.0 - alpha) * float(y_now[6]) + alpha * (y_future[6] - rt.cfg.touchdown_plane.cg_to_touchdown_plane_m)
            y_ref[12, k] = y_future[12]
        end
        return y_ref
    end
    deck_fn = function (t_query, local_step, horizon_steps, rt)
        ref = ref_state_at_time(env, t_query)
        plane_z = float(ref.z) * FT2M - rt.cfg.touchdown_plane.cg_to_touchdown_plane_m
        clearance = shmpc_clearance_schedule(rt, local_step, horizon_steps)
        return plane_z - clearance
    end

    return initialize_shmpc_runtime!(
        ctl;
        start_time_s=env.t,
        ship_motion_state_fn=ship_fn,
        stage_reference_fn=stage_fn,
        terminal_reference_fn=terminal_fn,
        deck_plane_fn=deck_fn,
    )
end

function calibrate_baseline_controller!(env::TD3Env)
    ctl = env.baseline_controller
    if ctl === nothing
        return nothing
    elseif ctl.cfg.mode == BASELINE_MODE_SHMPC
        return initialize_shmpc_controller_for_env!(env)
    elseif ctl.cfg.mode == BASELINE_MODE_INDI
        return calibrate_outer_indi_effectiveness!(env)
    elseif ctl.cfg.mode != BASELINE_MODE_PID_LIKE || !ctl.cfg.use_calibrated_accel_mapping
        return nothing
    end

    x_trim_state = trim_extended_state(env)
    dt_cal = max(env.dt * env.frame_skip, env.dt, 1e-3)
    saved_ceti_input = isdefined(@__MODULE__, :CETI_INPUT_FN) ? CETI_INPUT_FN : (t -> zeros(4))
    saved_ge_enabled = isdefined(@__MODULE__, :GE_ENABLED) ? GE_ENABLED : false

    try
        global CETI_INPUT_FN = t -> zeros(4)
        global GE_ENABLED = false

        function response_fn(u_delta)
            x_local = copy(x_trim_state)
            xdot_local = zeros(length(x_local))
            u_vec = collect(float.(u_delta))
            v0 = calc_inertial_vel(x_local)

            if env.integrator == INTEGRATOR_RK4
                finp_step = t -> u_vec
                fdyn_return = (dx, x, u, t) -> vec(a10_di!(dx, x, u, t, env))
                x_next, _ = rk4(fdyn_return, finp_step, 0.0, dt_cal, xdot_local, x_local, zeros(4))
            else
                a10_di!(xdot_local, x_local, u_vec, 0.0, env)
                x_next = x_local .+ dt_cal .* xdot_local
            end

            v1 = calc_inertial_vel(x_next)
            return collect((v1 .- v0) ./ dt_cal)
        end

        return calibrate_with_response!(ctl, response_fn; eps=ctl.cfg.calib_eps)
    finally
        global CETI_INPUT_FN = saved_ceti_input
        global GE_ENABLED = saved_ge_enabled
    end
end

function restore_trim_state!(env::TD3Env)
    if env.use_full_order
        env.x .= [env.x0_trim; zeros(6); env.u0_trim[1]; env.u0_trim[2]; env.u0_trim[4]; 0.0; 0.0]
    else
        x0_ext = [
            env.x0_trim[1:8];
            env.x0_trim[9];
            env.x0_trim[10:12];
            env.x0_trim[15:16];
        ]
        env.x .= [x0_ext; zeros(NDISTATES)]
    end
    env.xdot .= 0.0
    return env
end

function compute_cost_terms(
    env::TD3Env,
    pos_err_norm::Real,
    att_err_norm::Real,
    vz_down_mps::Real,
    command_saturation_mag::Real,
    shield_intervention_mag::Real,
)
    cfg = env.cost_cfg
    terms = zero_cost_terms()
    terms["cost_position_violation"] = max(float(pos_err_norm) - cfg.position_violation_thresh_m, 0.0)^2
    terms["cost_attitude_violation"] = max(float(att_err_norm) - cfg.attitude_violation_thresh_rad, 0.0)^2
    terms["cost_descent_violation"] = max(float(vz_down_mps) - cfg.descent_violation_mps, 0.0)^2
    terms["cost_command_saturation"] = float(command_saturation_mag)^2
    terms["cost_shield_intervention"] = float(shield_intervention_mag)^2
    total_cost = sum(v for (k, v) in terms if k != "total")
    terms["total"] = total_cost
    env.last_cost_terms = terms
    env.last_cost = total_cost
    return total_cost, terms
end

function compute_reward(
    env::TD3Env,
    u_base::AbstractVector{<:Real},
    delta_u_rl::AbstractVector{<:Real},
    u_cmd::AbstractVector{<:Real},
    u_cmd_prev::AbstractVector{<:Real};
    success::Bool=false,
    failure::Bool=false,
    cost::Real=0.0,
)
    pos_err_m, vel_err_mps, att_err_rad, rate_radps = hover_error_terms(env)
    pos_err_norm = norm(pos_err_m)
    vel_err_norm = norm(vel_err_mps)
    att_err_norm = tracked_attitude_error_norm(env, att_err_rad)
    rate_norm = norm(rate_radps)
    residual_norm = norm(delta_u_rl)
    smooth_norm = norm(u_cmd .- u_cmd_prev)
    in_success_tube = hover_success_satisfied(env.success_cfg, pos_err_norm, vel_err_norm, att_err_norm)

    cfg = env.reward_cfg
    terms = zero_reward_terms()
    terms["pos_penalty"] = -cfg.w_pos * pos_err_norm^2
    terms["vel_penalty"] = -cfg.w_vel * vel_err_norm^2
    terms["att_penalty"] = -cfg.w_att * att_err_norm^2
    terms["yaw_penalty"] = -cfg.w_yaw * yaw_error_abs_rad(att_err_rad)^2
    terms["rate_penalty"] = -cfg.w_rate * rate_norm^2
    terms["rl_penalty"] = -cfg.w_rl * residual_norm^2
    terms["smooth_penalty"] = -cfg.w_smooth * smooth_norm^2
    _, _, e_outer = outer_tracking_error(env)
    progress_scale = max(env.outer_err0, 0.25)
    progress_delta = clamp((env.prev_outer_err - e_outer) / progress_scale, -1.0, 1.0)
    progress_weight = in_success_tube ? cfg.w_progress_in_tube : cfg.w_progress
    if progress_weight > 0
        terms["progress_bonus"] = progress_weight * progress_delta
    end

    if cfg.w_idle > 0
        idle_pos_score = clamp(1.0 - pos_err_norm / max(cfg.idle_pos_thresh_m, 1e-6), 0.0, 1.0)
        idle_vel_score = clamp(1.0 - vel_err_norm / max(cfg.idle_vel_thresh_mps, 1e-6), 0.0, 1.0)
        idle_att_score = clamp(1.0 - att_err_norm / max(cfg.idle_att_thresh_rad, 1e-6), 0.0, 1.0)
        idle_score = (idle_pos_score + idle_vel_score + idle_att_score) / 3.0
        terms["idle_bonus"] = cfg.w_idle * idle_score
    end

    if cfg.w_tail > 0
        step_frac = clamp(env.steps / max(env.max_steps, 1), 0.0, 1.0)
        tail_phase = clamp((step_frac - cfg.tail_start_frac) / max(1.0 - cfg.tail_start_frac, 1e-6), 0.0, 1.0)
        near_target_score = clamp(1.0 - pos_err_norm / max(cfg.near_1_radius, 1e-6), 0.0, 1.0)
        terms["tail_bonus"] = cfg.w_tail * tail_phase * near_target_score
    end

    if pos_err_norm <= cfg.near_3_radius && vel_err_norm <= env.success_cfg.vel_thresh_mps
        terms["bonus_near_3"] = cfg.bonus_near_3
    elseif pos_err_norm <= cfg.near_2_radius && vel_err_norm <= 1.5 * env.success_cfg.vel_thresh_mps
        terms["bonus_near_2"] = cfg.bonus_near_2
    elseif pos_err_norm <= cfg.near_1_radius && vel_err_norm <= 2.0 * env.success_cfg.vel_thresh_mps
        terms["bonus_near_1"] = cfg.bonus_near_1
    end
    if in_success_tube
        hold_phase = clamp(env.hold_counter / max(cfg.hold_ramp_steps, 1), 0.0, 1.0)
        terms["hold_bonus"] = cfg.hold_bonus_base + cfg.hold_bonus_ramp * hold_phase
    end
    if success
        terms["success_bonus"] = cfg.success_bonus
    end
    if failure
        terms["crash_penalty"] = -cfg.crash_penalty
        terms["bounds_penalty"] = -cfg.bounds_penalty
    end
    if env.cost_cfg.penalty_weight > 0
        terms["cost_penalty"] = -env.cost_cfg.penalty_weight * float(cost)
    end

    reward = sum(v for (k, v) in terms if k != "total")
    terms["total"] = reward
    env.last_reward_terms = terms

    env.prev_outer_err = e_outer
    env.outer_err_int += e_outer * env.dt * env.frame_skip

    return reward, terms, pos_err_norm, vel_err_norm, att_err_norm
end

function check_failure(env::TD3Env)
    if any(!isfinite, env.x)
        return true, "non_finite_state"
    end

    pos_err_m, _, att_err_rad, _ = hover_error_terms(env)
    vz_down_mps = current_vertical_speed_mps(env)

    if any(abs.(pos_err_m) .> env.failure_cfg.safe_box_half_m)
        return true, "safe_box_limit"
    end
    if max(abs(att_err_rad[1]), abs(att_err_rad[2])) > env.failure_cfg.att_limit_rad
        return true, "attitude_limit"
    end
    if !env.ignore_yaw_error && abs(att_err_rad[3]) > env.failure_cfg.yaw_limit_rad
        return true, "yaw_limit"
    end
    if abs(pos_err_m[3]) > env.failure_cfg.altitude_limit_m
        return true, "altitude_limit"
    end
    if vz_down_mps > env.failure_cfg.vertical_speed_limit_mps
        return true, "vertical_speed_limit"
    end
    if env.safety_cfg.enabled && env.severe_intervention_streak >= env.safety_cfg.intervention_fail_steps
        return true, "shield_sustained_intervention"
    end
    return false, ""
end

function build_step_info(
    env::TD3Env,
    pos_err_norm::Real,
    vel_err_norm::Real,
    att_err_norm::Real,
    beta::Real,
    beta_tracking::Real,
    beta_headroom::Real,
    beta_safety::Real,
    headroom_ratio::Real,
    safety_margin::Real,
    u_base::AbstractVector{<:Real},
    delta_u_rl::AbstractVector{<:Real},
    u_cmd::AbstractVector{<:Real},
    terminated::Bool,
    truncated::Bool,
    success::Bool,
    reason::AbstractString;
    u_cmd_nominal::AbstractVector{<:Real}=zeros(4),
    delta_u_rl_applied::AbstractVector{<:Real}=zeros(4),
    beta_eff_vec::AbstractVector{<:Real}=zeros(4),
)
    info = Dict{String, Any}()
    info["time_s"] = float(env.t)
    pos_err_m, vel_err_mps, att_err_rad, rate_radps = hover_error_terms(env)
    info["pos_err_m"] = collect(float.(pos_err_m))
    info["vel_err_mps"] = collect(float.(vel_err_mps))
    info["att_err_rad"] = collect(float.(att_err_rad))
    info["rate_radps"] = collect(float.(rate_radps))
    info["pos_err_norm"] = float(pos_err_norm)
    info["vel_err_norm"] = float(vel_err_norm)
    info["att_err_norm"] = float(att_err_norm)
    info["att_err_rp_norm"] = float(norm(view(att_err_rad, 1:2)))
    info["yaw_err_abs_rad"] = yaw_error_abs_rad(att_err_rad)
    info["yaw_err_abs_deg"] = yaw_error_abs_rad(att_err_rad) / D2R
    info["hold_counter"] = Int(env.hold_counter)
    info["beta"] = float(beta)
    info["beta_tracking"] = float(beta_tracking)
    info["beta_headroom"] = float(beta_headroom)
    info["beta_safety"] = float(beta_safety)
    info["headroom_ratio"] = float(headroom_ratio)
    info["safety_margin"] = float(safety_margin)
    info["u_base"] = collect(float.(u_base))
    info["delta_u_rl"] = collect(float.(delta_u_rl))
    info["delta_u_rl_applied"] = collect(float.(delta_u_rl_applied))
    info["u_cmd"] = collect(float.(u_cmd))
    info["u_cmd_nominal"] = collect(float.(u_cmd_nominal))
    info["beta_eff_vec"] = collect(float.(beta_eff_vec))
    inner_u_cmd_di = controller_command_to_di_input(env, env.x, u_cmd)
    inner_terms = if env.use_full_order
        baseline_uses_direct_plant(env) ?
            fullorder_direct_plant_terms(env.x, inner_u_cmd_di, env.t, env) :
            fullorder_di_substep_terms(env.x, inner_u_cmd_di, env.t, env)
    else
        reduced_di_substep_terms(env.x, inner_u_cmd_di, env.t, env)
    end
    info["inner_u_cmd_di"] = collect(float.(inner_u_cmd_di))
    info["inner_u_ctrl"] = collect(float.(inner_terms.u_ctrl))
    info["inner_z_di_enabled"] = Bool(env.z_di_enabled && env.baseline_controller !== nothing &&
        controller_output_semantics(env.baseline_controller) == BASELINE_OUTPUT_OUTER_CMD)
    info["inner_z_w_ref_fps"] = hasproperty(inner_terms, :w_ref) ? float(inner_terms.w_ref) : 0.0
    info["inner_z_w_cmd_fps"] = hasproperty(inner_terms, :w_cmd) ? float(inner_terms.w_cmd) : 0.0
    info["inner_z_nu_w"] = hasproperty(inner_terms, :nu_w) ? float(inner_terms.nu_w) : 0.0
    info["bias_estimate_m"] = collect(float.(env.bias_estimate_m))
    info["reward_terms"] = Dict(env.last_reward_terms)
    info["cost"] = float(env.last_cost)
    info["cost_terms"] = Dict(env.last_cost_terms)
    info["shield_intervened"] = Bool(env.last_shield_intervened)
    info["shield_intervention_mag"] = float(env.last_shield_intervention_mag)
    info["beta_clamped"] = Bool(env.last_beta_clamped)
    info["safety_intervention_count"] = Int(env.safety_intervention_count)
    info["safety_beta_clamp_count"] = Int(env.safety_beta_clamp_count)
    info["severe_intervention_streak"] = Int(env.severe_intervention_streak)
    info["goal_offset_m"] = collect(float.(env.goal_offset_ft .* FT2M))
    ship_state = ship_motion_state_for_env(env.t)
    info["ship_motion_enabled"] = Bool(env.ship_motion_enabled)
    info["wait_for_quiescent"] = Bool(env.wait_for_quiescent)
    info["ship_heave_m"] = float(ship_state.h_s_m)
    info["ship_heave_rate_mps"] = float(ship_state.h_s_dot_mps)
    info["ship_pitch_rad"] = float(ship_state.theta_s_rad)
    info["ship_roll_rad"] = float(ship_state.phi_s_rad)
    info["ship_deck_h_m"] = float(ship_state.h_p_m)
    info["ship_deck_h_rate_mps"] = float(ship_state.h_p_dot_mps)
    info["ship_deck_y_m"] = float(ship_state.y_p_m)
    info["ship_deck_y_rate_mps"] = float(ship_state.y_p_dot_mps)
    info["ship_quiescent"] = ship_motion_quiescent_for_env(ship_state)
    ctl = env.baseline_controller
    if ctl !== nothing
        info["baseline_mode"] = string(ctl.cfg.mode)
        info["baseline_output_semantics"] = string(controller_output_semantics(ctl))
        info["baseline_u_raw"] = collect(float.(ctl.last_u_raw))
        info["baseline_u_rate_limited"] = collect(float.(ctl.last_u_rate_limited))
        info["baseline_u_filtered"] = collect(float.(ctl.last_u_filtered))
        info["baseline_u_final"] = collect(float.(ctl.last_u_final))
        info["baseline_rate_limit_flags"] = collect(Bool.(ctl.last_rate_limit_flags))
        info["baseline_outer_state"] = collect(float.(ctl.last_outer_state))
        info["baseline_saturation_flags"] = collect(Bool.(ctl.last_saturation_flags))
        info["baseline_aw_freeze"] = collect(Bool.(ctl.last_aw_freeze))
        info["baseline_integrator_state"] = ctl.cfg.mode == BASELINE_MODE_LQI ?
            collect(float.(ctl.lqi_int_state)) :
            ctl.cfg.mode == BASELINE_MODE_INDI ?
            collect(float.(ctl.indi_int_state)) :
            collect(float.(ctl.int_e_p))
        if ctl.cfg.mode == BASELINE_MODE_SHMPC && ctl.shmpc_runtime !== nothing
            rt = ctl.shmpc_runtime
            result = rt.last_result
            info["baseline_shmpc_status"] = rt.last_status
            info["baseline_shmpc_horizon_steps"] = result === nothing ? 0 : Int(result.horizon_steps)
            info["baseline_shmpc_feasible"] = result === nothing ? false : Bool(result.feasible)
            info["baseline_shmpc_objective"] = result === nothing ? NaN : float(result.objective_value)
            info["baseline_shmpc_solve_time_s"] = result === nothing ? NaN : float(result.solve_time_s)
            info["baseline_shmpc_constraint_violation"] = result === nothing ? NaN : float(result.max_constraint_violation)
            info["baseline_shmpc_output_now"] = collect(float.(rt.last_output_now))
            info["baseline_shmpc_terminal_reference"] = collect(float.(rt.last_terminal_reference))
            info["baseline_shmpc_deck_upper_bound"] = collect(float.(rt.last_deck_upper_bound))
            info["baseline_shmpc_u_sequence"] = result === nothing ? zeros(4, 0) : Matrix{Float64}(result.u_sequence)
        else
            info["baseline_shmpc_status"] = "inactive"
            info["baseline_shmpc_horizon_steps"] = 0
            info["baseline_shmpc_feasible"] = false
            info["baseline_shmpc_objective"] = NaN
            info["baseline_shmpc_solve_time_s"] = NaN
            info["baseline_shmpc_constraint_violation"] = NaN
            info["baseline_shmpc_output_now"] = zeros(12)
            info["baseline_shmpc_terminal_reference"] = zeros(12)
            info["baseline_shmpc_deck_upper_bound"] = zeros(0)
            info["baseline_shmpc_u_sequence"] = zeros(4, 0)
        end
        info["baseline_lqi_controllability_rank"] = Int(ctl.lqi_ctrb_rank)
        info["baseline_indi_e_pos_m"] = collect(float.(ctl.last_indi_e_pos))
        info["baseline_indi_e_vel_mps"] = collect(float.(ctl.last_indi_e_vel))
        info["baseline_indi_a_des_mps2"] = collect(float.(ctl.last_indi_a_des))
        info["baseline_indi_a_meas_raw_mps2"] = collect(float.(ctl.last_indi_a_meas_raw))
        info["baseline_indi_a_meas_filtered_mps2"] = collect(float.(ctl.last_indi_a_meas_filtered))
        info["baseline_indi_delta_u_xyz"] = collect(float.(ctl.last_indi_delta_u_xyz))
        info["baseline_indi_G_hat"] = Matrix{Float64}(ctl.indi_G_hat)
        info["baseline_indi_G_inv"] = Matrix{Float64}(ctl.indi_G_inv)
        info["baseline_indi_calibration_status"] = String(ctl.indi_calibration_status)
        info["baseline_indi_sign_sanity"] = collect(float.(ctl.indi_sign_sanity))
        info["baseline_indi_lag_estimate_s"] = collect(float.(ctl.indi_lag_estimate_s))
        info["baseline_indi_xy_mode"] = ctl.cfg.indi_split_xy ? "split_theta_indi_phi_hybrid" : "accel_indi_synced"
        info["baseline_indi_xy_G_hat"] = Matrix{Float64}(ctl.indi_G_hat[1:2, 1:2])
        info["baseline_indi_xy_delay_steps"] = collect(Int.(ctl.cfg.indi_xy_delay_steps))
        info["baseline_indi_xy_a_meas_sync"] = collect(float.(ctl.last_indi_xy_a_meas_sync))
        info["baseline_indi_xy_delta_u"] = collect(float.(ctl.last_indi_xy_delta_u))
        info["baseline_indi_theta_x_des_accel"] = float(ctl.last_indi_theta_x_des_accel)
        info["baseline_indi_theta_x_meas_accel_sync"] = float(ctl.last_indi_theta_x_meas_accel_sync)
        info["baseline_indi_theta_x_delta_cmd"] = float(ctl.last_indi_theta_x_delta_cmd)
        info["baseline_indi_theta_x_dynamic_sync"] = float(ctl.last_indi_theta_x_dynamic_sync)
        info["baseline_indi_theta_x_hedge"] = float(ctl.last_indi_theta_x_hedge)
        info["baseline_indi_phi_y_guidance"] = float(ctl.last_indi_phi_y_guidance)
        info["baseline_indi_x_delay_cmd"] = float(ctl.last_indi_x_delay_cmd)
        info["baseline_indi_x_integrator_gate"] = Bool(ctl.last_indi_xy_gate[1])
        info["baseline_indi_y_integrator_gate"] = Bool(ctl.last_indi_xy_gate[2])
        info["baseline_indi_phi_trim_ref"] = float(ctl.last_indi_trim_ref[1])
        info["baseline_indi_theta_trim_ref"] = float(ctl.last_indi_trim_ref[2])
        info["baseline_indi_phi_bias"] = float(ctl.indi_bias_state[1])
        info["baseline_indi_theta_bias"] = float(ctl.indi_bias_state[2])
        info["baseline_indi_u_xy_indi_dynamic"] = collect(float.(ctl.last_indi_xy_dynamic))
        info["baseline_indi_u_xy_total_raw"] = collect(float.(ctl.last_indi_xy_total_raw))
        info["baseline_indi_u_xy_total_proj"] = collect(float.(ctl.last_indi_xy_total_proj))
        info["baseline_indi_phi_y_total_raw"] = float(ctl.last_indi_xy_total_raw[1])
        info["baseline_indi_phi_y_total_proj"] = float(ctl.last_indi_xy_total_proj[1])
        info["baseline_indi_a_des_xy_mps2"] = collect(float.(ctl.last_indi_a_des[1:2]))
        info["baseline_indi_int_xy"] = collect(float.(ctl.indi_int_state[1:2]))
        info["baseline_indi_I_x"] = float(ctl.indi_int_state[1])
        info["baseline_indi_I_y"] = float(ctl.indi_int_state[2])
        info["baseline_indi_xy_drift_rate_est_mps"] = collect(float.(ctl.last_indi_e_vel[1:2]))
        info["baseline_indi_z_mode"] = env.z_di_enabled ? "fast_di_wref" : "hybrid_vz"
        info["baseline_indi_vz_c_raw"] = float(ctl.last_indi_vz_c_raw)
        info["baseline_indi_vz_c_proj"] = float(ctl.last_indi_vz_c_proj)
        info["baseline_indi_kvz_speed_ident"] = float(ctl.indi_kvz_speed_ident)
        info["baseline_indi_tau_vz_speed_ident"] = float(ctl.indi_tau_vz_speed_ident)
        info["baseline_indi_hedge_xy"] = collect(float.(ctl.last_indi_hedge_xy))
        info["baseline_indi_hedge_z"] = float(ctl.last_indi_hedge_z)
        info["baseline_indi_sanity_warning_count"] = Int(ctl.indi_sanity_warning_count)
    else
        info["baseline_mode"] = "none"
        info["baseline_output_semantics"] = "inner_delta"
        info["baseline_u_raw"] = zeros(4)
        info["baseline_u_rate_limited"] = zeros(4)
        info["baseline_u_filtered"] = zeros(4)
        info["baseline_u_final"] = zeros(4)
        info["baseline_rate_limit_flags"] = falses(4)
        info["baseline_outer_state"] = zeros(10)
        info["baseline_saturation_flags"] = falses(4)
        info["baseline_aw_freeze"] = falses(3)
        info["baseline_integrator_state"] = zeros(3)
        info["baseline_shmpc_status"] = "none"
        info["baseline_shmpc_horizon_steps"] = 0
        info["baseline_shmpc_feasible"] = false
        info["baseline_shmpc_objective"] = NaN
        info["baseline_shmpc_solve_time_s"] = NaN
        info["baseline_shmpc_constraint_violation"] = NaN
        info["baseline_shmpc_output_now"] = zeros(12)
        info["baseline_shmpc_terminal_reference"] = zeros(12)
        info["baseline_shmpc_deck_upper_bound"] = zeros(0)
        info["baseline_shmpc_u_sequence"] = zeros(4, 0)
        info["baseline_lqi_controllability_rank"] = 0
        info["baseline_indi_e_pos_m"] = zeros(3)
        info["baseline_indi_e_vel_mps"] = zeros(3)
        info["baseline_indi_a_des_mps2"] = zeros(3)
        info["baseline_indi_a_meas_raw_mps2"] = zeros(3)
        info["baseline_indi_a_meas_filtered_mps2"] = zeros(3)
        info["baseline_indi_delta_u_xyz"] = zeros(3)
        info["baseline_indi_G_hat"] = zeros(3, 3)
        info["baseline_indi_G_inv"] = zeros(3, 3)
        info["baseline_indi_calibration_status"] = "none"
        info["baseline_indi_sign_sanity"] = zeros(3)
        info["baseline_indi_lag_estimate_s"] = fill(NaN, 3)
        info["baseline_indi_xy_mode"] = "none"
        info["baseline_indi_xy_G_hat"] = zeros(2, 2)
        info["baseline_indi_xy_delay_steps"] = zeros(Int, 2)
        info["baseline_indi_xy_a_meas_sync"] = zeros(2)
        info["baseline_indi_xy_delta_u"] = zeros(2)
        info["baseline_indi_theta_x_des_accel"] = 0.0
        info["baseline_indi_theta_x_meas_accel_sync"] = 0.0
        info["baseline_indi_theta_x_delta_cmd"] = 0.0
        info["baseline_indi_theta_x_dynamic_sync"] = 0.0
        info["baseline_indi_theta_x_hedge"] = 0.0
        info["baseline_indi_phi_y_guidance"] = 0.0
        info["baseline_indi_x_delay_cmd"] = 0.0
        info["baseline_indi_x_integrator_gate"] = false
        info["baseline_indi_y_integrator_gate"] = false
        info["baseline_indi_phi_trim_ref"] = 0.0
        info["baseline_indi_theta_trim_ref"] = 0.0
        info["baseline_indi_phi_bias"] = 0.0
        info["baseline_indi_theta_bias"] = 0.0
        info["baseline_indi_u_xy_indi_dynamic"] = zeros(2)
        info["baseline_indi_u_xy_total_raw"] = zeros(2)
        info["baseline_indi_u_xy_total_proj"] = zeros(2)
        info["baseline_indi_phi_y_total_raw"] = 0.0
        info["baseline_indi_phi_y_total_proj"] = 0.0
        info["baseline_indi_a_des_xy_mps2"] = zeros(2)
        info["baseline_indi_int_xy"] = zeros(2)
        info["baseline_indi_I_x"] = 0.0
        info["baseline_indi_I_y"] = 0.0
        info["baseline_indi_xy_drift_rate_est_mps"] = zeros(2)
        info["baseline_indi_z_mode"] = "none"
        info["baseline_indi_vz_c_raw"] = 0.0
        info["baseline_indi_vz_c_proj"] = 0.0
        info["baseline_indi_kvz_speed_ident"] = NaN
        info["baseline_indi_tau_vz_speed_ident"] = NaN
        info["baseline_indi_hedge_xy"] = zeros(2)
        info["baseline_indi_hedge_z"] = 0.0
        info["baseline_indi_sanity_warning_count"] = 0
    end
    info["is_success"] = Bool(success)
    info["terminated"] = Bool(terminated)
    info["truncated"] = Bool(truncated)
    info["TimeLimit.truncated"] = Bool(truncated)
    info["terminated_reason"] = String(reason)
    info["residual_norm"] = float(norm(delta_u_rl))
    decision_steps = max(env.episode_decision_steps, 1)
    info["mean_residual_norm"] = float(env.episode_residual_norm_sum / decision_steps)
    info["peak_residual_norm"] = float(env.episode_peak_residual_norm)
    info["mean_applied_residual_norm"] = float(env.episode_applied_residual_norm_sum / decision_steps)
    info["peak_applied_residual_norm"] = float(env.episode_peak_applied_residual_norm)
    info["mean_beta"] = float(env.episode_beta_sum / decision_steps)
    info["min_beta"] = float(env.episode_beta_min)
    info["max_beta"] = float(env.episode_beta_max)
    info["mean_u_base_norm"] = float(env.episode_u_base_norm_sum / decision_steps)
    info["peak_u_base_norm"] = float(env.episode_peak_u_base_norm)
    info["mixer_active_fraction"] = float(env.episode_mixer_active_steps / decision_steps)
    info["mean_pos_err"] = float(pos_err_norm)
    info["mean_vel_err"] = float(vel_err_norm)
    info["episode_had_shield_intervention"] = Bool(env.episode_had_shield_intervention)
    info["episode_had_beta_clamp"] = Bool(env.episode_had_beta_clamp)
    info["episode_max_cost"] = float(env.episode_max_cost)
    info["violation_free_success"] = Bool(
        success &&
        !env.episode_had_shield_intervention &&
        !env.episode_had_beta_clamp &&
        env.episode_max_cost <= env.safety_cfg.intervention_tol
    )
    info["failure"] = Bool(terminated && !success)
    info["whole_episode_safe"] = Bool(whole_episode_safe(env))
    info["first_exit_step"] = Int(first_exit_step_or_horizon(env))
    info["first_exit_time_s"] = float(first_exit_time_s(env))
    info["safe_occupancy_ratio"] = float(env.episode_safe_steps / decision_horizon_steps(env))
    info["peak_pos_deviation"] = float(env.episode_peak_pos_deviation)
    info["peak_att_deviation"] = float(env.episode_peak_att_deviation)
    info["max_hold_counter"] = Int(env.episode_max_hold_counter)
    info["inside_success_set"] = Bool(
        hover_success_satisfied(env.success_cfg, pos_err_norm, vel_err_norm, att_err_norm)
    )
    return info
end

function step!(env::TD3Env, action::AbstractVector{<:Real})
    obs_dim = obs_dim_for_mode(env.control_mode, env.obs_cfg)

    if any(!isfinite, env.x)
        restore_trim_state!(env)
        env.hold_counter = 0
        env.last_done_reason = "non_finite_state"
        env.last_reward_terms = zero_reward_terms()
        env.last_reward_terms["crash_penalty"] = -env.reward_cfg.crash_penalty
        env.last_reward_terms["bounds_penalty"] = -env.reward_cfg.bounds_penalty
        env.last_reward_terms["total"] = env.last_reward_terms["crash_penalty"] + env.last_reward_terms["bounds_penalty"]
        env.last_cost_terms = zero_cost_terms()
        env.last_cost = 0.0
        env.last_shield_intervened = false
        env.last_shield_intervention_mag = 0.0
        env.last_beta_clamped = false
        info = build_step_info(
            env,
            2.0 * TERM_POS_LIMIT_M,
            2.0,
            2.0 * TERM_ATT_LIMIT_RAD,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
            1.0,
            zeros(4),
            zeros(4),
            zeros(4),
            true,
            false,
            false,
            env.last_done_reason;
            u_cmd_nominal=zeros(4),
        )
        return zeros(Float32, obs_dim), env.last_reward_terms["total"], true, false, info
    end

    action_clamped = clamp.(collect(float.(action)), -1.0, 1.0)
    prev_u_cmd = copy(env.prev_u_cmd)
    u_lower, u_upper, u_rate = command_limits(env)
    u_base = zeros(4)
    delta_u_rl = zeros(4)
    u_candidate = zeros(4)
    u_cmd_nominal = zeros(4)
    u_cmd = zeros(4)
    u_cmd_di = zeros(4)
    beta = 0.0
    beta_eff_vec = zeros(4)
    beta_tracking = 0.0
    beta_headroom = 0.0
    beta_safety = 0.0
    headroom_ratio = 1.0
    safety_margin = 1.0
    beta_err_norm = 0.0
    delta_u_rl_applied = zeros(4)
    env.last_beta_clamped = false

    pos_err_m, vel_err_mps, att_err_rad, _ = hover_error_terms(env)
    pos_err_norm_now = norm(pos_err_m)
    att_err_norm_now = tracked_attitude_error_norm(env, att_err_rad)

    if env.control_mode == CONTROL_MODE_TD3_ONLY
        u_candidate .= env.action_bias .+ env.action_scale .* action_clamped
    else
        u_base .= baseline_updates_each_substep(env) ? preview_baseline_command(env) : compute_baseline_command!(env)
        if env.control_mode == CONTROL_MODE_BASELINE_ONLY
            u_candidate .= u_base
        else
            delta_u_rl .= map_residual_action(env.mixer_cfg, action_clamped)
            (
                beta,
                beta_tracking,
                beta_headroom,
                beta_safety,
                beta_err_norm,
                headroom_ratio,
                safety_margin,
            ) = compute_beta_components(env, pos_err_m, vel_err_mps, att_err_rad, u_base)
            env.last_beta_clamped = beta < beta_tracking - env.safety_cfg.intervention_tol
            if env.last_beta_clamped
                env.safety_beta_clamp_count += 1
                env.episode_had_beta_clamp = true
            end
            u_limit_abs = max.(abs.(u_lower), abs.(u_upper))
            beta_eff_vec .= effective_residual_beta_vector(
                env.mixer_cfg,
                beta,
                u_base,
                delta_u_rl,
                u_limit_abs,
            )
            delta_u_rl_applied .= beta_eff_vec .* delta_u_rl
            u_candidate .= u_base .+ delta_u_rl_applied
        end
    end

    beta_clamp_mag = abs(beta_tracking - beta) * norm(delta_u_rl)
    command_saturation_mag = 0.0
    shield_cost_mag = beta_clamp_mag
    env.last_shield_intervened = false
    env.last_shield_intervention_mag = 0.0

    substep_baseline = baseline_updates_each_substep(env)
    if !substep_baseline
        u_cmd_nominal .= project_command_with_limits(u_candidate, prev_u_cmd, u_lower, u_upper, u_rate, env.dt * env.frame_skip)
        command_saturation_mag = norm(u_cmd_nominal .- u_candidate)
        u_cmd .= u_cmd_nominal

        if env.safety_cfg.enabled
            u_cmd, env.last_shield_intervened, env.last_shield_intervention_mag, _ = apply_safety_governor(
                env.safety_cfg,
                u_cmd_nominal,
                prev_u_cmd,
                u_lower,
                u_upper,
                u_rate,
                env.dt * env.frame_skip,
            )
            shield_cost_mag += env.last_shield_intervention_mag
            if env.last_shield_intervened
                env.safety_intervention_count += 1
                env.episode_had_shield_intervention = true
            end
            if env.last_shield_intervention_mag >= env.safety_cfg.intervention_fail_mag
                env.severe_intervention_streak += 1
            else
                env.severe_intervention_streak = 0
            end
        else
            env.severe_intervention_streak = 0
        end
    else
        env.severe_intervention_streak = 0
    end

    beta_clamp_ratio = beta_tracking <= 1e-6 ? 0.0 : clamp(abs(beta_tracking - beta) / beta_tracking, 0.0, 1.0)
    shield_ratio = env.safety_cfg.intervention_fail_mag <= 1e-6 ? 0.0 :
        clamp(env.last_shield_intervention_mag / env.safety_cfg.intervention_fail_mag, 0.0, 1.0)
    env.shield_memory = clamp(max(0.85 * env.shield_memory, beta_clamp_ratio, shield_ratio), 0.0, 1.0)

    env.last_delta_u_rl .= delta_u_rl
    env.last_u_cmd .= u_cmd

    residual_norm = norm(delta_u_rl)
    applied_residual_norm = norm(delta_u_rl_applied)
    u_base_norm = norm(u_base)
    env.episode_decision_steps += 1
    env.episode_residual_norm_sum += residual_norm
    env.episode_peak_residual_norm = max(env.episode_peak_residual_norm, residual_norm)
    env.episode_applied_residual_norm_sum += applied_residual_norm
    env.episode_peak_applied_residual_norm = max(env.episode_peak_applied_residual_norm, applied_residual_norm)
    env.episode_beta_sum += beta
    if env.episode_decision_steps == 1
        env.episode_beta_min = beta
        env.episode_beta_max = beta
    else
        env.episode_beta_min = min(env.episode_beta_min, beta)
        env.episode_beta_max = max(env.episode_beta_max, beta)
    end
    env.episode_u_base_norm_sum += u_base_norm
    env.episode_peak_u_base_norm = max(env.episode_peak_u_base_norm, u_base_norm)
    if applied_residual_norm > MIXER_ACTIVE_TOL
        env.episode_mixer_active_steps += 1
    end

    failure = false
    failure_reason = ""
    use_rk4 = env.integrator == INTEGRATOR_RK4
    fdyn_return = if env.use_full_order
        baseline_uses_direct_plant(env) ?
            ((dx, x, u, t) -> vec(fullorder_direct_plant!(dx, x, u, t, env))) :
            ((dx, x, u, t) -> vec(fullorder_di!(dx, x, u, t, env)))
    else
        ((dx, x, u, t) -> vec(a10_di!(dx, x, u, t, env)))
    end
    u_prev_substep = copy(prev_u_cmd)

    for _ in 1:env.frame_skip
        if substep_baseline
            u_base_step = compute_baseline_command!(env)
            u_base .= u_base_step
            if env.control_mode == CONTROL_MODE_BASELINE_ONLY
                u_candidate .= u_base_step
            else
                u_candidate .= u_base_step .+ delta_u_rl_applied
            end
            u_cmd_nominal .= project_command_with_limits(u_candidate, u_prev_substep, u_lower, u_upper, u_rate, env.dt)
            command_saturation_mag = max(command_saturation_mag, norm(u_cmd_nominal .- u_candidate))
            u_cmd .= u_cmd_nominal

            step_intervened = false
            step_intervention_mag = 0.0
            if env.safety_cfg.enabled
                u_cmd, step_intervened, step_intervention_mag, _ = apply_safety_governor(
                    env.safety_cfg,
                    u_cmd_nominal,
                    u_prev_substep,
                    u_lower,
                    u_upper,
                    u_rate,
                    env.dt,
                )
                env.last_shield_intervened = step_intervened
                env.last_shield_intervention_mag = step_intervention_mag
                shield_cost_mag += step_intervention_mag
                if step_intervened
                    env.safety_intervention_count += 1
                    env.episode_had_shield_intervention = true
                end
                if step_intervention_mag >= env.safety_cfg.intervention_fail_mag
                    env.severe_intervention_streak += 1
                else
                    env.severe_intervention_streak = 0
                end
            else
                env.last_shield_intervened = false
                env.last_shield_intervention_mag = 0.0
                env.severe_intervention_streak = 0
            end
            if env.baseline_controller !== nothing && env.baseline_controller.cfg.mode == BASELINE_MODE_INDI
                record_indi_applied_command!(env.baseline_controller, u_cmd)
            end
            u_prev_substep .= u_cmd
        end

        if use_rk4
            u_cmd_di .= controller_command_to_di_input(env, env.x, u_cmd)
            finp_step = t -> u_cmd_di
            x_next, xdot_next = rk4(fdyn_return, finp_step, env.t, env.dt, env.xdot, env.x, zeros(4))
            env.x .= x_next
            env.xdot .= xdot_next
        else
            u_cmd_di .= controller_command_to_di_input(env, env.x, u_cmd)
            if env.use_full_order
                if baseline_uses_direct_plant(env)
                    fullorder_direct_plant!(env.xdot, env.x, u_cmd_di, env.t, env)
                else
                    fullorder_di!(env.xdot, env.x, u_cmd_di, env.t, env)
                end
            else
                a10_di!(env.xdot, env.x, u_cmd_di, env.t, env)
            end
            env.x .+= env.dt .* env.xdot
        end

        env.t += env.dt
        env.steps += 1

        failure, failure_reason = check_failure(env)
        if failure
            if failure_reason == "non_finite_state"
                restore_trim_state!(env)
            end
            break
        end
    end
    env.last_u_base .= u_base
    env.last_u_cmd .= u_cmd

    pos_err_norm = 2.0 * TERM_POS_LIMIT_M
    vel_err_norm = 2.0
    att_err_norm = 2.0 * TERM_ATT_LIMIT_RAD
    success = false
    truncated = false

    if !failure || failure_reason != "non_finite_state"
        pos_err_m, vel_err_mps, att_err_rad, _ = hover_error_terms(env)
        pos_err_norm = norm(pos_err_m)
        vel_err_norm = norm(vel_err_mps)
        att_err_norm = tracked_attitude_error_norm(env, att_err_rad)
        update_bias_estimate!(env, pos_err_m)
        ship_quiescent_now = env.ship_motion_enabled ? ship_motion_quiescent_for_env(ship_motion_state_for_env(env.t)) : true
        quiescent_gate = !env.wait_for_quiescent || ship_quiescent_now
        in_success_tube = !failure && quiescent_gate && hover_success_satisfied(env.success_cfg, pos_err_norm, vel_err_norm, att_err_norm)
        decision_step = max(1, Int(cld(env.steps, max(env.frame_skip, 1))))
        env.episode_peak_pos_deviation = max(env.episode_peak_pos_deviation, pos_err_norm)
        env.episode_peak_att_deviation = max(env.episode_peak_att_deviation, att_err_norm)
        if in_success_tube
            env.episode_safe_steps += 1
            env.hold_counter += 1
        else
            if env.episode_first_exit_step == 0
                env.episode_first_exit_step = decision_step
            end
            env.hold_counter = 0
        end
        env.episode_max_hold_counter = max(env.episode_max_hold_counter, env.hold_counter)
        success = !failure && env.hold_counter >= env.success_cfg.hold_steps
        truncated = !failure && !success && env.steps >= env.max_steps
    else
        env.hold_counter = 0
        env.episode_first_exit_step = env.episode_first_exit_step == 0 ? max(1, Int(cld(env.steps, max(env.frame_skip, 1)))) : env.episode_first_exit_step
    end

    terminated = failure || success
    if truncated
        env.last_done_reason = "time_limit"
    elseif success
        env.last_done_reason = "success_hold"
    elseif failure
        env.last_done_reason = failure_reason
    else
        env.last_done_reason = "in_progress"
    end

    if failure && failure_reason == "non_finite_state"
        env.last_cost_terms = zero_cost_terms()
        env.last_cost = 0.0
        env.last_reward_terms = zero_reward_terms()
        env.last_reward_terms["crash_penalty"] = -env.reward_cfg.crash_penalty
        env.last_reward_terms["bounds_penalty"] = -env.reward_cfg.bounds_penalty
        env.last_reward_terms["total"] = env.last_reward_terms["crash_penalty"] + env.last_reward_terms["bounds_penalty"]
        reward = env.last_reward_terms["total"]
    else
        vz_down_mps = current_vertical_speed_mps(env)
        total_cost, _ = compute_cost_terms(
            env,
            pos_err_norm,
            att_err_norm,
            vz_down_mps,
            command_saturation_mag,
            shield_cost_mag,
        )
        env.episode_max_cost = max(env.episode_max_cost, total_cost)
        reward, _, pos_err_norm, vel_err_norm, att_err_norm = compute_reward(
            env,
            u_base,
            delta_u_rl,
            u_cmd,
            prev_u_cmd;
            success=success,
            failure=failure,
            cost=total_cost,
        )
    end

    env.prev_u_cmd .= u_cmd
    refresh_obs_context!(env)

    info = build_step_info(
        env,
        pos_err_norm,
        vel_err_norm,
        att_err_norm,
        beta,
        beta_tracking,
        beta_headroom,
        beta_safety,
        headroom_ratio,
        safety_margin,
        u_base,
        delta_u_rl,
        u_cmd,
        terminated,
        truncated,
        success,
        env.last_done_reason;
        u_cmd_nominal=u_cmd_nominal,
        delta_u_rl_applied=delta_u_rl_applied,
        beta_eff_vec=beta_eff_vec,
    )

    if failure && failure_reason == "non_finite_state"
        return zeros(Float32, obs_dim), reward, true, false, info
    end
    return get_obs(env), reward, terminated, truncated, info
end

function make_env(;
    dt=0.02,
    horizon=30.0,
    target_vx_ms=2.48,
    use_full_order=false,
    action_delta_max=1.0,
    direct_action_scale=nothing,
    direct_u_rate_limit=[1.0e6, 1.0e6, 1.0e6, 1.0e6],
    td3_use_outer_cmd_semantics=false,
    enable_ceti=true,
    enable_ground_effect=true,
    ceti_wind_dir_deg=0.0,
    randomize_ceti_seed=false,
    ceti_seed=1,
    ceti_sigma_w=1.1,
    ceti_u_inf=8.7,
    ship_motion_enabled=false,
    wait_for_quiescent=false,
    frame_skip=4,
    integrator="euler",
    control_mode="sac_only",
    baseline_mode="pid_like_outerloop",
    baseline_kp=[0.14, 0.14, 0.10],
    baseline_kd=[0.38, 0.38, 0.28],
    baseline_ki=[0.00, 0.00, 0.03],
    baseline_int_e_max=[20.0, 20.0, 40.0],
    baseline_a_cmd_max=[2.2, 2.2, 1.6],
    baseline_box_half_m=[0.5, 0.5, 0.5],
    baseline_u_min=[-0.35, -0.35, -0.30, -1.40],
    baseline_u_max=[0.35, 0.35, 0.30, 1.40],
    baseline_u_rate_limit=[0.75, 0.75, 0.60, 4.50],
    baseline_kp_psi=1.6,
    baseline_kd_r=0.5,
    baseline_att_cmd_limit_deg=8.0,
    baseline_att_p_gain=2.4,
    baseline_vz_cmd_horizon_s=0.5,
    baseline_vz_cmd_gain=0.08,
    baseline_use_calibrated_accel_mapping=false,
    baseline_strict_box_z=true,
    baseline_calib_eps=0.5,
    baseline_calib_regularization=1e-4,
    baseline_di_kp_xy=[0.90, 0.90],
    baseline_di_kd_xy=[1.80, 1.80],
    baseline_di_ki_xy=[0.00, 0.00],
    baseline_di_int_e_max_xy=[1.0, 1.0],
    baseline_di_acc_max_xy=[2.5, 2.5],
    baseline_di_g_eff=9.81,
    baseline_di_tilt_max_deg=15.0,
    baseline_di_use_trim_comp=true,
    baseline_di_accel_lpf_tau_s=0.20,
    baseline_di_kp_z=0.30,
    baseline_di_kd_z=0.35,
    baseline_di_ki_z=0.02,
    baseline_di_int_e_max_z=1.0,
    baseline_di_vz_max=0.30,
    baseline_di_kp_psi=1.20,
    baseline_di_kd_r=0.35,
    baseline_lqi_nominal_dt_s=0.02,
    baseline_lqi_g=9.81,
    baseline_lqi_a_vxy=0.8,
    baseline_lqi_a_vz=1.2,
    baseline_lqi_x_max=[0.5, 0.5, 0.3, 0.4, 0.4, 0.25, 0.1745, 0.8, 0.8, 0.5],
    baseline_lqi_u_max_design=[0.1047, 0.1047, 0.4, 0.1745],
    baseline_lqi_qn_diag=[4.0, 4.0, 6.0, 1.5, 1.5, 2.5, 2.0, 0.35, 0.35, 0.8],
    baseline_lqi_rn_diag=[2.2, 2.2, 0.9, 0.8],
    baseline_lqi_int_limit=[0.8, 0.8, 0.5],
    baseline_lqi_use_backcalc=false,
    baseline_lqi_k_aw=1.0,
    baseline_lqi_lpf_tau=[0.22, 0.22, 0.18, 0.15],
    baseline_indi_pos_kp=[0.48, 0.30, 0.55],
    baseline_indi_vel_kd=[1.20, 0.90, 1.10],
    baseline_indi_pos_ki=[0.035, 0.020, 0.06],
    baseline_indi_acc_limit=[0.85, 0.55, 0.7],
    baseline_indi_int_limit=[0.30, 0.22, 0.18],
    baseline_indi_vel_lpf_tau_s=0.06,
    baseline_indi_acc_lpf_tau_s=0.08,
    baseline_indi_cmd_lpf_tau=[0.12, 0.12, 0.10, 0.12],
    baseline_indi_lambda_reg=0.25,
    baseline_indi_k_indi=[0.16, 0.07, 0.0],
    baseline_indi_k_psi=3.6,
    baseline_indi_yaw_damping=0.05,
    baseline_di_inner_kp_yaw=2.0,
    baseline_di_inner_ki_yaw=0.75,
    baseline_indi_calib_delta_cmd=[2.0 * pi / 180.0, 2.0 * pi / 180.0, 0.08],
    baseline_indi_calib_duration_s=0.80,
    baseline_indi_calib_ignore_s=0.10,
    baseline_indi_calib_window_s=[0.16, 0.36],
    baseline_indi_g_hat_default=[1.1931, -5.37335, 0.0, 2.31083, 1.233, 0.0, 0.10346, 0.462172, 1.716],
    baseline_indi_tau_xyz_s=[0.10, 0.10, 0.14],
    baseline_indi_xy_delay_steps=[5, 5],
    baseline_indi_z_backcalc_gain=0.0,
    baseline_indi_z_vz_limit_inner=0.4,
    baseline_indi_hedge_xy=[0.45, 0.45],
    baseline_indi_hedge_z=0.0,
    baseline_indi_bias_rate_xy=[0.0020, 0.0015],
    baseline_indi_bias_err_clip_xy=[0.40, 0.40],
    baseline_indi_bias_cmd_limit_xy=[1.5 * pi / 180.0, 1.0 * pi / 180.0],
    baseline_indi_split_xy=true,
    baseline_indi_theta_ax_gain=-8.9,
    baseline_indi_x_delay_steps=3,
    baseline_indi_phi_guidance_kp=0.20,
    baseline_indi_phi_guidance_kd=0.45,
    baseline_indi_phi_guidance_ki=0.014,
    baseline_indi_phi_guidance_limit_deg=2.3,
    baseline_shmpc_model_dt_s=nothing,
    baseline_shmpc_horizon_steps=50,
    baseline_shmpc_min_horizon_steps=1,
    baseline_shmpc_prediction_speed_scale=1.0,
    baseline_shmpc_stage_z_weight=20.0,
    baseline_shmpc_stage_psi_weight=1.0e-3,
    baseline_shmpc_terminal_weight=80.0,
    baseline_shmpc_input_weight=0.8,
    baseline_shmpc_delta_weight=40.0,
    baseline_shmpc_touchdown_plane_offset_m=0.90,
    baseline_shmpc_initial_clearance_m=0.25,
    baseline_shmpc_terminal_clearance_m=0.00,
    baseline_shmpc_input_full_range_time_s=1.0,
    baseline_shmpc_enable_input_constraints=true,
    baseline_shmpc_enable_delta_constraints=true,
    baseline_shmpc_enable_output_constraints=true,
    baseline_shmpc_soft_deck_constraint=true,
    baseline_shmpc_solver_verbose=false,
    baseline_shmpc_solver_max_iter=400,
    baseline_shmpc_solver_regularization=1.0e-8,
    z_di_enabled=true,
    z_di_cmd_tau_s=0.11,
    z_di_kp=2.4,
    z_di_ki=1.0,
    z_di_int_limit=6.0,
    z_di_wref_limit_fps=6.0,
    residual_scale_roll=0.10,
    residual_scale_pitch=0.10,
    residual_scale_vz=0.08,
    residual_scale_yawrate=0.08,
    residual_beta_limit=[0.80, 0.80, 0.80, 0.80],
    beta_min=0.10,
    beta_max=0.80,
    beta_switch_radius=0.50,
    beta_sigmoid_k=8.0,
    mixer_mode="state_dependent",
    fixed_beta=0.50,
    mixer_headroom_low=0.18,
    mixer_headroom_high=0.55,
    obs_include_u_base=true,
    obs_include_prev_cmd=true,
    obs_include_beta=true,
    obs_include_prev_residual=false,
    obs_include_bias_estimate=false,
    obs_include_safety_margin=false,
    obs_include_shield_flag=false,
    obs_include_hold_progress=false,
    obs_include_time_remaining=false,
    bias_estimate_alpha=0.92,
    reward_w_pos=1.50,
    reward_w_vel=0.80,
    reward_w_att=0.20,
    reward_w_yaw=0.0,
    reward_w_rate=0.05,
    reward_w_rl=0.003,
    reward_w_smooth=0.02,
    reward_w_idle=0.0,
    reward_w_tail=0.0,
    reward_w_progress=0.05,
    reward_w_progress_in_tube=0.0,
    reward_idle_pos_thresh_m=0.18,
    reward_idle_vel_thresh_mps=0.12,
    reward_idle_att_thresh_deg=3.5,
    reward_tail_start_frac=0.70,
    reward_bonus_near_1=0.01,
    reward_bonus_near_2=0.02,
    reward_bonus_near_3=0.04,
    reward_near_1_radius=0.50,
    reward_near_2_radius=0.25,
    reward_near_3_radius=0.12,
    reward_hold_bonus_base=0.06,
    reward_hold_bonus_ramp=0.18,
    reward_hold_ramp_steps=250,
    reward_success_bonus=25.0,
    reward_crash_penalty=14.0,
    reward_bounds_penalty=4.0,
    success_pos_thresh_m=1.0,
    success_vel_thresh_mps=0.25,
    success_att_thresh_deg=5.0,
    success_hold_steps=250,
    enable_safety_governor=false,
    shield_roll_limit=0.28,
    shield_pitch_limit=0.28,
    shield_vz_limit=0.25,
    shield_yawrate_limit=0.30,
    shield_rate_limit_roll=0.45,
    shield_rate_limit_pitch=0.45,
    shield_rate_limit_vz=0.35,
    shield_rate_limit_yawrate=0.50,
    shield_beta_pos_err_thresh_m=0.45,
    shield_beta_att_thresh_deg=6.0,
    shield_beta_safe_max=0.20,
    shield_intervention_tol=1e-5,
    shield_intervention_fail_mag=0.18,
    shield_intervention_fail_steps=12,
    cost_penalty_weight=0.0,
    cost_position_thresh_m=0.40,
    cost_attitude_thresh_deg=5.0,
    cost_descent_thresh_mps=0.60,
    failure_box_x_m=1.50,
    failure_box_y_m=1.50,
    failure_box_z_m=1.00,
    failure_attitude_limit_deg=12.0,
    failure_yaw_limit_deg=20.0,
    failure_altitude_limit_m=1.20,
    failure_vertical_speed_limit_mps=1.20,
    ignore_yaw_error=false,
    target_point_jitter_xy_m=0.0,
    target_point_jitter_z_m=0.0,
    obs_noise_std=0.0,
    rng=Random.MersenneTwister(1)
)
    # Environment constructor used by Python wrapper:
    # GenHelTD3Env.__init__ calls make_env(horizon=..., target_vx_ms=...).

    # Load inner-loop gains and dynamic inversion tables.
    load_di_params!()
    global kp_yaw = float(baseline_di_inner_kp_yaw)
    global ki_yaw = float(baseline_di_inner_ki_yaw)

    frame_skip = max(1, Int(frame_skip))
    baseline_mode_sym = normalize_baseline_mode(baseline_mode)
    if baseline_mode_sym == BASELINE_MODE_SHMPC
        use_full_order = true
        frame_skip = 1
    end

    # Convert target speed and compute (or load) trim.
    # The exact 0 kt trim is fragile in this linearization chain, so keep a
    # conservative minimum nonzero trim speed near hover.
    target_vx_ft = target_vx_ms * M2FT
    min_trim_vx_ft = 0.01 * 1.688
    if abs(target_vx_ft) < min_trim_vx_ft
        target_vx_ft = target_vx_ft < 0 ? -min_trim_vx_ft : min_trim_vx_ft
    end

    # For trim/linearization, disable external disturbances (CETI/ground effect).
    global CETI_INPUT_FN = t -> zeros(4)
    global GE_ENABLED = false
    global GE_GROUND_Z_NED = 0.0
    global GE_MIN_H_OVER_R = 0.5
    global GE_MIN_SCALE = 0.2

    x0_trim, u0_trim, trim_xdot0 = load_or_trim!(target_vx_ft; cache_tag="_pure")

    # Linearize and reduce to A10/B10 at the trim condition (with cache).
    VTRIM_KTS = target_vx_ft / 1.688
    VTRIM_KTS_STR = @sprintf("%.2f", VTRIM_KTS)
    ab10_save_file = joinpath(@__DIR__, "A10B10_$(VTRIM_KTS_STR)kts_pure.jld")
    if isfile(ab10_save_file) && filesize(ab10_save_file) > 0
        ab10_data = load(ab10_save_file)
        A10 = ab10_data["A10"]
        B10 = ab10_data["B10"]
    else
        A, B = linearize(GenHel!, x0_trim, u0_trim, trim_xdot0, 0.0)
        A10, B10 = ModRed10(A, B)
        save(ab10_save_file, "A10", A10, "B10", B10)
    end
    CA10 = A10[4:6, 4:6]
    CBinv10 = inv(B10[4:6, [1, 2, 4]])
    CAwPQR = A10[3:6, 3:6]
    CBinvWPQR = inv(B10[3:6, 1:4])

    # Restore requested CETI / ground-effect settings for runtime.
    global CETI_INPUT_FN = t -> zeros(4)
    if enable_ceti
        # Build CETI turbulence input if enabled (cached by dt/horizon/seed/wind).
        ceti_seed = Int(ceti_seed)
        ceti_wind_dir = float(ceti_wind_dir_deg)
        ceti_key = (
            float(dt),
            float(horizon),
            ceti_seed,
            float(ceti_wind_dir),
            float(ceti_sigma_w),
            float(ceti_u_inf),
        )
        ceti_input_fn = get(CETI_CACHE, ceti_key, nothing)
        if ceti_input_fn === nothing
        ceti_params = CETI.CETIParams(
                sigma_w = float(ceti_sigma_w),
                U_inf = float(ceti_u_inf),
                R_m = R * FT2M,
                R_t = RTR * FT2M,
                OMEGA_mr = OMEGA,
                OMEGA_tr = OmegaTR,
                wind_dir_deg = ceti_wind_dir
            )
            ceti_input_fn, _, _, _ = Base.invokelatest(
                CETI.build_ceti_input, ceti_params; dt=dt, Tsim=horizon, seed=ceti_seed, scale_white=true
            )
            CETI_CACHE[ceti_key] = ceti_input_fn
        end
        global CETI_INPUT_FN = ceti_input_fn
    end

    # Ground effect parameters (global flags used by GenHel).
    global GE_ENABLED = enable_ground_effect
    global GE_GROUND_Z_NED = 0.0
    global GE_MIN_H_OVER_R = 0.5
    global GE_MIN_SCALE = 0.2

    # Reduced trim state (10-state)
    x0_red = [x0_trim[1:8]; x0_trim[15:16]]

    # Trim attitudes are used for observation reference.
    trim_phi = x0_trim[7]
    trim_theta = x0_trim[8]
    trim_psi = x0_trim[9]

    control_mode_sym = normalize_control_mode(control_mode)

    # Action scaling: map [-1,1] -> stick delta [%].
    action_scale = if direct_action_scale === nothing
        fill(action_delta_max, 4)
    else
        scale_vec = collect(float.(direct_action_scale))
        length(scale_vec) == 4 || error("direct_action_scale must contain 4 values")
        scale_vec
    end
    action_bias = zeros(4)
    direct_u_rate_limit_vec = collect(float.(direct_u_rate_limit))
    residual_scale = [
        float(residual_scale_roll),
        float(residual_scale_pitch),
        float(residual_scale_vz),
        float(residual_scale_yawrate),
    ]
    mixer_cfg = ResidualMixerConfig(
        residual_scale,
        collect(float.(residual_beta_limit)),
        float(beta_min),
        float(beta_max),
        float(beta_switch_radius),
        float(beta_sigmoid_k),
        normalize_mixer_mode(mixer_mode),
        float(fixed_beta),
        float(mixer_headroom_low),
        float(mixer_headroom_high),
    )
    obs_cfg = ResidualObservationConfig(
        Bool(obs_include_u_base),
        Bool(obs_include_prev_cmd),
        Bool(obs_include_beta),
        Bool(obs_include_prev_residual),
        Bool(obs_include_bias_estimate),
        Bool(obs_include_safety_margin),
        Bool(obs_include_shield_flag),
        Bool(obs_include_hold_progress),
        Bool(obs_include_time_remaining),
    )
    reward_cfg = HoverRewardConfig(
        float(reward_w_pos),
        float(reward_w_vel),
        float(reward_w_att),
        float(reward_w_yaw),
        float(reward_w_rate),
        float(reward_w_rl),
        float(reward_w_smooth),
        float(reward_w_idle),
        float(reward_w_tail),
        float(reward_w_progress),
        float(reward_w_progress_in_tube),
        float(reward_idle_pos_thresh_m),
        float(reward_idle_vel_thresh_mps),
        float(reward_idle_att_thresh_deg) * D2R,
        clamp(float(reward_tail_start_frac), 0.0, 1.0),
        float(reward_bonus_near_1),
        float(reward_bonus_near_2),
        float(reward_bonus_near_3),
        float(reward_near_1_radius),
        float(reward_near_2_radius),
        float(reward_near_3_radius),
        float(reward_hold_bonus_base),
        float(reward_hold_bonus_ramp),
        min(max(1, Int(reward_hold_ramp_steps)), max(1, Int(success_hold_steps))),
        float(reward_success_bonus),
        float(reward_crash_penalty),
        float(reward_bounds_penalty),
    )
    success_cfg = HoverSuccessConfig(
        float(success_pos_thresh_m),
        float(success_vel_thresh_mps),
        float(success_att_thresh_deg) * D2R,
        max(1, Int(success_hold_steps)),
    )
    safety_cfg = SafetyGovernorConfig(
        Bool(enable_safety_governor),
        [
            float(shield_roll_limit),
            float(shield_pitch_limit),
            float(shield_vz_limit),
            float(shield_yawrate_limit),
        ],
        [
            float(shield_rate_limit_roll),
            float(shield_rate_limit_pitch),
            float(shield_rate_limit_vz),
            float(shield_rate_limit_yawrate),
        ],
        float(shield_beta_pos_err_thresh_m),
        float(shield_beta_att_thresh_deg) * D2R,
        float(shield_beta_safe_max),
        float(shield_intervention_tol),
        float(shield_intervention_fail_mag),
        max(1, Int(shield_intervention_fail_steps)),
    )
    cost_cfg = HoverCostConfig(
        float(cost_penalty_weight),
        float(cost_position_thresh_m),
        float(cost_attitude_thresh_deg) * D2R,
        float(cost_descent_thresh_mps),
    )
    failure_cfg = HoverFailureConfig(
        [float(failure_box_x_m), float(failure_box_y_m), float(failure_box_z_m)],
        float(failure_attitude_limit_deg) * D2R,
        float(failure_yaw_limit_deg) * D2R,
        float(failure_altitude_limit_m),
        float(failure_vertical_speed_limit_mps),
    )
    shmpc_cfg = if baseline_mode_sym == BASELINE_MODE_SHMPC
        shmpc_weights = let q_stage = zeros(12)
            q_stage[6] = float(baseline_shmpc_stage_z_weight)
            q_stage[12] = float(baseline_shmpc_stage_psi_weight)
            SHMPCWeights(
                q_stage_diag=q_stage,
                q_terminal_diag=fill(float(baseline_shmpc_terminal_weight), 12),
                r_input_diag=fill(float(baseline_shmpc_input_weight), 4),
                r_delta_diag=fill(float(baseline_shmpc_delta_weight), 4),
            )
        end
        SHMPCAdapterConfig(
            name="env_shmpc",
            model_dt_s=baseline_shmpc_model_dt_s === nothing ? float(dt) : float(baseline_shmpc_model_dt_s),
            maneuver_horizon_steps=max(1, Int(baseline_shmpc_horizon_steps)),
            min_horizon_steps=max(1, Int(baseline_shmpc_min_horizon_steps)),
            target_vx_ms=float(target_vx_ms),
            trim_cache_tag="_shmpc_env_trim",
            linearization_cache_tag="_shmpc_env_lin",
            prediction_speed_scale=float(baseline_shmpc_prediction_speed_scale),
            weights=shmpc_weights,
            solver=SHMPCSolverConfig(
                verbose=Bool(baseline_shmpc_solver_verbose),
                max_iter=max(50, Int(baseline_shmpc_solver_max_iter)),
                regularization=float(baseline_shmpc_solver_regularization),
                warm_start=false,
            ),
            touchdown_plane=SHMPCTouchdownPlaneConfig(
                cg_to_touchdown_plane_m=float(baseline_shmpc_touchdown_plane_offset_m),
                initial_clearance_m=float(baseline_shmpc_initial_clearance_m),
                terminal_clearance_m=float(baseline_shmpc_terminal_clearance_m),
            ),
            input_full_range_time_s=float(baseline_shmpc_input_full_range_time_s),
            enable_input_constraints=Bool(baseline_shmpc_enable_input_constraints),
            enable_delta_constraints=Bool(baseline_shmpc_enable_delta_constraints),
            enable_output_constraints=Bool(baseline_shmpc_enable_output_constraints),
            soft_deck_constraint=Bool(baseline_shmpc_soft_deck_constraint),
        )
    else
        nothing
    end
    use_td3_outer_cmd_semantics = control_mode_sym == CONTROL_MODE_TD3_ONLY && Bool(td3_use_outer_cmd_semantics)
    baseline_controller = if control_mode_sym == CONTROL_MODE_TD3_ONLY && !use_td3_outer_cmd_semantics
        nothing
    else
        ctl = build_hover_baseline_controller(
            baseline_mode=baseline_mode,
            kp=baseline_kp,
            kd=baseline_kd,
            ki=baseline_ki,
            int_e_max=baseline_int_e_max,
            a_cmd_max=baseline_a_cmd_max,
            box_half_m=baseline_box_half_m,
            u_min=baseline_u_min,
            u_max=baseline_u_max,
            u_rate_limit=baseline_u_rate_limit,
            kp_psi=baseline_kp_psi,
            kd_r=baseline_kd_r,
            att_cmd_limit_deg=baseline_att_cmd_limit_deg,
            att_p_gain=baseline_att_p_gain,
            vz_cmd_horizon_s=baseline_vz_cmd_horizon_s,
            vz_cmd_gain=baseline_vz_cmd_gain,
            use_calibrated_accel_mapping=baseline_use_calibrated_accel_mapping,
            strict_box_z=baseline_strict_box_z,
            calib_eps=baseline_calib_eps,
            calib_regularization=baseline_calib_regularization,
            di_kp_xy=baseline_di_kp_xy,
            di_kd_xy=baseline_di_kd_xy,
            di_ki_xy=baseline_di_ki_xy,
            di_int_e_max_xy=baseline_di_int_e_max_xy,
            di_acc_max_xy=baseline_di_acc_max_xy,
            di_g_eff=baseline_di_g_eff,
            di_tilt_max_deg=baseline_di_tilt_max_deg,
            di_use_trim_comp=baseline_di_use_trim_comp,
            di_accel_lpf_tau_s=baseline_di_accel_lpf_tau_s,
            di_kp_z=baseline_di_kp_z,
            di_kd_z=baseline_di_kd_z,
            di_ki_z=baseline_di_ki_z,
            di_int_e_max_z=baseline_di_int_e_max_z,
            di_vz_max=baseline_di_vz_max,
            di_kp_psi=baseline_di_kp_psi,
            di_kd_r=baseline_di_kd_r,
            lqi_nominal_dt_s=baseline_lqi_nominal_dt_s,
            lqi_g=baseline_lqi_g,
            lqi_a_vxy=baseline_lqi_a_vxy,
            lqi_a_vz=baseline_lqi_a_vz,
            lqi_x_max=baseline_lqi_x_max,
            lqi_u_max_design=baseline_lqi_u_max_design,
            lqi_qn_diag=baseline_lqi_qn_diag,
            lqi_rn_diag=baseline_lqi_rn_diag,
            lqi_int_limit=baseline_lqi_int_limit,
            lqi_use_backcalc=baseline_lqi_use_backcalc,
            lqi_k_aw=baseline_lqi_k_aw,
            lqi_lpf_tau=baseline_lqi_lpf_tau,
            indi_pos_kp=baseline_indi_pos_kp,
            indi_vel_kd=baseline_indi_vel_kd,
            indi_pos_ki=baseline_indi_pos_ki,
            indi_acc_limit=baseline_indi_acc_limit,
            indi_int_limit=baseline_indi_int_limit,
            indi_vel_lpf_tau_s=baseline_indi_vel_lpf_tau_s,
            indi_acc_lpf_tau_s=baseline_indi_acc_lpf_tau_s,
            indi_cmd_lpf_tau=baseline_indi_cmd_lpf_tau,
            indi_lambda_reg=baseline_indi_lambda_reg,
            indi_k_indi=baseline_indi_k_indi,
            indi_k_psi=baseline_indi_k_psi,
            indi_yaw_damping=baseline_indi_yaw_damping,
            indi_calib_delta_cmd=baseline_indi_calib_delta_cmd,
            indi_calib_duration_s=baseline_indi_calib_duration_s,
            indi_calib_ignore_s=baseline_indi_calib_ignore_s,
            indi_calib_window_s=baseline_indi_calib_window_s,
            indi_g_hat_default=baseline_indi_g_hat_default,
            indi_tau_xyz_s=baseline_indi_tau_xyz_s,
            indi_xy_delay_steps=baseline_indi_xy_delay_steps,
            indi_z_backcalc_gain=baseline_indi_z_backcalc_gain,
            indi_z_vz_limit_inner=baseline_indi_z_vz_limit_inner,
            indi_hedge_xy=baseline_indi_hedge_xy,
            indi_hedge_z=baseline_indi_hedge_z,
            indi_bias_rate_xy=baseline_indi_bias_rate_xy,
            indi_bias_err_clip_xy=baseline_indi_bias_err_clip_xy,
            indi_bias_cmd_limit_xy=baseline_indi_bias_cmd_limit_xy,
            indi_split_xy=baseline_indi_split_xy,
            indi_theta_ax_gain=baseline_indi_theta_ax_gain,
            indi_x_delay_steps=baseline_indi_x_delay_steps,
            indi_phi_guidance_kp=baseline_indi_phi_guidance_kp,
            indi_phi_guidance_kd=baseline_indi_phi_guidance_kd,
            indi_phi_guidance_ki=baseline_indi_phi_guidance_ki,
            indi_phi_guidance_limit_deg=baseline_indi_phi_guidance_limit_deg,
            shmpc_config=shmpc_cfg,
        )
        set_pedal_gain!(ctl, k_ped)
        set_trim_attitude!(ctl, trim_phi, trim_theta)
        ctl
    end

    # Allocate state and derivative vectors.
    state_dim = (Bool(use_full_order) ? NSTATES : NX_EXT) + NDISTATES
    x = zeros(state_dim)
    xdot = zeros(state_dim)

    # Build the environment struct.
    env = TD3Env(
        dt,
        Int(frame_skip),
        integrator_code(integrator),
        0.0,
        x,
        xdot,
        x0_trim,
        u0_trim,
        x0_red,
        Bool(use_full_order),
        0,
        Int(floor(horizon / dt)),
        target_vx_ft,
        trim_phi,
        trim_theta,
        trim_psi,
        action_scale,
        action_bias,
        direct_u_rate_limit_vec,
        A10,
        B10,
        CA10,
        CBinv10,
        CAwPQR,
        CBinvWPQR,
        Bool(z_di_enabled),
        float(z_di_cmd_tau_s),
        float(z_di_kp),
        float(z_di_ki),
        float(z_di_int_limit),
        float(z_di_wref_limit_fps),
        0.0,
        0.0,
        1.0,
        Bool(enable_ceti),
        float(ceti_wind_dir_deg),
        Bool(randomize_ceti_seed),
        Int(ceti_seed),
        float(ceti_sigma_w),
        float(ceti_u_inf),
        Bool(ship_motion_enabled),
        Bool(wait_for_quiescent),
        control_mode_sym,
        baseline_controller,
        mixer_cfg,
        obs_cfg,
        reward_cfg,
        success_cfg,
        safety_cfg,
        cost_cfg,
        failure_cfg,
        Bool(ignore_yaw_error),
        zeros(3),
        [
            float(target_point_jitter_xy_m) * M2FT,
            float(target_point_jitter_xy_m) * M2FT,
            float(target_point_jitter_z_m) * M2FT,
        ],
        float(obs_noise_std),
        float(bias_estimate_alpha),
        0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        1.0,
        0.0,
        zeros(4),
        zeros(4),
        zeros(4),
        zeros(4),
        zeros(3),
        zero_reward_terms(),
        zero_cost_terms(),
        0.0,
        false,
        0.0,
        false,
        0,
        0,
        0,
        false,
        false,
        0.0,
        0,
        0,
        0.0,
        0.0,
        0,
        0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0,
        "init",
        rng
    )

    calibrate_baseline_controller!(env)

    # Initialize the state and return the env handle (keep reset randomization).
    reset!(env; randomize=true)
    return env
end

end

