const SHMPC_MOD_INVOCATION_DIR = pwd()

if pwd() != @__DIR__
    cd(@__DIR__)
end

using LinearAlgebra
using Printf

include("run_shmpc_case_cde.jl")
include("shmpc_modified_core.jl")

const SHMPC_MOD_OUTPUT_DIR = joinpath(@__DIR__, "outputs", "shmpc_modified_cases")

Base.@kwdef mutable struct ModifiedCaseConfig
    case_name::String
    output_dir::String = SHMPC_MOD_OUTPUT_DIR
    block_count::Int = 17
    touchdown_block_count::Int = 6
    touchdown_steps::Int = 8
    input_tightening_deg::Float64 = 0.10
    adaptive_input_tightening_deg::Float64 = 0.12
    deck_tube_margin_m::Float64 = 0.08
    adaptive_deck_margin_m::Float64 = 0.08
    approach_reference_margin_m::Float64 = 0.12
    touchdown_reference_margin_m::Float64 = 0.04
    z0_position_radius_m::Float64 = 0.20
    z0_velocity_radius_mps::Float64 = 0.20
    z0_rate_radius_degps::Float64 = 2.0
    z0_attitude_radius_deg::Float64 = 1.0
    z0_penalty_scale::Float64 = 1.0
    enable_terminal_set::Bool = true
    terminal_set_soft::Bool = true
    terminal_funnel_steps::Int = 18
    terminal_funnel_start_scale::Float64 = 3.0
    terminal_slack_quad_weight::Float64 = 1.0e6
    terminal_slack_linear_weight::Float64 = 1.0e3
    terminal_entry_clearance_m::Float64 = 0.35
    terminal_xy_tol_m::Float64 = 2.0
    terminal_z_tol_m::Float64 = 0.35
    terminal_vel_tol_mps::Float64 = 3.0
    terminal_rate_tol_degps::Float64 = 15.0
    terminal_att_tol_deg::Float64 = 12.0
    touchdown_xy_tol_m::Float64 = 0.90
    touchdown_z_tol_m::Float64 = 0.12
    touchdown_vel_tol_mps::Float64 = 1.40
    touchdown_rate_tol_degps::Float64 = 8.0
    touchdown_att_tol_deg::Float64 = 6.0
    enable_ancillary::Bool = true
    ancillary_gain_scale::Float64 = 2.0
    touchdown_gain_scale::Float64 = 2.4
    disturbance_gain_scale::Float64 = 0.50
    observer_alpha::Float64 = 0.20
    observer_beta::Float64 = 0.08
    ceti_seed::Int = 1
    forecast_tube::ForecastErrorTubeConfig = ForecastErrorTubeConfig()
end

function modified_approach_weights(base_cfg)
    q_stage = [
        0.8, 0.8, 0.8,
        0.25, 0.25, max(getfield(base_cfg, :stage_z_weight), 60.0),
        0.05, 0.05, 0.02,
        0.5, 0.5, max(getfield(base_cfg, :stage_psi_weight), 1.0e-3),
    ]
    q_terminal = [
        2.0e3, 2.0e3, 2.0e3,
        5.0e4, 5.0e4, max(getfield(base_cfg, :terminal_weight), 5.0e4),
        1.0e3, 1.0e3, 1.0e3,
        4.0e3, 4.0e3, 4.0e3,
    ]
    return SHMPCWeights(
        q_stage_diag=q_stage,
        q_terminal_diag=q_terminal,
        r_input_diag=fill(getfield(base_cfg, :input_weight), 4),
        r_delta_diag=fill(max(getfield(base_cfg, :delta_weight), 2.0), 4),
    )
end

function modified_touchdown_weights(base_cfg)
    q_stage = [
        3.0, 3.0, 3.5,
        3.0e2, 3.0e2, max(getfield(base_cfg, :stage_z_weight), 80.0),
        0.20, 0.20, 0.10,
        1.0, 1.0, max(2.0e-3, getfield(base_cfg, :stage_psi_weight)),
    ]
    q_terminal = [
        1.2e4, 1.2e4, 1.2e4,
        1.5e5, 1.5e5, max(1.5e5, getfield(base_cfg, :terminal_weight)),
        6.0e3, 6.0e3, 6.0e3,
        1.2e4, 1.2e4, 1.2e4,
    ]
    return SHMPCWeights(
        q_stage_diag=q_stage,
        q_terminal_diag=q_terminal,
        r_input_diag=fill(0.8 * getfield(base_cfg, :input_weight), 4),
        r_delta_diag=fill(max(1.0, 0.8 * getfield(base_cfg, :delta_weight)), 4),
    )
end

function parse_forecast_triplet(value::AbstractString, name::AbstractString)
    vals = split(value, ",")
    length(vals) == 3 || error("Expected --$(name)=a,b,c")
    return [parse(Float64, strip(v)) for v in vals]
end

function set_forecast_static_bound!(cfg::ForecastErrorTubeConfig, key::Symbol, values::Vector{Float64})
    pos = forecast_triplet_from_static(cfg.static_bounds, :position_m)
    vel = forecast_triplet_from_static(cfg.static_bounds, :velocity_mps)
    att = forecast_triplet_from_static(cfg.static_bounds, :attitude_rad)
    rate = forecast_triplet_from_static(cfg.static_bounds, :angular_rate_radps)
    if key == :position_m
        pos .= abs.(values)
    elseif key == :velocity_mps
        vel .= abs.(values)
    elseif key == :attitude_rad
        att .= abs.(values)
    elseif key == :angular_rate_radps
        rate .= abs.(values)
    else
        error("Unknown forecast static bound key $(key)")
    end
    cfg.static_bounds = (
        position_m=collect(pos),
        velocity_mps=collect(vel),
        attitude_rad=collect(att),
        angular_rate_radps=collect(rate),
    )
    return cfg
end

function parse_forecast_table(value::AbstractString)
    isempty(strip(value)) && return Float64[]
    return [parse(Float64, strip(v)) for v in split(value, ",") if !isempty(strip(v))]
end

function set_forecast_growth_param!(cfg::ForecastErrorTubeConfig, key::Symbol, value)
    slope = float(forecast_growth_param(cfg.growth_params, :slope, 0.0))
    sqrt_scale = float(forecast_growth_param(cfg.growth_params, :sqrt_scale, 0.0))
    table = collect(float.(forecast_growth_param(cfg.growth_params, :table, Float64[])))
    if key == :slope
        slope = parse(Float64, value)
    elseif key == :sqrt_scale
        sqrt_scale = parse(Float64, value)
    elseif key == :table
        table = parse_forecast_table(value)
    else
        error("Unknown forecast growth parameter $(key)")
    end
    cfg.growth_params = (
        slope=slope,
        sqrt_scale=sqrt_scale,
        table=table,
    )
    return cfg
end

function modified_cases_from_args(args::Vector{String})
    case_names = ["A", "B", "C", "D", "E"]
    overrides = Dict{String, String}()
    for arg in args
        startswith(arg, "--") || error("Unknown argument format: $(arg)")
        parts = split(arg[3:end], "="; limit=2)
        length(parts) == 2 || error("Expected --key=value, got $(arg)")
        key, value = parts
        if key == "case"
            val = lowercase(value)
            if val == "all"
                case_names = ["A", "B", "C", "D", "E"]
            elseif val in ("a", "b", "c", "d", "e")
                case_names = [uppercase(value)]
            else
                error("Unknown case $(value). Use A, B, C, D, E, or all.")
            end
        else
            overrides[key] = value
        end
    end

    cfgs = ModifiedCaseConfig[]
    for case_name in case_names
        key = lowercase(case_name)
        cfg = if key == "e"
            ModifiedCaseConfig(
                case_name=case_name,
                block_count=35,
                touchdown_block_count=1,
                touchdown_steps=0,
                input_tightening_deg=0.12,
                adaptive_input_tightening_deg=0.16,
                deck_tube_margin_m=0.16,
                adaptive_deck_margin_m=0.14,
                approach_reference_margin_m=0.22,
                terminal_entry_clearance_m=0.35,
                enable_terminal_set=false,
                terminal_funnel_steps=0,
                touchdown_xy_tol_m=1.10,
                touchdown_vel_tol_mps=1.60,
                ancillary_gain_scale=1.0,
                disturbance_gain_scale=0.1,
            )
        elseif key in ("c", "d")
            ModifiedCaseConfig(
                case_name=case_name,
                block_count=20,
                touchdown_block_count=8,
                touchdown_steps=8,
                deck_tube_margin_m=0.16,
                adaptive_deck_margin_m=0.14,
                approach_reference_margin_m=0.24,
                touchdown_reference_margin_m=0.10,
                terminal_entry_clearance_m=0.55,
                enable_terminal_set=false,
                terminal_funnel_steps=12,
                ancillary_gain_scale=2.0,
                disturbance_gain_scale=0.5,
            )
        else
            ModifiedCaseConfig(
                case_name=case_name,
                terminal_funnel_steps=18,
                terminal_xy_tol_m=0.75,
                terminal_z_tol_m=0.10,
                touchdown_xy_tol_m=0.75,
                touchdown_z_tol_m=0.10,
                terminal_entry_clearance_m=0.40,
            )
        end
        for (key, value) in overrides
            if key == "output-dir"
                cfg.output_dir = isabspath(value) ? value : abspath(joinpath(SHMPC_MOD_INVOCATION_DIR, value))
            elseif key == "block-count"
                cfg.block_count = parse(Int, value)
            elseif key == "touchdown-block-count"
                cfg.touchdown_block_count = parse(Int, value)
            elseif key == "touchdown-steps"
                cfg.touchdown_steps = parse(Int, value)
            elseif key == "input-tightening-deg"
                cfg.input_tightening_deg = parse(Float64, value)
            elseif key == "adaptive-input-tightening-deg"
                cfg.adaptive_input_tightening_deg = parse(Float64, value)
            elseif key == "deck-tube-margin-m"
                cfg.deck_tube_margin_m = parse(Float64, value)
            elseif key == "adaptive-deck-margin-m"
                cfg.adaptive_deck_margin_m = parse(Float64, value)
            elseif key == "approach-reference-margin-m"
                cfg.approach_reference_margin_m = parse(Float64, value)
            elseif key == "touchdown-reference-margin-m"
                cfg.touchdown_reference_margin_m = parse(Float64, value)
            elseif key == "z0-position-radius-m"
                cfg.z0_position_radius_m = parse(Float64, value)
            elseif key == "z0-velocity-radius-mps"
                cfg.z0_velocity_radius_mps = parse(Float64, value)
            elseif key == "ancillary-gain-scale"
                cfg.ancillary_gain_scale = parse(Float64, value)
            elseif key == "touchdown-gain-scale"
                cfg.touchdown_gain_scale = parse(Float64, value)
            elseif key == "disturbance-gain-scale"
                cfg.disturbance_gain_scale = parse(Float64, value)
            elseif key == "observer-alpha"
                cfg.observer_alpha = parse(Float64, value)
            elseif key == "observer-beta"
                cfg.observer_beta = parse(Float64, value)
            elseif key == "ceti-seed"
                cfg.ceti_seed = parse(Int, value)
            elseif key == "terminal-funnel-steps"
                cfg.terminal_funnel_steps = parse(Int, value)
            elseif key == "terminal-funnel-start-scale"
                cfg.terminal_funnel_start_scale = parse(Float64, value)
            elseif key == "terminal-xy-tol-m"
                cfg.terminal_xy_tol_m = parse(Float64, value)
            elseif key == "terminal-z-tol-m"
                cfg.terminal_z_tol_m = parse(Float64, value)
            elseif key == "terminal-entry-clearance-m"
                cfg.terminal_entry_clearance_m = parse(Float64, value)
            elseif key == "touchdown-xy-tol-m"
                cfg.touchdown_xy_tol_m = parse(Float64, value)
            elseif key == "touchdown-z-tol-m"
                cfg.touchdown_z_tol_m = parse(Float64, value)
            elseif key == "disable-terminal-set"
                cfg.enable_terminal_set = !parse(Bool, value)
            elseif key == "disable-ancillary"
                cfg.enable_ancillary = !parse(Bool, value)
            elseif key == "forecast-tube-enabled"
                cfg.forecast_tube.enabled = parse(Bool, value)
                if cfg.forecast_tube.enabled && cfg.forecast_tube.mode == :off
                    cfg.forecast_tube.mode = :fixed_tube
                end
            elseif key == "forecast-tube-mode"
                cfg.forecast_tube.mode = Symbol(lowercase(value))
                cfg.forecast_tube.enabled = cfg.forecast_tube.mode != :off
            elseif key == "forecast-source"
                cfg.forecast_tube.source = Symbol(lowercase(value))
            elseif key == "forecast-confidence-scale"
                cfg.forecast_tube.confidence_scale = parse(Float64, value)
            elseif key == "forecast-position-bounds-m"
                set_forecast_static_bound!(cfg.forecast_tube, :position_m, parse_forecast_triplet(value, key))
            elseif key == "forecast-velocity-bounds-mps"
                set_forecast_static_bound!(cfg.forecast_tube, :velocity_mps, parse_forecast_triplet(value, key))
            elseif key == "forecast-attitude-bounds-rad"
                set_forecast_static_bound!(cfg.forecast_tube, :attitude_rad, parse_forecast_triplet(value, key))
            elseif key == "forecast-angular-rate-bounds-radps"
                set_forecast_static_bound!(cfg.forecast_tube, :angular_rate_radps, parse_forecast_triplet(value, key))
            elseif key == "forecast-growth-model"
                cfg.forecast_tube.horizon_growth_model = Symbol(lowercase(value))
            elseif key == "forecast-growth-slope"
                set_forecast_growth_param!(cfg.forecast_tube, :slope, value)
            elseif key == "forecast-growth-sqrt-scale"
                set_forecast_growth_param!(cfg.forecast_tube, :sqrt_scale, value)
            elseif key == "forecast-growth-table"
                set_forecast_growth_param!(cfg.forecast_tube, :table, value)
            elseif key == "forecast-abort-if-terminal-empty"
                cfg.forecast_tube.abort_if_terminal_set_empty = parse(Bool, value)
            else
                error("Unknown argument --$(key)")
            end
        end
        push!(cfgs, cfg)
    end
    return cfgs
end

function modified_base_config(mod_cfg::ModifiedCaseConfig)
    key = lowercase(mod_cfg.case_name)
    if key in ("a", "b")
        cfg = default_case_config(key)
    else
        cfg = default_cde_config(key)
    end
    cfg.output_dir = mod_cfg.output_dir
    cfg.solver_warm_start = false
    cfg.soft_deck_constraint = false
    if cfg isa CDEConfig
        cfg.ceti_seed = mod_cfg.ceti_seed
    end
    cfg.terminal_clearance_m = max(getfield(cfg, :terminal_clearance_m), mod_cfg.terminal_entry_clearance_m)
    return cfg
end

function modified_build_model(base_cfg)
    return base_cfg isa CDEConfig ? build_cde_model(base_cfg) : build_case_model(base_cfg)
end

function modified_setup_disturbance(base_cfg, model)
    if base_cfg isa CDEConfig
        global CETI_INPUT_FN = base_cfg.enable_ceti ? build_ceti_pct_fn(base_cfg, model) : (t -> zeros(4))
        global EXTERNAL_WIND_NED_FN = (t, x) -> zeros(3)
    else
        global CETI_INPUT_FN = t -> zeros(4)
    end
    global GE_ENABLED = false
    global GE_GROUND_Z_NED = 0.0
    global GE_MIN_H_OVER_R = 0.5
    global GE_MIN_SCALE = 0.2
end

function modified_z0_radius_and_penalty(problem::SHMPCProblem, cfg::ModifiedCaseConfig)
    nx = size(problem.Ad, 1)
    radius = zeros(Float64, nx)
    penalty = zeros(Float64, nx)
    vel_ft = cfg.z0_velocity_radius_mps * CASEAB_M2FT
    pos_ft = cfg.z0_position_radius_m * CASEAB_M2FT
    rate_radps = cfg.z0_rate_radius_degps * D2R
    att_rad = cfg.z0_attitude_radius_deg * D2R
    for i in 1:3
        radius[i] = vel_ft
    end
    for i in 4:6
        radius[i] = rate_radps
    end
    for i in 7:9
        radius[i] = att_rad
    end
    for i in 10:12
        radius[i] = pos_ft
    end
    for i in 1:min(12, nx)
        if radius[i] > 0.0
            penalty[i] = cfg.z0_penalty_scale / max(radius[i]^2, 1.0e-9)
        end
    end
    return radius, penalty
end

smoothstep01(x::Real) = begin
    z = clamp(float(x), 0.0, 1.0)
    z * z * (3.0 - 2.0 * z)
end

function modified_terminal_tol_vector(mod_cfg::ModifiedCaseConfig, phase::Symbol)
    if phase == :touchdown
        return [
            mod_cfg.touchdown_vel_tol_mps,
            mod_cfg.touchdown_vel_tol_mps,
            mod_cfg.touchdown_vel_tol_mps,
            mod_cfg.touchdown_xy_tol_m,
            mod_cfg.touchdown_xy_tol_m,
            mod_cfg.touchdown_z_tol_m,
            mod_cfg.touchdown_rate_tol_degps * D2R,
            mod_cfg.touchdown_rate_tol_degps * D2R,
            mod_cfg.touchdown_rate_tol_degps * D2R,
            mod_cfg.touchdown_att_tol_deg * D2R,
            mod_cfg.touchdown_att_tol_deg * D2R,
            mod_cfg.touchdown_att_tol_deg * D2R,
        ]
    end
    return [
        mod_cfg.terminal_vel_tol_mps,
        mod_cfg.terminal_vel_tol_mps,
        mod_cfg.terminal_vel_tol_mps,
        mod_cfg.terminal_xy_tol_m,
        mod_cfg.terminal_xy_tol_m,
        mod_cfg.terminal_z_tol_m,
        mod_cfg.terminal_rate_tol_degps * D2R,
        mod_cfg.terminal_rate_tol_degps * D2R,
        mod_cfg.terminal_rate_tol_degps * D2R,
        mod_cfg.terminal_att_tol_deg * D2R,
        mod_cfg.terminal_att_tol_deg * D2R,
        mod_cfg.terminal_att_tol_deg * D2R,
    ]
end

function modified_deck_upper_bound_abs_z_m(base_cfg, mod_cfg::ModifiedCaseConfig, t_query::Real, local_step::Integer, horizon_steps::Integer, phase::Symbol)
    if phase == :touchdown
        return touchdown_reference_abs_si(base_cfg, t_query)[6] - mod_cfg.touchdown_reference_margin_m
    end
    return deck_upper_bound_abs_z_m(base_cfg, t_query, local_step, horizon_steps)
end

function modified_reference_target_abs_si(base_cfg, mod_cfg::ModifiedCaseConfig, t_query::Real, local_step::Integer, horizon_steps::Integer, phase::Symbol)
    y = touchdown_reference_abs_si(base_cfg, t_query)
    z_bound = modified_deck_upper_bound_abs_z_m(base_cfg, mod_cfg, t_query, local_step, horizon_steps, phase)
    z_margin = phase == :touchdown ? mod_cfg.touchdown_reference_margin_m : mod_cfg.approach_reference_margin_m
    y[6] = min(y[6], z_bound - z_margin)
    return y
end

function modified_terminal_center_abs_si(base_cfg, mod_cfg::ModifiedCaseConfig, t_query::Real, local_step::Integer, horizon_steps::Integer, phase::Symbol)
    y = modified_reference_target_abs_si(base_cfg, mod_cfg, t_query, local_step, horizon_steps, phase)
    z_bound = modified_deck_upper_bound_abs_z_m(base_cfg, mod_cfg, t_query, local_step, horizon_steps, phase)
    extra = phase == :touchdown ? 0.0 : max(0.02, 0.25 * mod_cfg.approach_reference_margin_m)
    y[6] = min(y[6], z_bound - extra)
    return y
end

function modified_stage_reference_abs_matrix(base_cfg, mod_cfg::ModifiedCaseConfig, y_now_abs::AbstractVector{<:Real}, t_now::Real, horizon_steps::Integer; phase::Symbol=:approach)
    H = Int(horizon_steps)
    y_ref = zeros(Float64, 12, H)
    y_now = collect(float.(y_now_abs))
    dt = getfield(base_cfg, :dt_s)
    for k in 1:H
        t_ref = t_now + k * dt
        y_goal = modified_reference_target_abs_si(base_cfg, mod_cfg, t_ref, k, H, phase)
        a_pos = phase == :touchdown ? smoothstep01(min(1.0, 1.35 * k / H)) : smoothstep01(k / H)
        a_dyn = phase == :touchdown ? smoothstep01(min(1.0, 1.50 * sqrt(k / H))) : smoothstep01(sqrt(k / H))
        yk = similar(y_goal)
        yk[1:3] .= (1.0 - a_dyn) .* y_now[1:3] .+ a_dyn .* y_goal[1:3]
        yk[4:6] .= (1.0 - a_pos) .* y_now[4:6] .+ a_pos .* y_goal[4:6]
        yk[7:9] .= (1.0 - a_dyn) .* y_now[7:9] .+ a_dyn .* y_goal[7:9]
        yk[10:12] .= (1.0 - a_dyn) .* y_now[10:12] .+ a_dyn .* y_goal[10:12]
        yk[6] = min(yk[6], y_goal[6])
        y_ref[:, k] .= yk
    end
    return y_ref
end

function modified_observer_limits()
    return [
        3.0, 3.0, 3.0,
        6.0, 6.0, 4.0,
        25.0 * D2R, 25.0 * D2R, 25.0 * D2R,
        10.0 * D2R, 10.0 * D2R, 15.0 * D2R,
    ]
end

function modified_observer_update!(dhat_y::AbstractVector{<:Real}, dhat_rate::AbstractVector{<:Real}, residual::AbstractVector{<:Real}, cfg::ModifiedCaseConfig, dt::Real)
    innovation = collect(float.(residual)) .- dhat_y
    alpha = clamp(cfg.observer_alpha, 0.0, 1.0)
    beta = clamp(cfg.observer_beta, 0.0, 1.0)
    dhat_rate .= (1.0 - beta) .* dhat_rate .+ (beta / max(float(dt), 1.0e-6)) .* innovation
    dhat_y .= dhat_y .+ float(dt) .* dhat_rate .+ alpha .* innovation
    limits = modified_observer_limits()
    dhat_y .= clamp.(dhat_y, -limits, limits)
    rate_limits = 4.0 .* limits ./ max(float(dt), 1.0e-6)
    dhat_rate .= clamp.(dhat_rate, -rate_limits, rate_limits)
    return nothing
end

function modified_observer_metric(dhat_y::AbstractVector{<:Real})
    limits = modified_observer_limits()
    return norm(collect(float.(dhat_y)) ./ limits)
end

function modified_merge_interval(lo_old::Real, hi_old::Real, lo_new::Real, hi_new::Real)
    lo = max(float(lo_old), float(lo_new))
    hi = min(float(hi_old), float(hi_new))
    if lo <= hi
        return lo, hi
    end
    mid = 0.5 * (lo + hi)
    return mid - 1.0e-6, mid + 1.0e-6
end

function modified_apply_tightening!(
    bounds::SHMPCBounds,
    base_cfg,
    mod_cfg::ModifiedCaseConfig,
    horizon_steps::Integer,
    t_now::Real;
    phase::Symbol=:approach,
    disturbance_metric::Real=0.0,
)
    H = Int(horizon_steps)
    dist_scale = clamp(float(disturbance_metric), 0.0, 2.0)
    input_margin = mod_cfg.input_tightening_deg + mod_cfg.adaptive_input_tightening_deg * min(dist_scale, 1.5)
    deck_margin = mod_cfg.deck_tube_margin_m + mod_cfg.adaptive_deck_margin_m * min(dist_scale, 1.5)
    if phase == :touchdown
        input_margin += 0.03
        deck_margin += 0.01
    end

    for idx in eachindex(bounds.u_min)
        if isfinite(bounds.u_min[idx])
            bounds.u_min[idx] += input_margin
        end
        if isfinite(bounds.u_max[idx])
            bounds.u_max[idx] -= input_margin
        end
    end
    for k in 1:H
        z_bound = modified_deck_upper_bound_abs_z_m(base_cfg, mod_cfg, t_now + k * getfield(base_cfg, :dt_s), k, H, phase) - deck_margin
        if isfinite(bounds.y_max[6, k])
            bounds.y_max[6, k] = min(bounds.y_max[6, k], z_bound)
        else
            bounds.y_max[6, k] = z_bound
        end
    end

    if mod_cfg.enable_terminal_set
        funnel_steps = min(H, max(1, phase == :touchdown ? H : mod_cfg.terminal_funnel_steps))
        tol_final = modified_terminal_tol_vector(mod_cfg, phase)
        k0 = H - funnel_steps + 1
        dt = getfield(base_cfg, :dt_s)
        for k in k0:H
            alpha = funnel_steps == 1 ? 1.0 : float(k - k0) / float(funnel_steps - 1)
            scale = 1.0 + max(mod_cfg.terminal_funnel_start_scale - 1.0, 0.0) * (1.0 - alpha)
            tol = tol_final .* scale
            y_ctr = modified_terminal_center_abs_si(base_cfg, mod_cfg, t_now + k * dt, k, H, phase)
            for i in 1:12
                lo, hi = modified_merge_interval(bounds.y_min[i, k], bounds.y_max[i, k], y_ctr[i] - tol[i], y_ctr[i] + tol[i])
                bounds.y_min[i, k] = lo
                bounds.y_max[i, k] = hi
                if mod_cfg.terminal_set_soft
                    bounds.soften_y_min[i, k] = true
                    if i != 6
                        bounds.soften_y_max[i, k] = true
                    end
                end
            end
            z_hard = modified_deck_upper_bound_abs_z_m(base_cfg, mod_cfg, t_now + k * dt, k, H, phase) - deck_margin
            bounds.y_max[6, k] = min(bounds.y_max[6, k], z_hard)
        end
        bounds.slack_quad_weight = max(bounds.slack_quad_weight, mod_cfg.terminal_slack_quad_weight)
        bounds.slack_linear_weight = max(bounds.slack_linear_weight, mod_cfg.terminal_slack_linear_weight)
    end
    return input_margin, deck_margin
end

function modified_ancillary_gain(mod_cfg::ModifiedCaseConfig)
    K = zeros(4, 12)
    s = mod_cfg.ancillary_gain_scale
    K[1, 2] = 0.12s
    K[1, 5] = 0.03s
    K[1, 10] = 1.20s
    K[2, 1] = -0.12s
    K[2, 4] = -0.03s
    K[2, 11] = -1.20s
    K[3, 3] = -0.80s
    K[3, 6] = -1.20s
    K[4, 9] = 0.20s
    K[4, 12] = 0.60s
    return K
end

function modified_disturbance_gain(mod_cfg::ModifiedCaseConfig)
    return mod_cfg.disturbance_gain_scale .* modified_ancillary_gain(mod_cfg)
end

function modified_clamp_actual_control(theta_cmd_deg::Vector{Float64}, theta_prev_deg::Vector{Float64}, base_cfg)
    limit = collect(float.(getfield(base_cfg, :input_limits_deg)))
    theta = clamp.(theta_cmd_deg, -limit, limit)
    du_step = (2.0 .* limit) .* (getfield(base_cfg, :dt_s) / max(getfield(base_cfg, :input_full_range_time_s), 1.0e-6))
    return clamp.(theta, theta_prev_deg .- du_step, theta_prev_deg .+ du_step)
end

function write_modified_case_csv(result)
    cfg = result.cfg
    case_key = lowercase(cfg.case_name)
    path = joinpath(result.modified_cfg.output_dir, "case_$(case_key)_timeseries.csv")
    mkpath(dirname(path))
    open(path, "w") do io
        header = [
            "time_s",
            "heli_U_mps", "heli_V_mps", "heli_W_mps",
            "heli_X_m", "heli_Y_m", "heli_Z_m",
            "heli_P_radps", "heli_Q_radps", "heli_R_radps",
            "heli_phi_rad", "heli_theta_rad", "heli_psi_rad",
            "target_U_mps", "target_V_mps", "target_W_mps",
            "target_X_m", "target_Y_m", "target_Z_m",
            "target_P_radps", "target_Q_radps", "target_R_radps",
            "target_phi_rad", "target_theta_rad", "target_psi_rad",
            "theta_c_deg", "theta_s_deg", "theta_0_deg", "theta_T_deg",
            "u_lat_pct", "u_lon_pct", "u_col_pct", "u_ped_pct",
            "beta0_deg", "betac_deg", "betas_deg", "betad_deg",
            "zeta0_deg", "zetac_deg", "zetas_deg", "zetad_deg",
            "deck_plane_upper_z_m",
            "z0_error_norm", "ancillary_norm_deg", "disturbance_norm", "disturbance_rate_norm",
            "input_tightening_deg_effective", "deck_margin_buffer_m_effective",
            "forecast_position_radius_m", "forecast_velocity_radius_mps",
            "forecast_attitude_radius_rad", "forecast_rate_radius_radps",
            "forecast_input_tightening_deg", "forecast_deck_margin_m",
            "forecast_terminal_margin",
            "forecast_terminal_set_empty", "forecast_commit_allowed",
            "phase", "solver_status", "solver_feasible", "solver_objective", "solver_time_s", "solver_violation",
        ]
        println(io, join(header, ","))
        for i in eachindex(result.time_s)
            x = result.state_hist[:, i]
            y_abs = shmpc_output_from_state_si(x)
            y_tgt = result.target_hist[:, i]
            rotor = rotor_modal_angles_deg(x)
            row_num = [
                result.time_s[i],
                y_abs[1], y_abs[2], y_abs[3],
                y_abs[4], y_abs[5], y_abs[6],
                y_abs[7], y_abs[8], y_abs[9],
                y_abs[10], y_abs[11], y_abs[12],
                y_tgt[1], y_tgt[2], y_tgt[3],
                y_tgt[4], y_tgt[5], y_tgt[6],
                y_tgt[7], y_tgt[8], y_tgt[9],
                y_tgt[10], y_tgt[11], y_tgt[12],
                result.theta_cmd_hist[1, i],
                result.theta_cmd_hist[2, i],
                result.theta_cmd_hist[3, i],
                result.theta_cmd_hist[4, i],
                result.u_pct_hist[1, i],
                result.u_pct_hist[2, i],
                result.u_pct_hist[3, i],
                result.u_pct_hist[4, i],
                rotor.beta0,
                rotor.betac,
                rotor.betas,
                rotor.betad,
                rotor.zeta0,
                rotor.zetac,
                rotor.zetas,
                rotor.zetad,
                result.deck_plane_upper_z_m[i],
                result.z0_error_norm[i],
                result.ancillary_norm_deg[i],
                result.disturbance_norm[i],
                result.disturbance_rate_norm[i],
                result.input_tightening_hist_deg[i],
                result.deck_margin_buffer_hist_m[i],
                result.forecast_position_radius_hist_m[i],
                result.forecast_velocity_radius_hist_mps[i],
                result.forecast_attitude_radius_hist_rad[i],
                result.forecast_rate_radius_hist_radps[i],
                result.forecast_input_tightening_hist_deg[i],
                result.forecast_deck_margin_hist_m[i],
                result.forecast_terminal_margin_hist[i],
            ]
            num_txt = join(map(v -> @sprintf("%.9f", float(v)), row_num), ",")
            str_txt = join([
                string(result.forecast_terminal_empty_hist[i]),
                string(result.forecast_commit_allowed_hist[i]),
                result.phase_hist[i],
                result.solver_status[i],
                string(result.solver_feasible[i]),
                @sprintf("%.9f", float(result.solver_obj[i])),
                @sprintf("%.9f", float(result.solver_time_s[i])),
                @sprintf("%.9f", float(result.solver_violation[i])),
            ], ",")
            println(io, string(num_txt, ",", str_txt))
        end
    end
    return path
end

function run_modified_case(mod_cfg::ModifiedCaseConfig)
    mkpath(mod_cfg.output_dir)
    base_cfg = modified_base_config(mod_cfg)
    model = modified_build_model(base_cfg)
    modified_setup_disturbance(base_cfg, model)

    N_app = getfield(base_cfg, :horizon_steps)
    N_td = max(mod_cfg.touchdown_steps, 0)
    N_total = N_app + N_td
    dt = getfield(base_cfg, :dt_s)

    approach_problem = SHMPCProblem(
        Ad=model.problem.Ad,
        Bd=model.problem.Bd,
        Cd=model.problem.Cd,
        weights=modified_approach_weights(base_cfg),
        max_horizon_steps=N_app,
        solver=model.problem.solver,
    )
    touchdown_problem = SHMPCProblem(
        Ad=model.problem.Ad,
        Bd=model.problem.Bd,
        Cd=model.problem.Cd,
        weights=modified_touchdown_weights(base_cfg),
        max_horizon_steps=max(N_td, 1),
        solver=model.problem.solver,
    )
    radius, penalty = modified_z0_radius_and_penalty(approach_problem, mod_cfg)
    approach_cache = SHMPCModifiedCache(
        problem=approach_problem,
        cfg=SHMPCModifiedSolverConfig(
            block_count=mod_cfg.block_count,
            z0_radius=radius,
            z0_penalty_diag=penalty,
        ),
    )
    touchdown_cache = SHMPCModifiedCache(
        problem=touchdown_problem,
        cfg=SHMPCModifiedSolverConfig(
            block_count=max(1, mod_cfg.touchdown_block_count),
            z0_radius=radius,
            z0_penalty_diag=penalty,
        ),
    )

    times = collect(0.0:dt:(N_total * dt))
    nx = length(model.x_trim)
    state_hist = zeros(nx, N_total + 1)
    target_hist = zeros(12, N_total + 1)
    plane_hist = fill(NaN, N_total + 1)
    theta_cmd_hist = zeros(4, N_total + 1)
    u_pct_hist = zeros(4, N_total + 1)
    solver_status = fill("not_run", N_total + 1)
    solver_feasible = falses(N_total + 1)
    solver_obj = fill(NaN, N_total + 1)
    solver_time_s = fill(NaN, N_total + 1)
    solver_violation = fill(NaN, N_total + 1)
    phase_hist = fill("not_run", N_total + 1)
    z0_error_norm = fill(NaN, N_total + 1)
    ancillary_norm_deg = fill(NaN, N_total + 1)
    disturbance_norm = fill(NaN, N_total + 1)
    disturbance_rate_norm = fill(NaN, N_total + 1)
    input_tightening_hist_deg = fill(NaN, N_total + 1)
    deck_margin_buffer_hist_m = fill(NaN, N_total + 1)
    forecast_position_radius_hist_m = fill(0.0, N_total + 1)
    forecast_velocity_radius_hist_mps = fill(0.0, N_total + 1)
    forecast_attitude_radius_hist_rad = fill(0.0, N_total + 1)
    forecast_rate_radius_hist_radps = fill(0.0, N_total + 1)
    forecast_input_tightening_hist_deg = fill(0.0, N_total + 1)
    forecast_deck_margin_hist_m = fill(0.0, N_total + 1)
    forecast_terminal_margin_hist = fill(Inf, N_total + 1)
    forecast_terminal_empty_hist = falses(N_total + 1)
    forecast_commit_allowed_hist = trues(N_total + 1)
    forecast_commit_denied_count = 0

    x_abs = initial_state_abs(base_cfg, model)
    xdot = vec(GenHel!(zeros(nx), x_abs, model.u_trim_pct, 0.0))
    theta_prev_deg = copy(model.theta_trim_deg)
    last_result = nothing
    failed_reason = "time_limit"
    dhat_y = zeros(12)
    dhat_rate = zeros(12)
    predicted_y_next = shmpc_output_from_state_si(x_abs)
    completed_steps = 0

    state_hist[:, 1] .= x_abs
    target_hist[:, 1] .= touchdown_reference_abs_si(base_cfg, 0.0)
    plane_hist[1] = modified_deck_upper_bound_abs_z_m(base_cfg, mod_cfg, 0.0, 1, max(N_app, 1), :approach) - mod_cfg.deck_tube_margin_m
    theta_cmd_hist[:, 1] .= theta_prev_deg
    u_pct_hist[:, 1] .= model.u_trim_pct
    solver_status[1] = "initial"
    solver_feasible[1] = true
    phase_hist[1] = "approach_init"
    z0_error_norm[1] = 0.0
    ancillary_norm_deg[1] = 0.0
    disturbance_norm[1] = 0.0
    disturbance_rate_norm[1] = 0.0
    input_tightening_hist_deg[1] = mod_cfg.input_tightening_deg
    deck_margin_buffer_hist_m[1] = mod_cfg.deck_tube_margin_m
    forecast_terminal_margin_hist[1] = Inf
    forecast_commit_allowed_hist[1] = true

    Ky_app = modified_ancillary_gain(mod_cfg)
    Kd_app = modified_disturbance_gain(mod_cfg)
    Ky_td = mod_cfg.touchdown_gain_scale .* Ky_app
    Kd_td = mod_cfg.touchdown_gain_scale .* Kd_app
    fdyn = (dx, x, u, t) -> vec(GenHel!(dx, x, u, t))

    for k in 1:N_total
        t_now = times[k]
        phase = k <= N_app ? :approach : :touchdown
        H = phase == :approach ? max(1, N_app - k + 1) : max(1, N_total - k + 1)
        problem = phase == :approach ? approach_problem : touchdown_problem
        cache = phase == :approach ? approach_cache : touchdown_cache
        Ky = phase == :approach ? Ky_app : Ky_td
        Kd = phase == :approach ? Kd_app : Kd_td

        y_now_abs = shmpc_output_from_state_si(x_abs)
        if k > 1
            residual = y_now_abs .- predicted_y_next
            modified_observer_update!(dhat_y, dhat_rate, residual, mod_cfg, dt)
        end
        dist_metric = modified_observer_metric(dhat_y)

        ref = SHMPCReference(
            y_ref=Matrix(float.(modified_stage_reference_abs_matrix(base_cfg, mod_cfg, y_now_abs, t_now, H; phase=phase))),
            u_ref=repeat(reshape(model.theta_trim_deg, :, 1), 1, H),
        )
        bounds = case_bounds(base_cfg, H, t_now)
        input_margin_eff, deck_margin_eff = modified_apply_tightening!(
            bounds,
            base_cfg,
            mod_cfg,
            H,
            t_now;
            phase=phase,
            disturbance_metric=dist_metric,
        )
        terminal_window = phase == :touchdown ? H : min(H, max(1, mod_cfg.terminal_funnel_steps))
        forecast_diag = apply_forecast_error_tightening!(
            bounds,
            mod_cfg.forecast_tube,
            nothing,
            k,
            H;
            problem=problem,
            Ky=Ky,
            terminal_steps=terminal_window,
            phase=phase,
        )
        if !forecast_diag.commit_allowed
            forecast_commit_denied_count += 1
        end
        result = forecast_diag.commit_allowed ?
            shmpc_modified_solve!(cache, [collect(float.(x_abs)); 1.0], theta_prev_deg, ref, bounds) :
            SHMPCModifiedSolveResult(
                feasible=false,
                termination_status="FORECAST_TERMINAL_EMPTY",
                primal_status="NO_COMMIT",
                raw_status="forecast tube denied commit",
                horizon_steps=H,
                block_count=cache.cfg.block_count,
                z0=[collect(float.(x_abs)); 1.0],
                u_sequence=repeat(reshape(copy(theta_prev_deg), :, 1), 1, H),
            )

        theta_nom_deg = result.feasible ? collect(float.(result.u_sequence[:, 1])) : copy(theta_prev_deg)
        y_nom0 = result.feasible ? problem.Cd * result.z0 : y_now_abs
        e_y = y_now_abs .- y_nom0
        correction = mod_cfg.enable_ancillary ? -(Ky * e_y) .- (Kd * dhat_y) : zeros(4)
        theta_cmd_deg = modified_clamp_actual_control(theta_nom_deg .+ correction, theta_prev_deg, base_cfg)
        u_pct = pct_from_theta(theta_cmd_deg, model.theta_to_pct, model.theta_bias_deg)

        solver_status[k] = result.termination_status
        solver_feasible[k] = result.feasible
        solver_obj[k] = result.objective_value
        solver_time_s[k] = result.solve_time_s
        solver_violation[k] = result.max_constraint_violation
        phase_hist[k] = string(phase)
        z0_error_norm[k] = norm(e_y)
        ancillary_norm_deg[k] = norm(correction)
        disturbance_norm[k] = dist_metric
        disturbance_rate_norm[k] = norm(dhat_rate .* dt ./ modified_observer_limits())
        input_tightening_hist_deg[k] = input_margin_eff
        deck_margin_buffer_hist_m[k] = deck_margin_eff + forecast_diag.first_deck_margin_m
        forecast_position_radius_hist_m[k] = forecast_diag.max_position_radius_m
        forecast_velocity_radius_hist_mps[k] = forecast_diag.max_velocity_radius_mps
        forecast_attitude_radius_hist_rad[k] = forecast_diag.max_attitude_radius_rad
        forecast_rate_radius_hist_radps[k] = forecast_diag.max_angular_rate_radius_radps
        forecast_input_tightening_hist_deg[k] = forecast_diag.max_input_tightening
        forecast_deck_margin_hist_m[k] = forecast_diag.max_deck_margin_m
        forecast_terminal_margin_hist[k] = forecast_diag.min_terminal_margin
        forecast_terminal_empty_hist[k] = forecast_diag.terminal_set_empty
        forecast_commit_allowed_hist[k] = forecast_diag.commit_allowed
        theta_cmd_hist[:, k] .= theta_cmd_deg
        u_pct_hist[:, k] .= u_pct
        target_hist[:, k] .= touchdown_reference_abs_si(base_cfg, t_now)
        plane_hist[k] = modified_deck_upper_bound_abs_z_m(base_cfg, mod_cfg, t_now, 1, H, phase) - deck_margin_eff - forecast_diag.first_deck_margin_m
        predicted_y_next = result.feasible ? result.y_sequence[:, 1] : y_now_abs

        local x_next
        local xdot_next
        try
            x_next, xdot_next = rk4(fdyn, _t -> u_pct, t_now, dt, xdot, x_abs, zeros(4))
        catch
            failed_reason = "integration_error"
            state_hist[:, k + 1] .= x_abs
            theta_cmd_hist[:, k + 1] .= theta_cmd_deg
            u_pct_hist[:, k + 1] .= u_pct
            phase_hist[k + 1] = string(phase)
            solver_status[k + 1] = "aborted_integration_error"
            completed_steps = k
            break
        end
        if any(!isfinite, x_next)
            failed_reason = "non_finite_state"
            state_hist[:, k + 1] .= x_abs
            theta_cmd_hist[:, k + 1] .= theta_cmd_deg
            u_pct_hist[:, k + 1] .= u_pct
            phase_hist[k + 1] = string(phase)
            solver_status[k + 1] = "aborted_non_finite"
            completed_steps = k
            break
        end

        x_abs .= x_next
        xdot .= xdot_next
        theta_prev_deg .= theta_cmd_deg
        last_result = result
        completed_steps = k

        state_hist[:, k + 1] .= x_abs
        target_hist[:, k + 1] .= touchdown_reference_abs_si(base_cfg, times[k + 1])
        plane_hist[k + 1] = modified_deck_upper_bound_abs_z_m(base_cfg, mod_cfg, times[k + 1], H, H, phase) - deck_margin_eff
        theta_cmd_hist[:, k + 1] .= theta_cmd_deg
        u_pct_hist[:, k + 1] .= u_pct
        solver_status[k + 1] = result.termination_status
        solver_feasible[k + 1] = result.feasible
        solver_obj[k + 1] = result.objective_value
        solver_time_s[k + 1] = result.solve_time_s
        solver_violation[k + 1] = result.max_constraint_violation
        phase_hist[k + 1] = string(phase)
        z0_error_norm[k + 1] = z0_error_norm[k]
        ancillary_norm_deg[k + 1] = ancillary_norm_deg[k]
        disturbance_norm[k + 1] = disturbance_norm[k]
        disturbance_rate_norm[k + 1] = disturbance_rate_norm[k]
        input_tightening_hist_deg[k + 1] = input_margin_eff
        deck_margin_buffer_hist_m[k + 1] = deck_margin_eff + forecast_diag.first_deck_margin_m
        forecast_position_radius_hist_m[k + 1] = forecast_position_radius_hist_m[k]
        forecast_velocity_radius_hist_mps[k + 1] = forecast_velocity_radius_hist_mps[k]
        forecast_attitude_radius_hist_rad[k + 1] = forecast_attitude_radius_hist_rad[k]
        forecast_rate_radius_hist_radps[k + 1] = forecast_rate_radius_hist_radps[k]
        forecast_input_tightening_hist_deg[k + 1] = forecast_input_tightening_hist_deg[k]
        forecast_deck_margin_hist_m[k + 1] = forecast_deck_margin_hist_m[k]
        forecast_terminal_margin_hist[k + 1] = forecast_terminal_margin_hist[k]
        forecast_terminal_empty_hist[k + 1] = forecast_terminal_empty_hist[k]
        forecast_commit_allowed_hist[k + 1] = forecast_commit_allowed_hist[k]
    end

    final_index = min(completed_steps + 1, length(times))
    approach_index = min(N_app + 1, final_index)
    final_output_abs = shmpc_output_from_state_si(state_hist[:, final_index])
    touchdown_target_abs = touchdown_reference_abs_si(base_cfg, times[final_index])
    term_err = terminal_error_map(final_output_abs, touchdown_target_abs)
    approach_output_abs = shmpc_output_from_state_si(state_hist[:, approach_index])
    approach_target_abs = touchdown_reference_abs_si(base_cfg, N_app * dt)
    approach_term_err = terminal_error_map(approach_output_abs, approach_target_abs)
    deck_margin = plane_hist .- [shmpc_output_from_state_si(state_hist[:, i])[6] for i in eachindex(times)]
    finite_margin = deck_margin[isfinite.(deck_margin)]
    approach_mask = startswith.(phase_hist, "approach")
    touchdown_mask = phase_hist .== "touchdown"
    finite_approach_margin = deck_margin[approach_mask .& isfinite.(deck_margin)]
    finite_touchdown_margin = deck_margin[touchdown_mask .& isfinite.(deck_margin)]
    feasible_steps = count(solver_feasible[2:(completed_steps + 1)])
    total_steps = max(completed_steps, 1)
    if completed_steps == N_total
        failed_reason = "completed"
    end

    return (
        cfg=base_cfg,
        modified_cfg=mod_cfg,
        model=model,
        time_s=times,
        state_hist=state_hist,
        target_hist=target_hist,
        deck_plane_upper_z_m=plane_hist,
        deck_margin_m=deck_margin,
        theta_cmd_hist=theta_cmd_hist,
        u_pct_hist=u_pct_hist,
        solver_status=solver_status,
        solver_feasible=solver_feasible,
        solver_obj=solver_obj,
        solver_time_s=solver_time_s,
        solver_violation=solver_violation,
        phase_hist=phase_hist,
        z0_error_norm=z0_error_norm,
        ancillary_norm_deg=ancillary_norm_deg,
        disturbance_norm=disturbance_norm,
        disturbance_rate_norm=disturbance_rate_norm,
        input_tightening_hist_deg=input_tightening_hist_deg,
        deck_margin_buffer_hist_m=deck_margin_buffer_hist_m,
        forecast_position_radius_hist_m=forecast_position_radius_hist_m,
        forecast_velocity_radius_hist_mps=forecast_velocity_radius_hist_mps,
        forecast_attitude_radius_hist_rad=forecast_attitude_radius_hist_rad,
        forecast_rate_radius_hist_radps=forecast_rate_radius_hist_radps,
        forecast_input_tightening_hist_deg=forecast_input_tightening_hist_deg,
        forecast_deck_margin_hist_m=forecast_deck_margin_hist_m,
        forecast_terminal_margin_hist=forecast_terminal_margin_hist,
        forecast_terminal_empty_hist=forecast_terminal_empty_hist,
        forecast_commit_allowed_hist=forecast_commit_allowed_hist,
        forecast_commit_denied_count=forecast_commit_denied_count,
        terminal_errors=term_err,
        approach_terminal_errors=approach_term_err,
        failed_reason=failed_reason,
        final_result=last_result,
        final_index=final_index,
        approach_index=approach_index,
        completed_steps=completed_steps,
        feasible_steps=feasible_steps,
        total_steps=total_steps,
        feasible_fraction=feasible_steps / total_steps,
        min_deck_margin_m=isempty(finite_margin) ? NaN : minimum(finite_margin),
        approach_min_deck_margin_m=isempty(finite_approach_margin) ? NaN : minimum(finite_approach_margin),
        touchdown_min_deck_margin_m=isempty(finite_touchdown_margin) ? NaN : minimum(finite_touchdown_margin),
    )
end

function write_modified_metadata(result)
    cfg = result.cfg
    mod_cfg = result.modified_cfg
    case_key = lowercase(cfg.case_name)
    path = joinpath(mod_cfg.output_dir, "case_$(case_key)_modified_metadata.txt")
    mkpath(dirname(path))
    finite_forecast_terminal = result.forecast_terminal_margin_hist[isfinite.(result.forecast_terminal_margin_hist)]
    min_forecast_terminal_margin = isempty(finite_forecast_terminal) ? Inf : minimum(finite_forecast_terminal)
    open(path, "w") do io
        println(io, "Modified robust SHMPC reproduction for Case $(cfg.case_name)")
        println(io, "source_paper = SHMPC_modified.md")
        println(io, "method_features = shrinking horizon, move blocking, z0 tube decision, disturbance-aware scalar tightening, optional contractive terminal funnel, structured residual observer, optional touchdown-stage SHMPC, ancillary feedback, optional forecast-error box tube")
        println(io, "dt_s = $(getfield(cfg, :dt_s))")
        println(io, "approach_horizon_steps = $(getfield(cfg, :horizon_steps))")
        println(io, "touchdown_steps = $(mod_cfg.touchdown_steps)")
        println(io, "block_count = $(mod_cfg.block_count)")
        println(io, "touchdown_block_count = $(mod_cfg.touchdown_block_count)")
        println(io, "input_tightening_deg = $(mod_cfg.input_tightening_deg)")
        println(io, "adaptive_input_tightening_deg = $(mod_cfg.adaptive_input_tightening_deg)")
        println(io, "deck_tube_margin_m = $(mod_cfg.deck_tube_margin_m)")
        println(io, "adaptive_deck_margin_m = $(mod_cfg.adaptive_deck_margin_m)")
        println(io, "approach_reference_margin_m = $(mod_cfg.approach_reference_margin_m)")
        println(io, "touchdown_reference_margin_m = $(mod_cfg.touchdown_reference_margin_m)")
        println(io, "z0_position_radius_m = $(mod_cfg.z0_position_radius_m)")
        println(io, "z0_velocity_radius_mps = $(mod_cfg.z0_velocity_radius_mps)")
        println(io, "enable_terminal_set = $(mod_cfg.enable_terminal_set)")
        println(io, "terminal_set_soft = $(mod_cfg.terminal_set_soft)")
        println(io, "terminal_funnel_steps = $(mod_cfg.terminal_funnel_steps)")
        println(io, "terminal_funnel_start_scale = $(mod_cfg.terminal_funnel_start_scale)")
        println(io, "enable_ancillary = $(mod_cfg.enable_ancillary)")
        println(io, "ancillary_gain_scale = $(mod_cfg.ancillary_gain_scale)")
        println(io, "touchdown_gain_scale = $(mod_cfg.touchdown_gain_scale)")
        println(io, "disturbance_gain_scale = $(mod_cfg.disturbance_gain_scale)")
        println(io, "observer_alpha = $(mod_cfg.observer_alpha)")
        println(io, "observer_beta = $(mod_cfg.observer_beta)")
        println(io, "experiment_ceti_seed = $(mod_cfg.ceti_seed)")
        println(io, "forecast_tube_enabled = $(mod_cfg.forecast_tube.enabled)")
        println(io, "forecast_tube_mode = $(mod_cfg.forecast_tube.mode)")
        println(io, "forecast_tube_source = $(mod_cfg.forecast_tube.source)")
        println(io, "forecast_confidence_scale = $(mod_cfg.forecast_tube.confidence_scale)")
        println(io, "forecast_position_bounds_m = $(forecast_triplet_from_static(mod_cfg.forecast_tube.static_bounds, :position_m))")
        println(io, "forecast_velocity_bounds_mps = $(forecast_triplet_from_static(mod_cfg.forecast_tube.static_bounds, :velocity_mps))")
        println(io, "forecast_attitude_bounds_rad = $(forecast_triplet_from_static(mod_cfg.forecast_tube.static_bounds, :attitude_rad))")
        println(io, "forecast_angular_rate_bounds_radps = $(forecast_triplet_from_static(mod_cfg.forecast_tube.static_bounds, :angular_rate_radps))")
        println(io, "forecast_growth_model = $(mod_cfg.forecast_tube.horizon_growth_model)")
        println(io, "forecast_growth_slope = $(forecast_growth_param(mod_cfg.forecast_tube.growth_params, :slope, 0.0))")
        println(io, "forecast_growth_sqrt_scale = $(forecast_growth_param(mod_cfg.forecast_tube.growth_params, :sqrt_scale, 0.0))")
        println(io, "forecast_abort_if_terminal_empty = $(mod_cfg.forecast_tube.abort_if_terminal_set_empty)")
        if cfg isa CDEConfig
            println(io, "enable_ceti = $(cfg.enable_ceti)")
            println(io, "ceti_sigma_w_ms = $(cfg.ceti_sigma_w_ms)")
            println(io, "prediction_speed_scale = $(cfg.prediction_speed_scale)")
            println(io, "deck_motion_scale = $(cfg.deck_motion_scale)")
        end
        println(io, "failed_reason = $(result.failed_reason)")
        println(io, "completed_steps = $(result.completed_steps)")
        println(io, "feasible_fraction = $(result.feasible_fraction)")
        println(io, "min_deck_margin_m = $(result.min_deck_margin_m)")
        println(io, "approach_min_deck_margin_m = $(result.approach_min_deck_margin_m)")
        println(io, "touchdown_min_deck_margin_m = $(result.touchdown_min_deck_margin_m)")
        println(io, "forecast_max_position_radius_m = $(maximum(result.forecast_position_radius_hist_m))")
        println(io, "forecast_max_velocity_radius_mps = $(maximum(result.forecast_velocity_radius_hist_mps))")
        println(io, "forecast_max_attitude_radius_rad = $(maximum(result.forecast_attitude_radius_hist_rad))")
        println(io, "forecast_max_rate_radius_radps = $(maximum(result.forecast_rate_radius_hist_radps))")
        println(io, "forecast_max_input_tightening_deg = $(maximum(result.forecast_input_tightening_hist_deg))")
        println(io, "forecast_max_deck_margin_m = $(maximum(result.forecast_deck_margin_hist_m))")
        println(io, "forecast_min_terminal_margin = $(min_forecast_terminal_margin)")
        println(io, "forecast_terminal_set_empty = $(any(result.forecast_terminal_empty_hist))")
        println(io, "forecast_commit_denied_count = $(result.forecast_commit_denied_count)")
        println(io, "approach_terminal_errors:")
        for key in ("U_mps", "V_mps", "W_mps", "X_m", "Y_m", "Z_m", "P_degps", "Q_degps", "R_degps", "phi_deg", "theta_deg", "psi_deg")
            println(io, "  $(key) = $(result.approach_terminal_errors[key])")
        end
        println(io, "final_terminal_errors:")
        for key in ("U_mps", "V_mps", "W_mps", "X_m", "Y_m", "Z_m", "P_degps", "Q_degps", "R_degps", "phi_deg", "theta_deg", "psi_deg")
            println(io, "  $(key) = $(result.terminal_errors[key])")
        end
        println(io, "assumption_1 = The exact midiARTIS model, RPI polytope and qpOASES setup from SHMPC_modified.md are unavailable; this is a structure-faithful redesign for the current GenHel bundle.")
        println(io, "assumption_2 = Polyhedral RPI erosion is redesigned as disturbance-aware scalar tightening driven by the structured residual observer.")
        println(io, "assumption_3 = The unavailable backward-reachable terminal set is redesigned as a contractive terminal funnel followed by an explicit short touchdown-stage SHMPC.")
        println(io, "assumption_4 = Forecast uncertainty is represented by an axis-aligned output-space box tube; this is an engineering outer approximation, not a full polyhedral RPI construction.")
    end
    return path
end

function main_modified(args::Vector{String})
    for mod_cfg in modified_cases_from_args(args)
        println("running_modified_case=$(mod_cfg.case_name) blocks=$(mod_cfg.block_count) touchdown_steps=$(mod_cfg.touchdown_steps)")
        result = run_modified_case(mod_cfg)
        csv_path = write_modified_case_csv(result)
        meta_path = write_modified_metadata(result)
        println("case=$(mod_cfg.case_name) csv=$(csv_path)")
        println("case=$(mod_cfg.case_name) metadata=$(meta_path)")
        println("case=$(mod_cfg.case_name) final_reason=$(result.failed_reason)")
        println("case=$(mod_cfg.case_name) feasible_fraction=$(result.feasible_fraction)")
        println("case=$(mod_cfg.case_name) min_deck_margin_m=$(result.min_deck_margin_m)")
        println("case=$(mod_cfg.case_name) forecast_commit_denied_count=$(result.forecast_commit_denied_count)")
        println("case=$(mod_cfg.case_name) terminal_X_m=$(result.terminal_errors["X_m"])")
        println("case=$(mod_cfg.case_name) terminal_Y_m=$(result.terminal_errors["Y_m"])")
        println("case=$(mod_cfg.case_name) terminal_Z_m=$(result.terminal_errors["Z_m"])")
    end
end

if lowercase(basename(PROGRAM_FILE)) == lowercase(basename(@__FILE__))
    main_modified(ARGS)
end
