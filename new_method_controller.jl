using LinearAlgebra

const NEW_METHOD_FEATURE_DIM = 13

Base.@kwdef mutable struct NewMethodVariantConfig
    name::String = "full"
    enable_ispa::Bool = true
    enable_cdo::Bool = true
    improved_cdo::Bool = true
    enable_predictor_feedback::Bool = true
    enable_actor_critic::Bool = true
    enable_saturation_smoothing::Bool = true
    enable_velocity_constraints::Bool = true
end

Base.@kwdef mutable struct NewMethodConfig
    variant_name::String = "full"
    safe_ref_alpha::Float64 = 0.72
    approach_safe_z_margin_m::Float64 = 0.10
    touchdown_safe_z_margin_m::Float64 = 0.045
    safe_y_halfwidth_m::Float64 = 5.0
    deck_guard_margin_m::Float64 = 0.95
    deck_guard_gain_deg_per_m::Float64 = 1.45
    velocity_abs_limits_mps::Vector{Float64} = [18.0, 5.5, 3.5]
    rate_abs_limit_radps::Float64 = 18.0 * D2R
    attitude_abs_limit_rad::Float64 = 13.0 * D2R
    tracking_gain_scale::Float64 = 2.0
    touchdown_gain_scale::Float64 = 1.18
    disturbance_gain_scale::Float64 = 0.50
    actor_limit_deg::Float64 = 0.30
    actor_lr::Float64 = 0.020
    critic_lr::Float64 = 0.016
    nn_leakage::Float64 = 0.030
    nn_weight_limit::Float64 = 1.25
    critic_weight_limit::Float64 = 8.0
    cdo_lead_alpha::Float64 = 0.28
    cdo_follow_beta::Float64 = 0.16
    cdo_error_gain::Float64 = 0.20
    predictor_ref_gain::Float64 = 0.55
    predictor_feedback_gain::Float64 = 0.42
    feature_scale::Vector{Float64} = [
        4.0, 2.5, 2.0,
        3.0, 3.0, 1.2,
        0.35, 0.35, 0.35,
        8.0 * D2R, 8.0 * D2R, 10.0 * D2R,
    ]
end

mutable struct NewMethodState
    cfg::NewMethodConfig
    variant::NewMethodVariantConfig
    initialized::Bool
    last_safe_ref::Vector{Float64}
    predicted_y::Vector{Float64}
    lead_dhat::Vector{Float64}
    follow_dhat::Vector{Float64}
    dhat_y::Vector{Float64}
    actor_weights::Matrix{Float64}
    critic_weights::Vector{Float64}
    step_count::Int
    saturation_count::Int
    smooth_saturation_count::Int
    hard_clamp_count::Int
    compute_time_sum_s::Float64
    command_rate_sum_degps::Float64
    command_rate_max_degps::Float64
end

function new_method_variant_config(name::AbstractString)
    key = lowercase(strip(name))
    if key == "full"
        return NewMethodVariantConfig(name="full")
    elseif key == "no_ispa"
        return NewMethodVariantConfig(name="no_ispa", enable_ispa=false)
    elseif key == "no_cdo"
        return NewMethodVariantConfig(name="no_cdo", enable_cdo=false)
    elseif key == "basic_do"
        return NewMethodVariantConfig(
            name="basic_do",
            enable_cdo=true,
            improved_cdo=false,
            enable_predictor_feedback=false,
        )
    elseif key == "no_predictor_in_cdo"
        return NewMethodVariantConfig(
            name="no_predictor_in_cdo",
            enable_cdo=true,
            improved_cdo=true,
            enable_predictor_feedback=false,
        )
    elseif key == "no_actor_critic"
        return NewMethodVariantConfig(name="no_actor_critic", enable_actor_critic=false)
    elseif key == "no_saturation_smoothing"
        return NewMethodVariantConfig(name="no_saturation_smoothing", enable_saturation_smoothing=false)
    elseif key == "no_velocity_constraints"
        return NewMethodVariantConfig(name="no_velocity_constraints", enable_velocity_constraints=false)
    else
        error("Unknown new-method variant $(name)")
    end
end

function new_method_initialize_state(cfg::NewMethodConfig, variant::NewMethodVariantConfig)
    return NewMethodState(
        cfg,
        variant,
        false,
        zeros(12),
        zeros(12),
        zeros(12),
        zeros(12),
        zeros(12),
        zeros(4, NEW_METHOD_FEATURE_DIM),
        zeros(NEW_METHOD_FEATURE_DIM),
        0,
        0,
        0,
        0,
        0.0,
        0.0,
        0.0,
    )
end

function new_method_observer_limits()
    return [
        3.0, 3.0, 3.0,
        6.0, 6.0, 4.0,
        25.0 * D2R, 25.0 * D2R, 25.0 * D2R,
        10.0 * D2R, 10.0 * D2R, 15.0 * D2R,
    ]
end

new_method_wrap_angle(x::Real) = atan(sin(float(x)), cos(float(x)))

function new_method_tracking_error(y_now::AbstractVector{<:Real}, y_ref::AbstractVector{<:Real})
    e = collect(float.(y_now)) .- collect(float.(y_ref))
    e[12] = new_method_wrap_angle(e[12])
    return e
end

function new_method_features(e_y::AbstractVector{<:Real}, cfg::NewMethodConfig)
    e = collect(float.(e_y))
    feat = zeros(Float64, NEW_METHOD_FEATURE_DIM)
    for i in 1:12
        scale = max(cfg.feature_scale[i], 1.0e-6)
        feat[i] = clamp(e[i] / scale, -3.0, 3.0)
    end
    feat[13] = 1.0
    return feat
end

function new_method_stage_reference(ref)
    if hasproperty(ref, :y_ref) && size(ref.y_ref, 2) >= 1
        return collect(float.(ref.y_ref[:, 1]))
    end
    return zeros(12)
end

function new_method_apply_bounds!(y_safe::Vector{Float64}, bounds)
    if hasproperty(bounds, :y_min) && size(bounds.y_min, 2) >= 1
        for i in 1:min(length(y_safe), size(bounds.y_min, 1))
            lo = bounds.y_min[i, 1]
            hi = bounds.y_max[i, 1]
            if isfinite(lo)
                y_safe[i] = max(y_safe[i], float(lo))
            end
            if isfinite(hi)
                y_safe[i] = min(y_safe[i], float(hi))
            end
        end
    end
    return y_safe
end

function new_method_safe_reference!(
    state::NewMethodState,
    y_now::AbstractVector{<:Real},
    raw_ref::AbstractVector{<:Real},
    bounds,
    base_cfg,
    mod_cfg,
    t_now::Real,
    dt::Real,
    phase::Symbol,
)
    cfg = state.cfg
    variant = state.variant
    y_safe = collect(float.(raw_ref))
    if variant.enable_ispa
        new_method_apply_bounds!(y_safe, bounds)
        z_margin = phase == :touchdown ? cfg.touchdown_safe_z_margin_m : cfg.approach_safe_z_margin_m
        if hasproperty(bounds, :y_max) && size(bounds.y_max, 2) >= 1 && isfinite(bounds.y_max[6, 1])
            y_safe[6] = min(y_safe[6], float(bounds.y_max[6, 1]) - z_margin)
        end
        y_safe[5] = clamp(y_safe[5], y_now[5] - cfg.safe_y_halfwidth_m, y_now[5] + cfg.safe_y_halfwidth_m)
        if variant.enable_velocity_constraints
            for i in 1:3
                y_safe[i] = clamp(y_safe[i], -cfg.velocity_abs_limits_mps[i], cfg.velocity_abs_limits_mps[i])
            end
        end
        for i in 7:9
            y_safe[i] = clamp(y_safe[i], -cfg.rate_abs_limit_radps, cfg.rate_abs_limit_radps)
        end
        for i in 10:12
            y_safe[i] = clamp(y_safe[i], -cfg.attitude_abs_limit_rad, cfg.attitude_abs_limit_rad)
        end
    end

    if !state.initialized
        state.last_safe_ref .= y_safe
        state.predicted_y .= collect(float.(y_now))
        state.initialized = true
        return y_safe
    end
    alpha = variant.enable_ispa ? clamp(cfg.safe_ref_alpha, 0.0, 1.0) : 1.0
    y_blend = (1.0 - alpha) .* state.last_safe_ref .+ alpha .* y_safe
    y_blend[12] = new_method_wrap_angle(y_blend[12])
    state.last_safe_ref .= y_blend
    return y_blend
end

function new_method_tracking_gain(cfg::NewMethodConfig, phase::Symbol)
    scale = cfg.tracking_gain_scale * (phase == :touchdown ? cfg.touchdown_gain_scale : 1.0)
    K = zeros(Float64, 4, 12)
    K[1, 2] = 0.12 * scale
    K[1, 5] = 0.035 * scale
    K[1, 10] = 1.00 * scale
    K[2, 1] = -0.12 * scale
    K[2, 4] = -0.035 * scale
    K[2, 11] = -1.00 * scale
    K[3, 3] = -0.72 * scale
    K[3, 6] = -1.05 * scale
    K[4, 9] = 0.18 * scale
    K[4, 12] = 0.52 * scale
    return K
end

function new_method_update_cdo!(state::NewMethodState, y_now::AbstractVector{<:Real}, safe_ref::AbstractVector{<:Real}, e_y::AbstractVector{<:Real}, dt::Real)
    cfg = state.cfg
    variant = state.variant
    if !variant.enable_cdo
        state.dhat_y .= 0.0
        state.lead_dhat .= 0.0
        state.follow_dhat .= 0.0
        state.predicted_y .= collect(float.(y_now))
        return zeros(12), zeros(12), 0.0
    end

    y = collect(float.(y_now))
    prediction_error = y .- state.predicted_y
    limits = new_method_observer_limits()
    lead_target = prediction_error .+ cfg.cdo_error_gain .* collect(float.(e_y))
    if variant.enable_predictor_feedback
        lead_target .+= cfg.predictor_feedback_gain .* prediction_error
    end
    lead_target .= clamp.(lead_target, -limits, limits)
    state.lead_dhat .= (1.0 - cfg.cdo_lead_alpha) .* state.lead_dhat .+ cfg.cdo_lead_alpha .* lead_target
    if variant.improved_cdo
        state.follow_dhat .= (1.0 - cfg.cdo_follow_beta) .* state.follow_dhat .+ cfg.cdo_follow_beta .* state.lead_dhat
        state.dhat_y .= state.follow_dhat
    else
        state.follow_dhat .= state.lead_dhat
        state.dhat_y .= state.lead_dhat
    end
    state.dhat_y .= clamp.(state.dhat_y, -limits, limits)

    predictor_step = cfg.predictor_ref_gain .* (collect(float.(safe_ref)) .- y)
    if variant.enable_predictor_feedback
        predictor_step .+= cfg.predictor_feedback_gain .* prediction_error
    end
    state.predicted_y .= y .+ float(dt) .* predictor_step
    return copy(state.dhat_y), prediction_error, norm(prediction_error ./ limits)
end

function new_method_update_actor_critic!(state::NewMethodState, features::AbstractVector{<:Real}, e_y::AbstractVector{<:Real}, tracking_corr_deg::AbstractVector{<:Real}, dt::Real)
    cfg = state.cfg
    variant = state.variant
    if !variant.enable_actor_critic
        return zeros(4), 0.0, 0.0
    end
    phi = collect(float.(features))
    actor_raw = state.actor_weights * phi
    actor_corr = clamp.(actor_raw, -cfg.actor_limit_deg, cfg.actor_limit_deg)
    critic_phi = phi .^ 2
    critic_value = dot(state.critic_weights, critic_phi)
    e = collect(float.(e_y))
    stage_cost = dot(e[1:6], e[1:6]) + 0.15 * dot(e[7:12], e[7:12])
    td_error = stage_cost - critic_value
    target_corr = clamp.(collect(float.(tracking_corr_deg)), -cfg.actor_limit_deg, cfg.actor_limit_deg)
    state.actor_weights .+= float(dt) .* (
        cfg.actor_lr .* ((target_corr .- actor_raw) * transpose(phi)) .-
        cfg.nn_leakage .* state.actor_weights
    )
    state.critic_weights .+= float(dt) .* (
        cfg.critic_lr .* td_error .* critic_phi .-
        cfg.nn_leakage .* state.critic_weights
    )
    state.actor_weights .= clamp.(state.actor_weights, -cfg.nn_weight_limit, cfg.nn_weight_limit)
    state.critic_weights .= clamp.(state.critic_weights, -cfg.critic_weight_limit, cfg.critic_weight_limit)
    return actor_corr, critic_value, td_error
end

function new_method_smooth_saturate(theta_raw::AbstractVector{<:Real}, theta_prev::AbstractVector{<:Real}, base_cfg, cfg::NewMethodConfig, enable_smoothing::Bool)
    raw = collect(float.(theta_raw))
    prev = collect(float.(theta_prev))
    limit = collect(float.(getfield(base_cfg, :input_limits_deg)))
    du_step = (2.0 .* limit) .* (getfield(base_cfg, :dt_s) / max(getfield(base_cfg, :input_full_range_time_s), 1.0e-6))
    if enable_smoothing
        soft_abs = similar(raw)
        soft_rate = similar(raw)
        for i in eachindex(raw)
            eps_abs = max(0.0010 * limit[i], 1.0e-4)
            eps_rate = max(0.0020 * du_step[i], 1.0e-4)
            soft_abs[i] = new_method_smooth_clip(raw[i], -limit[i], limit[i], eps_abs)
            soft_rate[i] = new_method_smooth_clip(soft_abs[i], prev[i] - du_step[i], prev[i] + du_step[i], eps_rate)
        end
        hard = clamp.(soft_rate, -limit, limit)
        hard = clamp.(hard, prev .- du_step, prev .+ du_step)
        return soft_rate, hard
    end
    hard = clamp.(raw, -limit, limit)
    hard = clamp.(hard, prev .- du_step, prev .+ du_step)
    return raw, hard
end

function new_method_softplus(x::Real)
    z = float(x)
    if z > 40.0
        return z
    elseif z < -40.0
        return exp(z)
    end
    return log1p(exp(z))
end

function new_method_smooth_clip(x::Real, lo::Real, hi::Real, eps::Real)
    e = max(float(eps), 1.0e-9)
    return float(lo) + e * new_method_softplus((float(x) - float(lo)) / e) -
           e * new_method_softplus((float(x) - float(hi)) / e)
end

function new_method_command!(
    controller_state::NewMethodState,
    x_abs,
    theta_prev_deg,
    ref,
    bounds,
    base_cfg,
    mod_cfg,
    model,
    t_now,
    dt,
    phase;
    nominal_theta_deg=nothing,
    nominal_y0=nothing,
)
    state = controller_state
    cfg = state.cfg
    variant = state.variant
    t_start = time()

    y_now = shmpc_output_from_state_si(x_abs)
    raw_ref = new_method_stage_reference(ref)
    safe_ref = new_method_safe_reference!(state, y_now, raw_ref, bounds, base_cfg, mod_cfg, t_now, dt, phase)
    e_y = new_method_tracking_error(y_now, safe_ref)
    e_control = nominal_y0 === nothing ? e_y : new_method_tracking_error(y_now, nominal_y0)

    K = new_method_tracking_gain(cfg, phase)
    tracking_corr = -(K * e_control)
    dhat_y, prediction_error, prediction_error_norm = new_method_update_cdo!(state, y_now, safe_ref, e_y, dt)
    disturbance_corr = variant.enable_cdo ? -(cfg.disturbance_gain_scale .* (K * dhat_y)) : zeros(4)
    features = new_method_features(e_y, cfg)
    actor_corr, critic_value, td_error = new_method_update_actor_critic!(state, features, e_y, tracking_corr, dt)
    if variant.enable_ispa && hasproperty(bounds, :y_max) && size(bounds.y_max, 2) >= 1 && isfinite(bounds.y_max[6, 1])
        deck_clearance_m = float(bounds.y_max[6, 1]) - y_now[6]
        guard_need = max(0.0, cfg.deck_guard_margin_m - deck_clearance_m)
        if guard_need > 0.0
            requested_collective_corr = tracking_corr[3] + disturbance_corr[3] + actor_corr[3]
            guarded_collective_corr = max(requested_collective_corr, cfg.deck_guard_gain_deg_per_m * guard_need)
            tracking_corr[3] += guarded_collective_corr - requested_collective_corr
        end
    end

    theta_base = nominal_theta_deg === nothing ? collect(float.(model.theta_trim_deg)) : collect(float.(nominal_theta_deg))
    theta_raw = theta_base .+ tracking_corr .+ disturbance_corr .+ actor_corr
    theta_smooth, theta_cmd = new_method_smooth_saturate(
        theta_raw,
        theta_prev_deg,
        base_cfg,
        cfg,
        variant.enable_saturation_smoothing,
    )

    command_rate_degps = norm((theta_cmd .- collect(float.(theta_prev_deg))) ./ max(float(dt), 1.0e-6))
    soft_active = norm(theta_raw .- theta_smooth) > 1.0e-7
    hard_active = norm(theta_smooth .- theta_cmd) > 1.0e-7
    sat_active = norm(theta_raw .- theta_cmd) > 1.0e-7

    state.step_count += 1
    state.saturation_count += sat_active ? 1 : 0
    state.smooth_saturation_count += soft_active ? 1 : 0
    state.hard_clamp_count += hard_active ? 1 : 0
    compute_time_s = time() - t_start
    state.compute_time_sum_s += compute_time_s
    state.command_rate_sum_degps += command_rate_degps
    state.command_rate_max_degps = max(state.command_rate_max_degps, command_rate_degps)

    diag = (
        raw_ref=raw_ref,
        safe_ref=safe_ref,
        e_y=e_y,
        theta_base_deg=theta_base,
        theta_raw_deg=theta_raw,
        theta_smooth_deg=theta_smooth,
        tracking_corr_deg=tracking_corr,
        disturbance_corr_deg=disturbance_corr,
        actor_corr_deg=actor_corr,
        critic_value=critic_value,
        td_error=td_error,
        disturbance_norm=norm(dhat_y ./ new_method_observer_limits()),
        prediction_error_norm=prediction_error_norm,
        actor_norm_deg=norm(actor_corr),
        safe_ref_adjustment_norm=norm(safe_ref .- raw_ref),
        command_rate_degps=command_rate_degps,
        soft_saturation_active=soft_active,
        hard_clamp_active=hard_active,
        input_saturation_active=sat_active,
        input_saturation_ratio=state.saturation_count / max(state.step_count, 1),
        compute_time_s=compute_time_s,
    )
    return theta_cmd, diag
end
