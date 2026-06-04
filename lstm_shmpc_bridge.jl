if !haskey(ENV, "JULIA_PYTHONCALL_EXE")
    pyexe = Sys.which("python")
    if pyexe !== nothing
        ENV["JULIA_PYTHONCALL_EXE"] = pyexe
    end
end

using JSON
using LinearAlgebra
using PythonCall
using Statistics

const LSTM_SHMPC_DECK_INPUT_DIM = 18
const LSTM_SHMPC_RESIDUAL_INPUT_DIM = 34
const LSTM_SHMPC_DECK_TARGET_DIM = 10
const LSTM_SHMPC_RESIDUAL_TARGET_DIM = 6

Base.@kwdef mutable struct LSTMSHMPCPredictorConfig
    enabled::Bool = true
    mode::String = "baseline_bridge"
    package_root::String = @__DIR__
    checkpoint_path::String = joinpath(@__DIR__, "outputs", "lstm_shmpc_predictor", "default", "best_model.pt")
    history_steps::Int = 40
    predictor_horizon_steps::Int = 20
    mc_samples::Int = 8
    python_device::String = "cpu"
    reference_blend::Float64 = 0.35
    temporal_smoothing_alpha::Float64 = 0.25
    residual_reference_gain::Float64 = 0.15
    residual_terminal_gain::Float64 = 0.25
    adaptive_deck_margin_gain::Float64 = 0.05
    deck_terminal_std_threshold::Float64 = 0.20
    residual_terminal_std_threshold::Float64 = 0.45
    recent_residual_rms_threshold::Float64 = 1.00
    baseline_preview_delay_steps::Int = 2
    baseline_preview_horizon_steps::Int = 10
    baseline_preview_noise_scale::Float64 = 0.35
    baseline_preview_seed::Int = 11
    baseline_preview_heave_bias_m::Float64 = 0.03
    baseline_preview_pitch_bias_rad::Float64 = 0.0025
    baseline_preview_roll_bias_rad::Float64 = -0.0035
end

Base.@kwdef mutable struct LSTMSHMPCBridgeRuntime
    cfg::LSTMSHMPCPredictorConfig
    py_bridge::Any = nothing
    deck_history::Matrix{Float64} = zeros(0, LSTM_SHMPC_DECK_INPUT_DIM)
    residual_history::Matrix{Float64} = zeros(0, LSTM_SHMPC_RESIDUAL_INPUT_DIM)
    recent_residual_norms::Vector{Float64} = Float64[]
    initialized::Bool = false
    checkpoint_loaded::Bool = false
    fallback_count::Int = 0
    deck_fallback_count::Int = 0
    residual_fallback_count::Int = 0
    last_gate_reason::String = "init"
    last_deck_terminal_std::Float64 = NaN
    last_residual_terminal_std::Float64 = NaN
    last_recent_residual_rms::Float64 = NaN
end

function lstm_shmpc_default_predictor_config(; kwargs...)
    return LSTMSHMPCPredictorConfig(; kwargs...)
end

function lstm_shmpc_load_predictor_config(path::AbstractString; kwargs...)
    cfg = lstm_shmpc_default_predictor_config()
    if !isempty(path) && isfile(path)
        raw = JSON.parsefile(path)
        for (key, value) in raw
            if key == "enabled"
                cfg.enabled = Bool(value)
            elseif key == "mode"
                cfg.mode = String(value)
            elseif key == "package_root"
                cfg.package_root = isabspath(String(value)) ? String(value) : normpath(joinpath(@__DIR__, String(value)))
            elseif key == "checkpoint_path"
                cfg.checkpoint_path = isabspath(String(value)) ? String(value) : normpath(joinpath(@__DIR__, String(value)))
            elseif key == "history_steps"
                cfg.history_steps = Int(value)
            elseif key == "predictor_horizon_steps"
                cfg.predictor_horizon_steps = Int(value)
            elseif key == "mc_samples"
                cfg.mc_samples = Int(value)
            elseif key == "python_device"
                cfg.python_device = String(value)
            elseif key == "reference_blend"
                cfg.reference_blend = float(value)
            elseif key == "temporal_smoothing_alpha"
                cfg.temporal_smoothing_alpha = float(value)
            elseif key == "residual_reference_gain"
                cfg.residual_reference_gain = float(value)
            elseif key == "residual_terminal_gain"
                cfg.residual_terminal_gain = float(value)
            elseif key == "adaptive_deck_margin_gain"
                cfg.adaptive_deck_margin_gain = float(value)
            elseif key == "deck_terminal_std_threshold"
                cfg.deck_terminal_std_threshold = float(value)
            elseif key == "residual_terminal_std_threshold"
                cfg.residual_terminal_std_threshold = float(value)
            elseif key == "recent_residual_rms_threshold"
                cfg.recent_residual_rms_threshold = float(value)
            elseif key == "baseline_preview_delay_steps"
                cfg.baseline_preview_delay_steps = Int(value)
            elseif key == "baseline_preview_horizon_steps"
                cfg.baseline_preview_horizon_steps = Int(value)
            elseif key == "baseline_preview_noise_scale"
                cfg.baseline_preview_noise_scale = float(value)
            elseif key == "baseline_preview_seed"
                cfg.baseline_preview_seed = Int(value)
            elseif key == "baseline_preview_heave_bias_m"
                cfg.baseline_preview_heave_bias_m = float(value)
            elseif key == "baseline_preview_pitch_bias_rad"
                cfg.baseline_preview_pitch_bias_rad = float(value)
            elseif key == "baseline_preview_roll_bias_rad"
                cfg.baseline_preview_roll_bias_rad = float(value)
            end
        end
    end
    for (key, value) in kwargs
        if key == :enabled
            cfg.enabled = Bool(value)
        elseif key == :mode
            cfg.mode = String(value)
        elseif key == :checkpoint_path
            cfg.checkpoint_path = String(value)
        elseif key == :history_steps
            cfg.history_steps = Int(value)
        elseif key == :predictor_horizon_steps
            cfg.predictor_horizon_steps = Int(value)
        elseif key == :mc_samples
            cfg.mc_samples = Int(value)
        elseif key == :reference_blend
            cfg.reference_blend = float(value)
        elseif key == :temporal_smoothing_alpha
            cfg.temporal_smoothing_alpha = float(value)
        elseif key == :residual_reference_gain
            cfg.residual_reference_gain = float(value)
        elseif key == :residual_terminal_gain
            cfg.residual_terminal_gain = float(value)
        elseif key == :adaptive_deck_margin_gain
            cfg.adaptive_deck_margin_gain = float(value)
        elseif key == :deck_terminal_std_threshold
            cfg.deck_terminal_std_threshold = float(value)
        elseif key == :residual_terminal_std_threshold
            cfg.residual_terminal_std_threshold = float(value)
        elseif key == :recent_residual_rms_threshold
            cfg.recent_residual_rms_threshold = float(value)
        elseif key == :baseline_preview_delay_steps
            cfg.baseline_preview_delay_steps = Int(value)
        elseif key == :baseline_preview_horizon_steps
            cfg.baseline_preview_horizon_steps = Int(value)
        elseif key == :baseline_preview_noise_scale
            cfg.baseline_preview_noise_scale = float(value)
        elseif key == :baseline_preview_seed
            cfg.baseline_preview_seed = Int(value)
        elseif key == :baseline_preview_heave_bias_m
            cfg.baseline_preview_heave_bias_m = float(value)
        elseif key == :baseline_preview_pitch_bias_rad
            cfg.baseline_preview_pitch_bias_rad = float(value)
        elseif key == :baseline_preview_roll_bias_rad
            cfg.baseline_preview_roll_bias_rad = float(value)
        end
    end
    return cfg
end

function lstm_shmpc_initialize_bridge(cfg::LSTMSHMPCPredictorConfig)
    rt = LSTMSHMPCBridgeRuntime(cfg=cfg)
    rt.initialized = true
    if !cfg.enabled || cfg.mode == "baseline_bridge" || cfg.mode == "baseline_shmpc"
        rt.last_gate_reason = "predictor_disabled"
        return rt
    end
    if !isfile(cfg.checkpoint_path)
        rt.last_gate_reason = "checkpoint_missing"
        return rt
    end

    sys = pyimport("sys")
    root_dir = normpath(cfg.package_root)
    if !(root_dir in pyconvert(Vector{String}, sys.path))
        sys.path.insert(0, root_dir)
    end
    infer = pyimport("predictor.deck_lstm.infer")
    rt.py_bridge = infer.DeckResidualPredictorBridge(cfg.checkpoint_path, device=cfg.python_device)
    rt.checkpoint_loaded = true
    rt.last_gate_reason = "bridge_ready"
    return rt
end

function lstm_shmpc_reset!(rt::LSTMSHMPCBridgeRuntime)
    rt.deck_history = zeros(0, LSTM_SHMPC_DECK_INPUT_DIM)
    rt.residual_history = zeros(0, LSTM_SHMPC_RESIDUAL_INPUT_DIM)
    empty!(rt.recent_residual_norms)
    rt.fallback_count = 0
    rt.deck_fallback_count = 0
    rt.residual_fallback_count = 0
    rt.last_gate_reason = "reset"
    rt.last_deck_terminal_std = NaN
    rt.last_residual_terminal_std = NaN
    rt.last_recent_residual_rms = NaN
    return rt
end

function lstm_shmpc_case_context(cfg::CaseABConfig)
    approach = lowercase(cfg.case_name) == "a" ? (1.0, 0.0, 0.0) : (0.0, 1.0, 0.0)
    return [
        cfg.target_vx_ms,
        1.0,
        cfg.constrained ? 1.0 : 0.0,
        0.0,
        0.0,
        approach[1],
        approach[2],
        approach[3],
    ]
end

function lstm_shmpc_case_context(cfg::CDEConfig)
    return [
        cfg.target_vx_ms,
        cfg.deck_motion_scale,
        cfg.constrained ? 1.0 : 0.0,
        cfg.enable_ceti ? 1.0 : 0.0,
        cfg.ceti_sigma_w_ms,
        0.0,
        0.0,
        1.0,
    ]
end

@inline function lstm_shmpc_ship_state(cfg::CaseABConfig, t::Real)
    return ShipDeckMotion.ship_motion_state(t)
end

@inline function lstm_shmpc_ship_state(cfg::CDEConfig, t::Real)
    return scaled_ship_motion_state(cfg.deck_motion_scale, t)
end

function lstm_shmpc_deck_vector(ship)
    return [
        ship.h_s_m,
        ship.theta_s_rad,
        ship.phi_s_rad,
        ship.h_p_m,
        ship.y_p_m,
        ship.h_s_dot_mps,
        ship.theta_s_dot_radps,
        ship.phi_s_dot_radps,
        ship.h_p_dot_mps,
        ship.y_p_dot_mps,
    ]
end

function lstm_shmpc_append_observation!(
    rt::LSTMSHMPCBridgeRuntime,
    cfg,
    t_now::Real,
    y_now_abs::AbstractVector{<:Real},
    theta_cmd_deg::AbstractVector{<:Real},
)
    ship = lstm_shmpc_ship_state(cfg, t_now)
    deck = lstm_shmpc_deck_vector(ship)
    target = target_output_abs_si(cfg, t_now)
    residual = collect(float.(y_now_abs[1:6] .- target[1:6]))
    context = lstm_shmpc_case_context(cfg)
    deck_input = vcat(deck, context)
    residual_input = vcat(deck, collect(float.(y_now_abs[1:6])), residual, collect(float.(theta_cmd_deg)), context)

    rt.deck_history = vcat(rt.deck_history, reshape(deck_input, 1, :))
    rt.residual_history = vcat(rt.residual_history, reshape(residual_input, 1, :))
    push!(rt.recent_residual_norms, norm(residual))
    keep = max(rt.cfg.history_steps, 8)
    if size(rt.deck_history, 1) > keep
        rt.deck_history = rt.deck_history[(end - keep + 1):end, :]
    end
    if size(rt.residual_history, 1) > keep
        rt.residual_history = rt.residual_history[(end - keep + 1):end, :]
    end
    if length(rt.recent_residual_norms) > keep
        deleteat!(rt.recent_residual_norms, 1:(length(rt.recent_residual_norms) - keep))
    end
    return rt
end

function lstm_shmpc_recent_residual_rms(rt::LSTMSHMPCBridgeRuntime)
    if isempty(rt.recent_residual_norms)
        return NaN
    end
    vals = rt.recent_residual_norms[max(1, end - min(length(rt.recent_residual_norms), rt.cfg.history_steps) + 1):end]
    return sqrt(mean(abs2, vals))
end

function lstm_shmpc_predict_preview(rt::LSTMSHMPCBridgeRuntime, horizon_steps::Integer)
    H = Int(horizon_steps)
    recent_rms = lstm_shmpc_recent_residual_rms(rt)
    rt.last_recent_residual_rms = recent_rms

    if !rt.cfg.enabled || rt.cfg.mode == "baseline_bridge" || rt.cfg.mode == "baseline_shmpc"
        rt.last_gate_reason = "predictor_disabled"
        return nothing
    end
    if !rt.checkpoint_loaded || rt.py_bridge === nothing
        rt.last_gate_reason = "checkpoint_missing"
        rt.fallback_count += 1
        return nothing
    end
    if size(rt.deck_history, 1) < rt.cfg.history_steps || size(rt.residual_history, 1) < rt.cfg.history_steps
        rt.last_gate_reason = "history_short"
        rt.fallback_count += 1
        return nothing
    end

    deck_window = rt.deck_history[(end - rt.cfg.history_steps + 1):end, :]
    residual_window = rt.residual_history[(end - rt.cfg.history_steps + 1):end, :]
    py_result = rt.py_bridge.predict(deck_window, residual_window, mc_samples=rt.cfg.mc_samples)
    deck_mean = pyconvert(Matrix{Float64}, py_result["deck_mean"])
    deck_std = pyconvert(Matrix{Float64}, py_result["deck_std"])
    residual_mean = pyconvert(Matrix{Float64}, py_result["residual_mean"])
    residual_std = pyconvert(Matrix{Float64}, py_result["residual_std"])
    if any(!isfinite, deck_mean) || any(!isfinite, deck_std) || any(!isfinite, residual_mean) || any(!isfinite, residual_std)
        rt.last_gate_reason = "non_finite_preview"
        rt.fallback_count += 1
        return nothing
    end

    Hp = min(H, size(deck_mean, 1), rt.cfg.predictor_horizon_steps)
    deck_terminal_std = maximum(deck_std[min(Hp, size(deck_std, 1)), :])
    residual_terminal_std = maximum(residual_std[min(Hp, size(residual_std, 1)), :])
    rt.last_deck_terminal_std = deck_terminal_std
    rt.last_residual_terminal_std = residual_terminal_std

    deck_enabled = deck_terminal_std <= rt.cfg.deck_terminal_std_threshold
    residual_enabled = rt.cfg.mode == "lstm_shmpc_v1v2" &&
                       residual_terminal_std <= rt.cfg.residual_terminal_std_threshold &&
                       (isnan(recent_rms) || recent_rms <= rt.cfg.recent_residual_rms_threshold)

    if !deck_enabled
        rt.deck_fallback_count += 1
    end
    if rt.cfg.mode == "lstm_shmpc_v1v2" && !residual_enabled
        rt.residual_fallback_count += 1
    end
    if !deck_enabled || (rt.cfg.mode == "lstm_shmpc_v1v2" && !residual_enabled)
        rt.fallback_count += 1
    end

    rt.last_gate_reason = deck_enabled ? (residual_enabled ? "predictor_active" : "residual_fallback") : "deck_fallback"
    return (
        horizon_steps=Hp,
        deck_mean=deck_mean[1:Hp, :],
        deck_std=deck_std[1:Hp, :],
        residual_mean=residual_mean[1:Hp, :],
        residual_std=residual_std[1:Hp, :],
        deck_enabled=deck_enabled,
        residual_enabled=residual_enabled,
        deck_terminal_std=deck_terminal_std,
        residual_terminal_std=residual_terminal_std,
        recent_residual_rms=recent_rms,
        gate_reason=rt.last_gate_reason,
    )
end

function lstm_shmpc_temporal_smooth(seq::AbstractMatrix{<:Real}, alpha::Real)
    smoothed = Matrix(float.(seq))
    if size(smoothed, 2) <= 1
        return smoothed
    end
    a = clamp(float(alpha), 0.0, 1.0)
    for k in 2:size(smoothed, 2)
        smoothed[:, k] .= a .* smoothed[:, k] .+ (1.0 - a) .* smoothed[:, k - 1]
    end
    return smoothed
end

@inline function lstm_shmpc_exact_bridge_mode(rt::LSTMSHMPCBridgeRuntime)
    return rt.cfg.mode == "baseline_bridge" || rt.cfg.mode == "baseline_shmpc"
end

function lstm_shmpc_noise_wave(seed::Int, idx::Int, t::Real)
    phase = float(seed + 17 * idx)
    w1 = 0.37 + 0.06 * mod(seed + idx, 5)
    w2 = 0.21 + 0.05 * mod(seed + 2 * idx, 7)
    return 0.6 * sin(w1 * float(t) + 0.13 * phase) + 0.4 * cos(w2 * float(t) + 0.19 * phase)
end

function lstm_shmpc_degraded_ship_state(cfg, rt::LSTMSHMPCBridgeRuntime, t_query::Real)
    dt = getfield(cfg, :dt_s)
    source_t = max(0.0, float(t_query) - rt.cfg.baseline_preview_delay_steps * dt)
    ship = lstm_shmpc_ship_state(cfg, source_t)
    noise_scale = rt.cfg.baseline_preview_noise_scale
    seed = rt.cfg.baseline_preview_seed

    h_s = ship.h_s_m +
          rt.cfg.baseline_preview_heave_bias_m +
          0.05 * noise_scale * lstm_shmpc_noise_wave(seed, 1, t_query)
    h_s_dot = ship.h_s_dot_mps +
              0.03 * noise_scale * lstm_shmpc_noise_wave(seed, 2, t_query)

    theta_s = ship.theta_s_rad +
              rt.cfg.baseline_preview_pitch_bias_rad +
              0.002 * noise_scale * lstm_shmpc_noise_wave(seed, 3, t_query)
    theta_s_dot = ship.theta_s_dot_radps +
                  0.0012 * noise_scale * lstm_shmpc_noise_wave(seed, 4, t_query)

    phi_s = ship.phi_s_rad +
            rt.cfg.baseline_preview_roll_bias_rad +
            0.003 * noise_scale * lstm_shmpc_noise_wave(seed, 5, t_query)
    phi_s_dot = ship.phi_s_dot_radps +
                0.0015 * noise_scale * lstm_shmpc_noise_wave(seed, 6, t_query)

    sphi = sin(phi_s)
    cphi = cos(phi_s)
    h_p = 57.11 * sin(theta_s) + 13.2 * sphi^2 + h_s
    h_p_dot = 57.11 * cos(theta_s) * theta_s_dot + 26.4 * sphi * cphi * phi_s_dot + h_s_dot
    y_p = 6.6 * sin(phi_s)
    y_p_dot = 6.6 * cos(phi_s) * phi_s_dot

    return [
        h_s,
        theta_s,
        phi_s,
        h_p,
        y_p,
        h_s_dot,
        theta_s_dot,
        phi_s_dot,
        h_p_dot,
        y_p_dot,
    ]
end

function lstm_shmpc_baseline_deck_sequence(cfg, t_now::Real, horizon_steps::Integer, rt::LSTMSHMPCBridgeRuntime)
    H = Int(horizon_steps)
    H <= 0 && return zeros(0, LSTM_SHMPC_DECK_TARGET_DIM)
    Hp = clamp(rt.cfg.baseline_preview_horizon_steps, 1, H)
    seq = zeros(H, LSTM_SHMPC_DECK_TARGET_DIM)
    for k in 1:Hp
        seq[k, :] .= lstm_shmpc_degraded_ship_state(cfg, rt, float(t_now) + k * getfield(cfg, :dt_s))
    end
    hold_state = copy(seq[Hp, :])
    hold_state[6:10] .= 0.0
    for k in (Hp + 1):H
        seq[k, :] .= hold_state
    end
    return seq
end

function lstm_shmpc_stage_reference_from_terminal(
    y_now_abs::AbstractVector{<:Real},
    y_terminal_abs::AbstractVector{<:Real},
    horizon_steps::Integer,
)
    H = Int(horizon_steps)
    y_ref = repeat(reshape(collect(float.(y_terminal_abs)), :, 1), 1, H)
    y_now = collect(float.(y_now_abs))
    for k in 1:H
        alpha = clamp(float(k) / float(max(H, 1)), 0.0, 1.0)
        y_ref[6, k] = (1.0 - alpha) * y_now[6] + alpha * y_terminal_abs[6]
        y_ref[12, k] = (1.0 - alpha) * y_now[12] + alpha * y_terminal_abs[12]
    end
    return y_ref
end

function lstm_shmpc_predicted_target_output_abs(cfg, t_query::Real, deck_state::AbstractVector{<:Real})
    t = float(t_query)
    h_s, theta_s, phi_s, h_p, y_p, h_s_dot, theta_s_dot, phi_s_dot, h_p_dot, y_p_dot = collect(float.(deck_state))
    phi = phi_s
    theta = theta_s
    psi = 0.0
    x_target_m = getfield(cfg, :target_vx_ms) * (t - getfield(cfg, :horizon_steps) * getfield(cfg, :dt_s))
    v_ned = [getfield(cfg, :target_vx_ms), y_p_dot, -h_p_dot]
    v_body = shmpc_body_vel_from_inertial(v_ned, phi, theta, psi)
    pqr = shmpc_body_rates_from_euler_rates(phi, theta, phi_s_dot, theta_s_dot, 0.0)
    return [
        v_body[1], v_body[2], v_body[3],
        x_target_m, y_p, -h_p,
        pqr[1], pqr[2], pqr[3],
        phi, theta, psi,
    ]
end

function lstm_shmpc_predicted_touchdown_reference_abs(cfg, t_query::Real, deck_state::AbstractVector{<:Real})
    y = lstm_shmpc_predicted_target_output_abs(cfg, t_query, deck_state)
    y[6] -= getfield(cfg, :touchdown_plane_offset_m)
    return y
end

function lstm_shmpc_reference_and_bounds(
    cfg,
    y_now_abs::AbstractVector{<:Real},
    theta_trim_deg::AbstractVector{<:Real},
    t_now::Real,
    horizon_steps::Integer,
    rt::LSTMSHMPCBridgeRuntime,
)
    H = Int(horizon_steps)
    preview = lstm_shmpc_predict_preview(rt, H)

    if lstm_shmpc_exact_bridge_mode(rt)
        y_ref = Matrix(float.(stage_reference_abs_matrix(cfg, y_now_abs, t_now, H)))
        bounds = case_bounds(cfg, H, t_now)
        info = (
            deck_used=false,
            residual_used=false,
            fallback_used=preview === nothing,
            gate_reason=preview === nothing ? rt.last_gate_reason : preview.gate_reason,
            deck_terminal_std=rt.last_deck_terminal_std,
            residual_terminal_std=rt.last_residual_terminal_std,
            recent_residual_rms=rt.last_recent_residual_rms,
            adaptive_margin_extra_m=0.0,
            preview_horizon_steps=preview === nothing ? 0 : preview.horizon_steps,
        )
        return SHMPCReference(
            y_ref=y_ref,
            u_ref=repeat(reshape(collect(float.(theta_trim_deg)), :, 1), 1, H),
        ), bounds, info
    end

    deck_seq = lstm_shmpc_baseline_deck_sequence(cfg, t_now, H, rt)
    deck_used = false
    residual_used = false
    gate_reason = preview === nothing ? rt.last_gate_reason : preview.gate_reason

    if preview !== nothing && preview.horizon_steps > 0 && preview.deck_enabled
        Hp = min(H, preview.horizon_steps)
        deck_seq[1:Hp, :] .= preview.deck_mean[1:Hp, :]
        deck_used = true
        if Hp > rt.cfg.baseline_preview_horizon_steps && Hp < H
            hold_state = copy(deck_seq[Hp, :])
            hold_state[6:10] .= 0.0
            for k in (Hp + 1):H
                deck_seq[k, :] .= hold_state
            end
        end
    else
        rt.deck_fallback_count += 0
    end

    target_seq = zeros(12, H)
    for k in 1:H
        t_future = t_now + k * getfield(cfg, :dt_s)
        target_seq[:, k] .= lstm_shmpc_predicted_touchdown_reference_abs(cfg, t_future, deck_seq[k, :])
    end

    y_ref = lstm_shmpc_stage_reference_from_terminal(y_now_abs, target_seq[:, end], H)
    blend = clamp(rt.cfg.reference_blend, 0.0, 1.0)
    if blend > 0.0
        for k in 1:H
            y_ref[:, k] .= (1.0 - blend) .* y_ref[:, k] .+ blend .* target_seq[:, k]
        end
    end

    bounds = case_bounds(cfg, H, t_now)
    max_extra_margin = 0.0
    if preview !== nothing && preview.residual_enabled
        residual_used = true
        Hr = min(H, preview.horizon_steps)
        y_ref[1:6, 1:Hr] .-= rt.cfg.residual_reference_gain .* transpose(preview.residual_mean[1:Hr, 1:6])
        if H <= preview.horizon_steps
            y_ref[1:6, H] .-= rt.cfg.residual_terminal_gain .* preview.residual_mean[H, 1:6]
        end
    end
    y_ref = lstm_shmpc_temporal_smooth(y_ref, rt.cfg.temporal_smoothing_alpha)

    if isfinite(bounds.y_max[6, 1])
        for k in 1:H
            raw_upper = target_seq[6, k] - clearance_schedule_m(cfg, k, H)
            extra_margin = residual_used && preview !== nothing && k <= preview.horizon_steps ?
                rt.cfg.adaptive_deck_margin_gain * (abs(preview.residual_mean[k, 6]) + preview.residual_std[k, 6]) :
                0.0
            bounds.y_max[6, k] = min(bounds.y_max[6, k], raw_upper - extra_margin)
            max_extra_margin = max(max_extra_margin, extra_margin)
        end
    end

    info = (
        deck_used=deck_used,
        residual_used=residual_used,
        fallback_used=!deck_used,
        gate_reason=gate_reason,
        deck_terminal_std=rt.last_deck_terminal_std,
        residual_terminal_std=rt.last_residual_terminal_std,
        recent_residual_rms=rt.last_recent_residual_rms,
        adaptive_margin_extra_m=max_extra_margin,
        preview_horizon_steps=deck_used && preview !== nothing ? preview.horizon_steps : rt.cfg.baseline_preview_horizon_steps,
    )

    ref = SHMPCReference(
        y_ref=y_ref,
        u_ref=repeat(reshape(collect(float.(theta_trim_deg)), :, 1), 1, H),
    )
    return ref, bounds, info
end
