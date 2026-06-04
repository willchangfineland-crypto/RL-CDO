using LinearAlgebra
using Printf

const PAPER_Y_TO_X12 = [1, 2, 3, 10, 11, 12, 4, 5, 6, 7, 8, 9]
const PAPER_POS_IDXS_Y = 4:6
const PAPER_VEL_IDXS_Y = 1:3
const PAPER_ATT_IDXS_Y = 10:12
const PAPER_RATE_IDXS_Y = 7:9

Base.@kwdef mutable struct PaperRLCDOVariant
    name::String = "full"
    enable_ispa::Bool = true
    enable_cdo::Bool = true
    basic_cdo::Bool = false
    enable_actor_critic::Bool = true
    enable_saturation_smoothing::Bool = true
end

Base.@kwdef mutable struct PaperRLCDOConfig
    variant_name::String = "full"
    ispa_eta::Float64 = 2.2
    ispa_predict_steps::Float64 = 3.0
    ispa_margin_scale::Float64 = 0.30
    ispa_min_margin::Float64 = 0.050
    filter_pos_tau::Vector{Float64} = [0.35, 0.35, 0.28]
    filter_att_tau::Vector{Float64} = [0.20, 0.20, 0.25]
    k1_pos::Vector{Float64} = [0.58, 0.56, 0.95]
    k2_pos::Vector{Float64} = [1.55, 1.45, 2.15]
    k1_att::Vector{Float64} = [5.0, 5.2, 3.2]
    k2_att::Vector{Float64} = [2.4, 2.5, 1.6]
    cdo_predictor_gain_pos::Vector{Float64} = [4.2, 4.2, 5.0]
    cdo_predictor_gain_att::Vector{Float64} = [5.5, 5.5, 4.2]
    cdo_lead_gain::Float64 = 0.40
    cdo_follow_gain::Float64 = 0.22
    cdo_prediction_feedback_gain::Float64 = -0.35
    cdo_disturbance_limit_pos::Float64 = 2.6
    cdo_disturbance_limit_att::Float64 = 3.2
    sat_smooth_k::Float64 = 0.9
    rbf_width::Float64 = 1.15
    actor_lr::Float64 = 0.012
    critic_lr::Float64 = 0.018
    nn_leakage::Float64 = 0.040
    actor_limit_pos::Float64 = 0.45
    actor_limit_att::Float64 = 0.55
    weight_limit::Float64 = 2.5
    theta_blend::Float64 = 0.42
    theta_rate_scale::Float64 = 1.0
    dynamic_inversion_damping::Float64 = 1.8
    theta_trust_deg::Vector{Float64} = [4.0, 4.0, 7.0, 6.0]
    vertical_collective_z_gain::Float64 = 0.55
    vertical_collective_w_gain::Float64 = 0.12
    terminal_homing_window_s::Float64 = 1.75
    terminal_homing_pos_gain::Float64 = 1.35
    terminal_homing_vel_limit_mps::Float64 = 3.5
    terminal_att_homing_gain::Float64 = 1.00
    deck_guard_margin_m::Float64 = 0.85
    deck_guard_lookahead_s::Float64 = 0.65
    deck_guard_collective_gain::Float64 = 3.4
    deck_guard_sink_gain::Float64 = 0.75
    deck_guard_accel_gain::Float64 = 1.20
    deck_guard_sink_accel_gain::Float64 = 0.55
    deck_guard_accel_limit_mps2::Float64 = 3.0
    terminal_deck_guard_m::Float64 = 0.18
    deck_guard_ref_z_gain::Float64 = 0.70
    enable_scheduled_linearization::Bool = true
    schedule_speed_offsets_mps::Vector{Float64} = [-1.25, 0.0, 1.25]
    schedule_roll_offsets_deg::Vector{Float64} = [0.0]
    schedule_pitch_offsets_deg::Vector{Float64} = [-3.0, 0.0, 3.0]
end

mutable struct PaperISPAState
    raw_hist::Matrix{Float64}
    safe_hist::Matrix{Float64}
    initialized::Bool
end

mutable struct PaperLoopState
    predictor::Vector{Float64}
    lead::Vector{Float64}
    follow::Vector{Float64}
    dhat::Vector{Float64}
    filter_1::Vector{Float64}
    filter_2::Vector{Float64}
    actor_weights::Matrix{Float64}
    critic_weights::Vector{Float64}
end

mutable struct PaperRLCDOState
    cfg::PaperRLCDOConfig
    variant::PaperRLCDOVariant
    ispa::PaperISPAState
    pos_loop::PaperLoopState
    att_loop::PaperLoopState
    rbf_centers::Matrix{Float64}
    step_count::Int
    sat_count::Int
    hard_count::Int
    compute_time_sum_s::Float64
    max_command_rate_degps::Float64
    sum_command_rate_degps::Float64
end

Base.@kwdef mutable struct PaperRLCDOSchedulePoint
    x_trim::Vector{Float64}
    u_trim_pct::Vector{Float64}
    theta_trim_deg::Vector{Float64}
    trim_xdot::Vector{Float64}
    A_pct::Matrix{Float64}
    B_pct::Matrix{Float64}
    B_theta::Matrix{Float64}
    trim_speed_ftps::Float64
    trim_phi_rad::Float64
    trim_theta_rad::Float64
end

Base.@kwdef mutable struct PaperRLCDOLinearModel
    x_trim::Vector{Float64}
    u_trim_pct::Vector{Float64}
    theta_trim_deg::Vector{Float64}
    trim_xdot::Vector{Float64}
    A_pct::Matrix{Float64}
    B_pct::Matrix{Float64}
    B_theta::Matrix{Float64}
    C_y::Matrix{Float64}
    theta_to_pct::Matrix{Float64}
    theta_bias_deg::Vector{Float64}
    trim_speed_ftps::Float64
    trim_speed_kts::Float64
    g_pos::Matrix{Float64}
    g_att::Matrix{Float64}
    g_joint::Matrix{Float64}
    g_joint_pinv::Matrix{Float64}
    schedule_points::Vector{PaperRLCDOSchedulePoint} = PaperRLCDOSchedulePoint[]
end

function paper_variant_config(name::AbstractString)
    key = lowercase(strip(name))
    if key == "full"
        return PaperRLCDOVariant(name="full")
    elseif key == "no_ispa"
        return PaperRLCDOVariant(name="no_ispa", enable_ispa=false)
    elseif key == "no_cdo"
        return PaperRLCDOVariant(name="no_cdo", enable_cdo=false)
    elseif key in ("basic_cdo", "basic_do")
        return PaperRLCDOVariant(name="basic_cdo", enable_cdo=true, basic_cdo=true)
    elseif key == "no_actor_critic"
        return PaperRLCDOVariant(name="no_actor_critic", enable_actor_critic=false)
    elseif key == "no_saturation_smoothing"
        return PaperRLCDOVariant(name="no_saturation_smoothing", enable_saturation_smoothing=false)
    else
        error("Unknown paper RL-CDO variant $(name)")
    end
end

function paper_make_loop_state(dim::Int, nbasis::Int)
    return PaperLoopState(
        zeros(dim),
        zeros(dim),
        zeros(dim),
        zeros(dim),
        zeros(dim),
        zeros(dim),
        zeros(dim, nbasis),
        zeros(nbasis),
    )
end

function paper_rbf_centers()
    axis_vals = [-1.25, -0.55, 0.55, 1.25]
    centers = zeros(Float64, 6, 1 + 6 * length(axis_vals) + 8)
    c = 1
    centers[:, c] .= 0.0
    c += 1
    for i in 1:6, v in axis_vals
        centers[i, c] = v
        c += 1
    end
    for s1 in (-0.9, 0.9), s2 in (-0.9, 0.9)
        centers[1, c] = s1
        centers[4, c] = s2
        c += 1
        centers[3, c] = s1
        centers[6, c] = s2
        c += 1
    end
    return centers
end

function paper_initialize_state(cfg::PaperRLCDOConfig, variant::PaperRLCDOVariant)
    centers = paper_rbf_centers()
    nbasis = size(centers, 2)
    return PaperRLCDOState(
        cfg,
        variant,
        PaperISPAState(zeros(12, 3), zeros(12, 3), false),
        paper_make_loop_state(3, nbasis),
        paper_make_loop_state(3, nbasis),
        centers,
        0,
        0,
        0,
        0.0,
        0.0,
        0.0,
    )
end

function paper_linearize_point(
    target_vx_ft::Real,
    theta_to_pct::AbstractMatrix{<:Real},
    theta_bias_deg::AbstractVector{<:Real},
    trim_cache_tag::AbstractString,
    linearization_cache_tag::AbstractString;
    phi_offset_rad::Real=0.0,
    theta_offset_rad::Real=0.0,
)
    x_trim, u_trim_pct, trim_xdot = shmpc_load_or_trim(target_vx_ft; cache_tag=trim_cache_tag)
    x_lin = collect(float.(x_trim))
    x_lin[7] += float(phi_offset_rad)
    x_lin[8] += float(theta_offset_rad)
    vtrim_kts_str = @sprintf("%.2f", float(target_vx_ft) / 1.688)
    phi_tag = @sprintf("%+.2f", float(phi_offset_rad) * R2D)
    theta_tag = @sprintf("%+.2f", float(theta_offset_rad) * R2D)
    phi_tag = replace(replace(phi_tag, "+" => "p"), "-" => "m", "." => "p")
    theta_tag = replace(replace(theta_tag, "+" => "p"), "-" => "m", "." => "p")
    ab_path = joinpath(@__DIR__, "A_B_$(vtrim_kts_str)kts_phi$(phi_tag)_theta$(theta_tag)$(linearization_cache_tag)_paper_sched.jld")
    local A_pct
    local B_pct
    if isfile(ab_path) && filesize(ab_path) > 0
        data = load(ab_path)
        A_pct = Matrix{Float64}(data["A"])
        B_pct = Matrix{Float64}(data["B"])
    else
        lin_out = linearize(GenHel!, x_lin, u_trim_pct, trim_xdot, 0.0)
        A_pct = Matrix{Float64}(lin_out[4])
        B_pct = Matrix{Float64}(lin_out[5])
        save(ab_path, "A", A_pct, "B", B_pct)
    end
    theta_to_pct_m = Matrix(float.(theta_to_pct))
    B_theta = B_pct * theta_to_pct_m
    theta_trim_deg = theta_from_pct(u_trim_pct, inv(theta_to_pct_m), theta_bias_deg)
    return PaperRLCDOSchedulePoint(
        x_trim=x_lin,
        u_trim_pct=collect(float.(u_trim_pct)),
        theta_trim_deg=collect(float.(theta_trim_deg)),
        trim_xdot=collect(float.(trim_xdot)),
        A_pct=A_pct,
        B_pct=B_pct,
        B_theta=B_theta,
        trim_speed_ftps=float(target_vx_ft),
        trim_phi_rad=x_lin[7],
        trim_theta_rad=x_lin[8],
    )
end

function paper_build_linear_model(base_cfg, model, cfg::PaperRLCDOConfig)
    target_vx_ft = getfield(base_cfg, :target_vx_ms) * CASEAB_M2FT
    if base_cfg isa CDEConfig
        target_vx_ft *= getfield(base_cfg, :prediction_speed_scale)
    end
    trim_cache_tag = getfield(base_cfg, :trim_cache_tag)
    linearization_cache_tag = getfield(base_cfg, :linearization_cache_tag)
    nominal = paper_linearize_point(
        target_vx_ft,
        model.theta_to_pct,
        model.theta_bias_deg,
        trim_cache_tag,
        linearization_cache_tag,
    )
    x_trim = nominal.x_trim
    u_trim_pct = nominal.u_trim_pct
    trim_xdot = nominal.trim_xdot
    A_pct = nominal.A_pct
    B_pct = nominal.B_pct
    B_theta = nominal.B_theta
    theta_to_pct = Matrix(float.(model.theta_to_pct))
    C_y = shmpc_output_matrix_si(length(x_trim))
    g_joint = B_theta[1:6, :]
    schedule_points = PaperRLCDOSchedulePoint[nominal]
    if cfg.enable_scheduled_linearization
        for dv_mps in cfg.schedule_speed_offsets_mps
            vx_ft = target_vx_ft + dv_mps * CASEAB_M2FT
            abs(vx_ft) < 0.01 * 1.688 && (vx_ft = sign(vx_ft == 0.0 ? target_vx_ft : vx_ft) * 0.01 * 1.688)
            for dphi_deg in cfg.schedule_roll_offsets_deg, dtheta_deg in cfg.schedule_pitch_offsets_deg
                if abs(dv_mps) < 1.0e-9 && abs(dphi_deg) < 1.0e-9 && abs(dtheta_deg) < 1.0e-9
                    continue
                end
                push!(
                    schedule_points,
                    paper_linearize_point(
                        vx_ft,
                        model.theta_to_pct,
                        model.theta_bias_deg,
                        trim_cache_tag,
                        linearization_cache_tag;
                        phi_offset_rad=dphi_deg * D2R,
                        theta_offset_rad=dtheta_deg * D2R,
                    ),
                )
            end
        end
    end
    return PaperRLCDOLinearModel(
        x_trim=collect(float.(x_trim)),
        u_trim_pct=collect(float.(u_trim_pct)),
        theta_trim_deg=collect(float.(nominal.theta_trim_deg)),
        trim_xdot=collect(float.(trim_xdot)),
        A_pct=A_pct,
        B_pct=B_pct,
        B_theta=B_theta,
        C_y=C_y,
        theta_to_pct=theta_to_pct,
        theta_bias_deg=collect(float.(model.theta_bias_deg)),
        trim_speed_ftps=float(target_vx_ft),
        trim_speed_kts=float(target_vx_ft) / 1.688,
        g_pos=B_theta[1:3, :],
        g_att=B_theta[4:6, :],
        g_joint=g_joint,
        g_joint_pinv=pinv(g_joint),
        schedule_points=schedule_points,
    )
end

function paper_select_linear_point(lin::PaperRLCDOLinearModel, x_abs::AbstractVector{<:Real})
    isempty(lin.schedule_points) && return nothing
    x = collect(float.(x_abs))
    vx = x[1]
    phi = x[7]
    theta = x[8]
    best = lin.schedule_points[1]
    best_score = Inf
    for point in lin.schedule_points
        dv = (vx - point.trim_speed_ftps) / max(abs(lin.trim_speed_ftps), 1.0)
        dphi = (phi - point.trim_phi_rad) / (6.0 * D2R)
        dtheta = (theta - point.trim_theta_rad) / (6.0 * D2R)
        score = dv^2 + dphi^2 + dtheta^2
        if score < best_score
            best = point
            best_score = score
        end
    end
    return best
end

paper_wrap_angle(x::Real) = atan(sin(float(x)), cos(float(x)))
paper_smoothstep01(x::Real) = (z = clamp(float(x), 0.0, 1.0); z * z * (3.0 - 2.0 * z))

function paper_rotation_body_to_inertial(phi::Real, theta::Real, psi::Real)
    cphi = cos(float(phi))
    sphi = sin(float(phi))
    ctheta = cos(float(theta))
    stheta = sin(float(theta))
    cpsi = cos(float(psi))
    spsi = sin(float(psi))
    return [
        ctheta * cpsi  sphi * stheta * cpsi - cphi * spsi  cphi * stheta * cpsi + sphi * spsi;
        ctheta * spsi  sphi * stheta * spsi + cphi * cpsi  cphi * stheta * spsi - sphi * cpsi;
        -stheta        sphi * ctheta                         cphi * ctheta
    ]
end

function paper_body_to_inertial_velocity(v_body::AbstractVector{<:Real}, att::AbstractVector{<:Real})
    return vec(paper_rotation_body_to_inertial(att[1], att[2], att[3]) * collect(float.(v_body)))
end

function paper_inertial_to_body_velocity(v_inertial::AbstractVector{<:Real}, att::AbstractVector{<:Real})
    return vec(transpose(paper_rotation_body_to_inertial(att[1], att[2], att[3])) * collect(float.(v_inertial)))
end

function paper_clamp_norm(v::AbstractVector{<:Real}, limit::Real)
    vv = collect(float.(v))
    n = norm(vv)
    if n > max(float(limit), 1.0e-9)
        return vv .* (float(limit) / n)
    end
    return vv
end

function paper_y_to_x12_internal(y::AbstractVector{<:Real})
    yy = collect(float.(y))
    return [
        yy[1] * CASEAB_M2FT,
        yy[2] * CASEAB_M2FT,
        yy[3] * CASEAB_M2FT,
        yy[7],
        yy[8],
        yy[9],
        yy[10],
        yy[11],
        yy[12],
        yy[4] * CASEAB_M2FT,
        yy[5] * CASEAB_M2FT,
        yy[6] * CASEAB_M2FT,
    ]
end

function paper_y_error(y_now::AbstractVector{<:Real}, y_ref::AbstractVector{<:Real})
    e = collect(float.(y_now)) .- collect(float.(y_ref))
    e[12] = paper_wrap_angle(e[12])
    return e
end

function paper_bounds_at(bounds, k::Int)
    lo = fill(-Inf, 12)
    hi = fill(Inf, 12)
    if hasproperty(bounds, :y_min)
        kk = clamp(k, 1, size(bounds.y_min, 2))
        lo .= bounds.y_min[:, kk]
        hi .= bounds.y_max[:, kk]
    end
    return lo, hi
end

function paper_default_full_state_bounds!(lo::Vector{Float64}, hi::Vector{Float64}, base_cfg)
    vel = [22.0, 8.0, 5.0]
    rate = [35.0, 35.0, 35.0] .* D2R
    att = [20.0, 20.0, 25.0] .* D2R
    for i in 1:3
        lo[i] = max(lo[i], -vel[i])
        hi[i] = min(hi[i], vel[i])
    end
    for i in 7:9
        j = i - 6
        lo[i] = max(lo[i], -rate[j])
        hi[i] = min(hi[i], rate[j])
    end
    for i in 10:12
        j = i - 9
        lo[i] = max(lo[i], -att[j])
        hi[i] = min(hi[i], att[j])
    end
    return lo, hi
end

function paper_three_point_derivatives(hist::Matrix{Float64}, dt::Real)
    h0 = hist[:, 1]
    h1 = hist[:, 2]
    h2 = hist[:, 3]
    d1 = (3.0 .* h0 .- 4.0 .* h1 .+ h2) ./ max(2.0 * float(dt), 1.0e-6)
    d2 = (h0 .- 2.0 .* h1 .+ h2) ./ max(float(dt)^2, 1.0e-9)
    return d1, d2
end

function paper_shift_history!(hist::Matrix{Float64}, value::AbstractVector{<:Real})
    hist[:, 3] .= hist[:, 2]
    hist[:, 2] .= hist[:, 1]
    hist[:, 1] .= collect(float.(value))
    return hist
end

function paper_ispa!(
    state::PaperRLCDOState,
    raw_ref::AbstractVector{<:Real},
    y_now::AbstractVector{<:Real},
    bounds,
    base_cfg,
    t_now::Real,
    dt::Real,
)
    cfg = state.cfg
    variant = state.variant
    ispa = state.ispa
    raw = collect(float.(raw_ref))
    if !ispa.initialized
        for j in 1:3
            ispa.raw_hist[:, j] .= raw
            ispa.safe_hist[:, j] .= raw
        end
        ispa.initialized = true
    end
    paper_shift_history!(ispa.raw_hist, raw)
    raw_dot, raw_ddot = paper_three_point_derivatives(ispa.raw_hist, dt)
    tau = cfg.ispa_predict_steps * float(dt)
    pred = raw .+ tau .* raw_dot .+ 0.5 * tau^2 .* raw_ddot

    lo, hi = paper_bounds_at(bounds, 1)
    paper_default_full_state_bounds!(lo, hi, base_cfg)
    safe = copy(raw)
    cases = fill(0, 12)
    margins = zeros(12)
    if variant.enable_ispa
        for i in 1:12
            if !isfinite(lo[i]) && !isfinite(hi[i])
                continue
            end
            span = isfinite(lo[i]) && isfinite(hi[i]) ? max(hi[i] - lo[i], 1.0e-6) : 1.0
            margin = max(cfg.ispa_min_margin, cfg.ispa_margin_scale * span / max(cfg.ispa_eta, 1.0e-6))
            margins[i] = margin
            upper = isfinite(hi[i]) ? hi[i] - margin : Inf
            lower = isfinite(lo[i]) ? lo[i] + margin : -Inf
            if pred[i] > upper
                safe[i] = upper
                cases[i] = 1
            elseif pred[i] < lower
                safe[i] = lower
                cases[i] = 2
            else
                safe[i] = raw[i]
                cases[i] = 3
            end
            safe[i] = clamp(safe[i], lower, upper)
        end
    end
    paper_shift_history!(ispa.safe_hist, safe)
    safe_dot, safe_ddot = paper_three_point_derivatives(ispa.safe_hist, dt)
    return safe, safe_dot, safe_ddot, pred, cases, margins
end

function paper_erf_approx(x::Real)
    z = float(x)
    s = z < 0 ? -1.0 : 1.0
    a = abs(z)
    t = 1.0 / (1.0 + 0.3275911 * a)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-a * a)
    return s * y
end

function paper_asymmetric_smooth_sat(v::Real, lo::Real, hi::Real, k::Real)
    l = float(lo)
    h = float(hi)
    if !(isfinite(l) && isfinite(h)) || h <= l
        return float(v), 1.0
    end
    mid = 0.5 * (h + l)
    half = 0.5 * (h - l)
    z = float(k) * (float(v) - mid) / max(half, 1.0e-6)
    u = mid + half * paper_erf_approx(z)
    du = 2.0 * float(k) / sqrt(pi) * exp(-z * z)
    return u, du
end

function paper_apply_saturation(v_raw::AbstractVector{<:Real}, theta_prev::AbstractVector{<:Real}, base_cfg, cfg::PaperRLCDOConfig, variant::PaperRLCDOVariant, dt::Real)
    raw = collect(float.(v_raw))
    prev = collect(float.(theta_prev))
    limit = collect(float.(getfield(base_cfg, :input_limits_deg)))
    du_step = cfg.theta_rate_scale .* (2.0 .* limit) .* (float(dt) / max(getfield(base_cfg, :input_full_range_time_s), 1.0e-6))
    smooth = similar(raw)
    derivative = similar(raw)
    delta = similar(raw)
    bound_active = false
    for i in eachindex(raw)
        lo = max(-limit[i], prev[i] - du_step[i])
        hi = min(limit[i], prev[i] + du_step[i])
        if variant.enable_saturation_smoothing
            smooth[i], derivative[i] = paper_asymmetric_smooth_sat(raw[i], lo, hi, cfg.sat_smooth_k)
        else
            smooth[i] = raw[i]
            derivative[i] = 1.0
        end
        hard_sat = clamp(raw[i], lo, hi)
        delta[i] = smooth[i] - hard_sat
        bound_active |= abs(raw[i] - hard_sat) > 1.0e-7
    end
    hard = clamp.(smooth, -limit, limit)
    hard = clamp.(hard, prev .- du_step, prev .+ du_step)
    return smooth, hard, delta, derivative, bound_active
end

function paper_damped_solve(G::AbstractMatrix{<:Real}, rhs::AbstractVector{<:Real}, damping::Real)
    GG = Matrix(float.(G))
    b = collect(float.(rhs))
    lam2 = max(float(damping), 0.0)^2
    return (transpose(GG) * GG + lam2 * Matrix{Float64}(I, size(GG, 2), size(GG, 2))) \ (transpose(GG) * b)
end

function paper_rbf(state::PaperRLCDOState, z::AbstractVector{<:Real})
    zz = collect(float.(z))
    phi = zeros(Float64, size(state.rbf_centers, 2))
    for j in eachindex(phi)
        d = zz .- state.rbf_centers[:, j]
        phi[j] = exp(-dot(d, d) / (2.0 * state.cfg.rbf_width^2))
    end
    return phi
end

function paper_update_actor_critic!(loop::PaperLoopState, state::PaperRLCDOState, z::AbstractVector{<:Real}, z2::AbstractVector{<:Real}, dt::Real, limit::Real)
    cfg = state.cfg
    if !state.variant.enable_actor_critic
        return zeros(3), 0.0, zeros(size(loop.critic_weights))
    end
    phi = paper_rbf(state, z)
    actor = clamp.(loop.actor_weights * phi, -float(limit), float(limit))
    value = dot(loop.critic_weights, phi)
    cost = dot(z, z) + 0.1 * dot(actor, actor)
    td = cost + value
    loop.critic_weights .+= float(dt) .* (-cfg.critic_lr .* td .* phi .- cfg.nn_leakage .* loop.critic_weights)
    loop.actor_weights .+= float(dt) .* (-cfg.actor_lr .* (collect(float.(z2)) * transpose(phi)) .- cfg.nn_leakage .* loop.actor_weights)
    loop.critic_weights .= clamp.(loop.critic_weights, -cfg.weight_limit, cfg.weight_limit)
    loop.actor_weights .= clamp.(loop.actor_weights, -cfg.weight_limit, cfg.weight_limit)
    return actor, value, phi
end

function paper_update_cdo!(loop::PaperLoopState, state::PaperRLCDOState, measured::AbstractVector{<:Real}, nominal_dot::AbstractVector{<:Real}, dt::Real, pos_loop::Bool)
    cfg = state.cfg
    variant = state.variant
    y = collect(float.(measured))
    if !variant.enable_cdo
        loop.predictor .= y
        loop.lead .= 0.0
        loop.follow .= 0.0
        loop.dhat .= 0.0
        return zeros(3), zeros(3), 0.0
    end
    pred_err = y .- loop.predictor
    pred_gain = pos_loop ? cfg.cdo_predictor_gain_pos : cfg.cdo_predictor_gain_att
    limit = pos_loop ? cfg.cdo_disturbance_limit_pos : cfg.cdo_disturbance_limit_att
    loop.predictor .+= float(dt) .* (collect(float.(nominal_dot)) .+ pred_gain .* pred_err)
    lead_target = pred_err ./ max(float(dt), 1.0e-6)
    if !variant.basic_cdo
        lead_target .+= cfg.cdo_prediction_feedback_gain .* pred_err
    end
    loop.lead .= (1.0 - cfg.cdo_lead_gain) .* loop.lead .+ cfg.cdo_lead_gain .* lead_target
    if variant.basic_cdo
        loop.follow .= loop.lead
    else
        loop.follow .= (1.0 - cfg.cdo_follow_gain) .* loop.follow .+ cfg.cdo_follow_gain .* loop.lead
    end
    loop.dhat .= clamp.(loop.follow, -limit, limit)
    return copy(loop.dhat), pred_err, norm(pred_err)
end

function paper_filter!(x::Vector{Float64}, target::AbstractVector{<:Real}, tau::AbstractVector{<:Real}, dt::Real)
    tt = collect(float.(tau))
    for i in eachindex(x)
        alpha = clamp(float(dt) / max(tt[i], 1.0e-6), 0.0, 1.0)
        x[i] = (1.0 - alpha) * x[i] + alpha * float(target[i])
    end
    return x
end

function paper_command!(
    ctrl::PaperRLCDOState,
    lin::PaperRLCDOLinearModel,
    x_abs::AbstractVector{<:Real},
    theta_prev_deg::AbstractVector{<:Real},
    raw_ref::AbstractVector{<:Real},
    terminal_ref::AbstractVector{<:Real},
    steps_remaining::Integer,
    bounds,
    base_cfg,
    t_now::Real,
    dt::Real,
    phase::Symbol,
)
    t0 = time()
    cfg = ctrl.cfg
    y_now = shmpc_output_from_state_si(x_abs)
    safe_ref, safe_dot, safe_ddot, pred_ref, ispa_cases, ispa_margins = paper_ispa!(ctrl, raw_ref, y_now, bounds, base_cfg, t_now, dt)
    _, y_hi_now = paper_bounds_at(bounds, 1)

    pos = y_now[PAPER_POS_IDXS_Y]
    vel = y_now[PAPER_VEL_IDXS_Y]
    att = y_now[PAPER_ATT_IDXS_Y]
    rate = y_now[PAPER_RATE_IDXS_Y]
    terminal = collect(float.(terminal_ref))
    t_go = max(float(steps_remaining) * float(dt), float(dt))
    homing_alpha = paper_smoothstep01(1.0 - t_go / max(cfg.terminal_homing_window_s, float(dt)))
    z_guard_ref_gain = clamp(cfg.deck_guard_ref_z_gain, 0.0, 1.0)
    z_ref_cap = isfinite(y_hi_now[6]) ? y_hi_now[6] - cfg.terminal_deck_guard_m : Inf
    if isfinite(z_ref_cap)
        capped_z = min(safe_ref[6], z_ref_cap)
        safe_ref[6] = (1.0 - z_guard_ref_gain) * safe_ref[6] + z_guard_ref_gain * capped_z
        pred_ref[6] = min(pred_ref[6], z_ref_cap)
    end
    if homing_alpha > 0.0
        terminal_pos = terminal[PAPER_POS_IDXS_Y]
        terminal_vel = terminal[PAPER_VEL_IDXS_Y]
        terminal_att = terminal[PAPER_ATT_IDXS_Y]
        terminal_att_err = collect(float.(terminal_att .- att))
        terminal_att_err[3] = paper_wrap_angle(terminal_att_err[3])
        correction_v_inertial = paper_clamp_norm(
            cfg.terminal_homing_pos_gain .* (terminal_pos .- pos) ./ t_go,
            cfg.terminal_homing_vel_limit_mps,
        )
        desired_v_body = terminal_vel .+ paper_inertial_to_body_velocity(correction_v_inertial, att)
        desired_rate = cfg.terminal_att_homing_gain .* terminal_att_err ./ t_go
        safe_ref[PAPER_POS_IDXS_Y] .= (1.0 - homing_alpha) .* safe_ref[PAPER_POS_IDXS_Y] .+ homing_alpha .* terminal_pos
        if isfinite(z_ref_cap)
            capped_z = min(safe_ref[6], z_ref_cap)
            safe_ref[6] = (1.0 - z_guard_ref_gain) * safe_ref[6] + z_guard_ref_gain * capped_z
        end
        safe_ref[PAPER_VEL_IDXS_Y] .= (1.0 - homing_alpha) .* safe_ref[PAPER_VEL_IDXS_Y] .+ homing_alpha .* desired_v_body
        safe_ref[PAPER_ATT_IDXS_Y] .= (1.0 - homing_alpha) .* safe_ref[PAPER_ATT_IDXS_Y] .+ homing_alpha .* terminal_att
        safe_ref[PAPER_RATE_IDXS_Y] .= (1.0 - homing_alpha) .* safe_ref[PAPER_RATE_IDXS_Y] .+ homing_alpha .* desired_rate
    end
    deck_clearance_m = isfinite(y_hi_now[6]) ? y_hi_now[6] - y_now[6] : Inf
    v_ned_now = paper_body_to_inertial_velocity(vel, att)
    sink_rate_mps = max(v_ned_now[3], 0.0)
    predicted_deck_clearance_m = deck_clearance_m - cfg.deck_guard_lookahead_s * sink_rate_mps
    deck_guard_need_m = max(0.0, cfg.deck_guard_margin_m - predicted_deck_clearance_m)
    pos_ref = safe_ref[PAPER_POS_IDXS_Y]
    vel_ref = safe_ref[PAPER_VEL_IDXS_Y]
    att_ref = safe_ref[PAPER_ATT_IDXS_Y]
    rate_ref = safe_ref[PAPER_RATE_IDXS_Y]
    vel_dot_ref = safe_dot[PAPER_VEL_IDXS_Y]
    rate_dot_ref = safe_dot[PAPER_RATE_IDXS_Y]

    z1_pos = collect(float.(pos .- pos_ref))
    # The reference output already carries body-axis velocity. Adding the
    # finite-difference position derivative double-counts target motion.
    alpha_vel = vel_ref .- cfg.k1_pos .* z1_pos
    paper_filter!(ctrl.pos_loop.filter_1, alpha_vel, cfg.filter_pos_tau, dt)
    z2_pos = collect(float.(vel .- ctrl.pos_loop.filter_1))
    pos_z = vcat(z1_pos ./ [4.0, 4.0, 2.0], z2_pos ./ [4.0, 4.0, 2.5])
    actor_pos, critic_pos, _ = paper_update_actor_critic!(ctrl.pos_loop, ctrl, pos_z, z2_pos, dt, cfg.actor_limit_pos)
    acc_cmd_mps2 = vel_dot_ref .- cfg.k2_pos .* z2_pos .- cfg.k1_pos .* z1_pos .- actor_pos
    if ctrl.variant.enable_ispa && isfinite(deck_guard_need_m)
        guard_accel = cfg.deck_guard_accel_gain * deck_guard_need_m + cfg.deck_guard_sink_accel_gain * sink_rate_mps
        acc_cmd_mps2[3] -= clamp(guard_accel, 0.0, cfg.deck_guard_accel_limit_mps2)
    end

    z1_att = collect(float.(att .- att_ref))
    z1_att[3] = paper_wrap_angle(z1_att[3])
    # As above, body rates are the first-order reference for attitude.
    alpha_rate = rate_ref .- cfg.k1_att .* z1_att
    paper_filter!(ctrl.att_loop.filter_1, alpha_rate, cfg.filter_att_tau, dt)
    z2_att = collect(float.(rate .- ctrl.att_loop.filter_1))
    att_z = vcat(z1_att ./ (12.0 .* D2R), z2_att ./ (25.0 .* D2R))
    actor_att, critic_att, _ = paper_update_actor_critic!(ctrl.att_loop, ctrl, att_z, z2_att, dt, cfg.actor_limit_att)
    rate_dot_cmd = rate_dot_ref .- cfg.k2_att .* z2_att .- cfg.k1_att .* z1_att .- actor_att

    dhat_pos, pred_err_pos, pred_err_pos_norm = paper_update_cdo!(ctrl.pos_loop, ctrl, vel, acc_cmd_mps2, dt, true)
    dhat_att, pred_err_att, pred_err_att_norm = paper_update_cdo!(ctrl.att_loop, ctrl, rate, rate_dot_cmd, dt, false)
    acc_cmd_mps2 .-= dhat_pos
    rate_dot_cmd .-= dhat_att

    desired_dot = zeros(6)
    desired_dot[1:3] .= acc_cmd_mps2 .* CASEAB_M2FT
    desired_dot[4:6] .= rate_dot_cmd
    active_lin = cfg.enable_scheduled_linearization ? paper_select_linear_point(lin, x_abs) : nothing
    lin_x_trim = active_lin === nothing ? lin.x_trim : active_lin.x_trim
    lin_trim_xdot = active_lin === nothing ? lin.trim_xdot : active_lin.trim_xdot
    lin_A_pct = active_lin === nothing ? lin.A_pct : active_lin.A_pct
    lin_B_theta = active_lin === nothing ? lin.B_theta : active_lin.B_theta
    lin_theta_trim_deg = active_lin === nothing ? lin.theta_trim_deg : active_lin.theta_trim_deg
    g_joint_eff = lin_B_theta[1:6, :]
    local_drift = lin_trim_xdot[1:6] .+ lin_A_pct[1:6, :] * (collect(float.(x_abs)) .- lin_x_trim)
    rhs = desired_dot .- local_drift
    delta_theta = paper_damped_solve(g_joint_eff, rhs, cfg.dynamic_inversion_damping)
    delta_theta .= clamp.(delta_theta, -cfg.theta_trust_deg, cfg.theta_trust_deg)
    vertical_boost = cfg.vertical_collective_z_gain * z1_pos[3] + cfg.vertical_collective_w_gain * z2_pos[3]
    delta_theta[3] += clamp(vertical_boost, -cfg.theta_trust_deg[3], cfg.theta_trust_deg[3])
    deck_guard_collective_deg = 0.0
    if ctrl.variant.enable_ispa && isfinite(deck_guard_need_m)
        deck_guard_collective_deg = cfg.deck_guard_collective_gain * deck_guard_need_m + cfg.deck_guard_sink_gain * sink_rate_mps
        delta_theta[3] += clamp(deck_guard_collective_deg, 0.0, cfg.theta_trust_deg[3])
    end
    delta_theta .= clamp.(delta_theta, -cfg.theta_trust_deg, cfg.theta_trust_deg)
    theta_uncon = lin_theta_trim_deg .+ delta_theta

    theta_raw = (1.0 - cfg.theta_blend) .* collect(float.(theta_prev_deg)) .+ cfg.theta_blend .* theta_uncon
    theta_smooth, theta_cmd, sat_delta, sat_derivative, bound_active = paper_apply_saturation(theta_raw, theta_prev_deg, base_cfg, cfg, ctrl.variant, dt)
    command_rate = norm((theta_cmd .- collect(float.(theta_prev_deg))) ./ max(float(dt), 1.0e-6))

    ctrl.step_count += 1
    sat_active = bound_active
    hard_active = norm(theta_smooth .- theta_cmd) > 1.0e-7
    ctrl.sat_count += sat_active ? 1 : 0
    ctrl.hard_count += hard_active ? 1 : 0
    ctrl.max_command_rate_degps = max(ctrl.max_command_rate_degps, command_rate)
    ctrl.sum_command_rate_degps += command_rate
    compute_time_s = time() - t0
    ctrl.compute_time_sum_s += compute_time_s

    diag = (
        safe_ref=safe_ref,
        safe_ref_dot=safe_dot,
        predicted_ref=pred_ref,
        ispa_cases=ispa_cases,
        ispa_margins=ispa_margins,
        theta_uncon_deg=theta_uncon,
        theta_raw_deg=theta_raw,
        theta_smooth_deg=theta_smooth,
        sat_delta_deg=sat_delta,
        sat_derivative=sat_derivative,
        input_saturation_active=sat_active,
        hard_clamp_active=hard_active,
        input_saturation_ratio=ctrl.sat_count / max(ctrl.step_count, 1),
        z1_pos_norm=norm(z1_pos),
        z2_pos_norm=norm(z2_pos),
        z1_att_norm=norm(z1_att),
        z2_att_norm=norm(z2_att),
        actor_pos_norm=norm(actor_pos),
        actor_att_norm=norm(actor_att),
        critic_pos=critic_pos,
        critic_att=critic_att,
        cdo_pos_norm=norm(dhat_pos),
        cdo_att_norm=norm(dhat_att),
        pred_err_pos_norm=pred_err_pos_norm,
        pred_err_att_norm=pred_err_att_norm,
        deck_clearance_m=deck_clearance_m,
        predicted_deck_clearance_m=predicted_deck_clearance_m,
        deck_guard_need_m=deck_guard_need_m,
        deck_guard_collective_deg=deck_guard_collective_deg,
        terminal_homing_alpha=homing_alpha,
        scheduled_trim_speed_kts=(active_lin === nothing ? lin.trim_speed_kts : active_lin.trim_speed_ftps / 1.688),
        scheduled_trim_phi_deg=(active_lin === nothing ? lin.x_trim[7] * R2D : active_lin.trim_phi_rad * R2D),
        scheduled_trim_theta_deg=(active_lin === nothing ? lin.x_trim[8] * R2D : active_lin.trim_theta_rad * R2D),
        command_rate_degps=command_rate,
        compute_time_s=compute_time_s,
    )
    return theta_cmd, diag
end
