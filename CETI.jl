module CETI

using ControlSystems
using LinearAlgebra
using Random

export CETIParams, ceti_timeseries, make_ceti_input_fn, build_ceti_input

"""
CETI parameters (keep units consistent):
- sigma_w: turbulence intensity (same unit as U_inf velocity; usually m/s)
- U_inf: mean wind speed (m/s)
- R_m, R_t: rotor radii (m)
- OMEGA_mr, OMEGA_tr: rotor speeds (rad/s)
- wind_dir_deg: wind-over-deck direction in body axes (deg). 0 = headwind.
"""
Base.@kwdef struct CETIParams
    sigma_w::Float64
    U_inf::Float64
    R_m::Float64
    R_t::Float64
    OMEGA_mr::Float64
    OMEGA_tr::Float64
    wind_dir_deg::Float64 = 0.0
end

# Eq-like shaping transfer functions (as in your code)
function ceti_transfer_functions(p::CETIParams)
    s = tf("s")
    σ = p.sigma_w
    U = p.U_inf
    Rm = p.R_m
    Rt = p.R_t

    k_m = (σ^2 * U) / (pi * Rm)
    k_t = (σ^2 * U) / (pi * Rt)

    θc = 0.837  * σ^(-0.6265) * k_m * (1/s) * (1/(s + 2U/Rm))
    θs = 1.702  * σ^(-0.6265) * k_m * (1/s) * (1/(s + 2U/Rm))
    θ0 = 0.1486 * σ^(-0.7069) * (3*σ^2*U/(pi*Rm)) * (1/s) *
         (s + 33.91*U/Rm) / ((s + 1.46*U/Rm)*(s + 9.45*U/Rm))
    θT = 1.573  * σ^(-0.6493) * k_t * (1/s) * (1/(s + U/Rt))

    return (theta_c = θc, theta_s = θs, theta_0 = θ0, theta_T = θT)
end

"""
Generate CETI timeseries u(t) from normalized white noise w_n.
Returns 4xN array: [y_c; y_s; y_0; y_T]
"""
function ceti_timeseries(time::AbstractVector, w_n::AbstractVector, p::CETIParams)
    tfs = ceti_transfer_functions(p)
    w = collect(w_n)
    @assert length(time) == length(w) "CETI: time and w_n length mismatch"
    # ControlSystems expects inputs shaped as (nu, N); make it 1xN.
    u = reshape(w, 1, :)
    y_c = vec(lsim(tfs.theta_c, u, time).y)
    y_s = vec(lsim(tfs.theta_s, u, time).y)
    y_0 = vec(lsim(tfs.theta_0, u, time).y)
    y_t = vec(lsim(tfs.theta_T, u, time).y)
    # Apply wind direction by rotating the cyclic components in the body frame.
    psi = deg2rad(p.wind_dir_deg)
    if psi != 0.0
        cpsi = cos(psi)
        spsi = sin(psi)
        y_c_dir = cpsi .* y_c .- spsi .* y_s
        y_s_dir = spsi .* y_c .+ cpsi .* y_s
        y_c, y_s = y_c_dir, y_s_dir
    end
    return hcat(y_c, y_s, y_0, y_t)'  # 4 x N
end

"""
Build a time-interpolating function ceti_input_fn(t) -> Vector{Float64}(4)
Piecewise linear interpolation on discrete time grid.
"""
function make_ceti_input_fn(time::AbstractVector, u_ceti::AbstractMatrix)
    n = length(time)
    dt = time[2] - time[1]
    t0 = time[1]
    tN = time[end]

    return function (t::Real)
        if t <= t0
            return u_ceti[:, 1]
        elseif t >= tN
            return u_ceti[:, end]
        end
        idx = min(Int(floor((t - t0) / dt)) + 1, n - 1)
        α = (t - time[idx]) / dt
        return (1 - α) * u_ceti[:, idx] + α * u_ceti[:, idx + 1]
    end
end

"""
One-stop builder:
- dt, Tsim define time grid
- seed for reproducibility (optional)
- scale_white=true uses randn()/sqrt(dt) to be dt-invariant
Returns: (ceti_input_fn, ceti_time, ceti_u, ceti_w_n)
"""
function build_ceti_input(p::CETIParams; dt::Real, Tsim::Real, seed::Union{Nothing,Int}=1, scale_white::Bool=true)
    if seed !== nothing
        Random.seed!(seed)
    end

    time = collect(0:dt:Tsim)
    w = randn(length(time))
    if scale_white
        w ./= sqrt(dt)
    end

    u = ceti_timeseries(time, w, p)
    fn = make_ceti_input_fn(time, u)
    return fn, time, u, w
end

end # module CETI
