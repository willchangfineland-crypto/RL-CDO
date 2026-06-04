# ==========================================
# File: Outerloop_DI.jl
# Description: Outer-loop controller (TRC/PH) based on paper Table 3.2.
# Generates attitude commands for GenHel_DI inner loop.
# ==========================================

using LinearAlgebra

# Outer-loop PID gains (Table 3.2)
const OL_KD_VY = 0.8
const OL_KP_VY = 0.0
const OL_KI_VY = 0.16
const OL_KD_VX = 0.5
const OL_KP_VX = 0.0
const OL_KI_VX = 0.16

# First-order command filters (tau = 2.5 s)
const OL_TAU_V = 2.5

const PHI_CMD_MAX = 10.0 * pi / 180.0
const THETA_CMD_MAX = 10.0 * pi / 180.0
const OL_G = isdefined(@__MODULE__, :g) ? g : 32.17
const OL_MAX_HORIZ_ACC = OL_G * tan(THETA_CMD_MAX)
const OL_MAX_PSI_DOT = 20.0 * pi / 180.0
const OL_MAX_VZ = 30.0

# Attitude -> rate command gains for the inner loop
const ATT_P_GAIN = 2.5
const ATT_Q_GAIN = 2.5
const VZ_CMD_GAIN = 0.35

global OUTER_DI_TRIM_PHI = 0.0
global OUTER_DI_TRIM_THETA = 0.0

mutable struct OuterLoopDIState
    # Integrated velocity error (position-hold behavior)
    int_evx::Float64
    int_evy::Float64
    # Command filter states
    vx_cmd_f::Float64
    vy_cmd_f::Float64
    # Error derivative
    prev_evx::Float64
    prev_evy::Float64
end

function init_outerloop_di_state(vx0, vy0)
    return OuterLoopDIState(0.0, 0.0, vx0, vy0, 0.0, 0.0)
end

function init_outerloop_di_from_trim!(x_trim)
    global OUTER_DI_TRIM_PHI = x_trim[7]
    global OUTER_DI_TRIM_THETA = x_trim[8]
    return nothing
end

function init_outerloop_di_from_lin!(A_lin, x_trim, u_trim)
    init_outerloop_di_from_trim!(x_trim)
    global OL_XU = A_lin[1, 1]
    global OL_XV = A_lin[1, 2]
    global OL_YU = A_lin[2, 1]
    global OL_YV = A_lin[2, 2]
    return nothing
end

function wrap_angle(a)
    return mod(a + pi, 2pi) - pi
end

"""
outerloop_di_step!(st, state_curr, ref, dt)

state_curr:
  u, v, vx, vy, psi, phi, theta, vz

ref:
  vx, vy, vz, psi_dot

returns:
  u_ol   : [phi_cmd, theta_cmd, vz_cmd, psi_dot_cmd]
  att_cmd: [phi_cmd, theta_cmd]
"""
function outerloop_di_step!(st::OuterLoopDIState, state_curr, ref, dt)
    if !isfinite(OUTER_DI_TRIM_PHI) || !isfinite(OUTER_DI_TRIM_THETA)
        error("init_outerloop_di_from_trim! must be called before outerloop_di_step!")
    end
    if !isdefined(@__MODULE__, :OL_XU)
        error("init_outerloop_di_from_lin! must be called before outerloop_di_step!")
    end

    # First-order command filter for Vx/Vy
    vx_cmd_f_dot = (ref.vx - st.vx_cmd_f) / OL_TAU_V
    vy_cmd_f_dot = (ref.vy - st.vy_cmd_f) / OL_TAU_V
    st.vx_cmd_f += dt * vx_cmd_f_dot
    st.vy_cmd_f += dt * vy_cmd_f_dot

    # Velocity error in body frame (low-speed approximation)
    evx = st.vx_cmd_f - state_curr.u
    evy = st.vy_cmd_f - state_curr.v

    # Integral term
    st.int_evx += dt * evx
    st.int_evy += dt * evy

    # Error derivative
    evx_dot = (evx - st.prev_evx) / dt
    evy_dot = (evy - st.prev_evy) / dt
    st.prev_evx = evx
    st.prev_evy = evy

    # Pseudo-command (Eq. 3.14)
    v_cmd = [
        vx_cmd_f_dot + OL_KD_VX * evx_dot + OL_KP_VX * evx + OL_KI_VX * st.int_evx,
        vy_cmd_f_dot + OL_KD_VY * evy_dot + OL_KP_VY * evy + OL_KI_VY * st.int_evy
    ]

    # Simplified linear model and inversion
    A_trc = [OL_XU OL_XV
             OL_YU OL_YV]
    B_trc = [0.0 -OL_G
             OL_G  0.0]

    x_outer = [state_curr.u, state_curr.v]
    acc_cmd = v_cmd - A_trc * x_outer
    acc_cmd = clamp.(acc_cmd, -OL_MAX_HORIZ_ACC, OL_MAX_HORIZ_ACC)
    u_cmd = B_trc \ acc_cmd
    phi_tilde = u_cmd[1]
    theta_tilde = u_cmd[2]

    # Add trim attitudes
    phi_cmd_unsat = OUTER_DI_TRIM_PHI + phi_tilde
    theta_cmd_unsat = OUTER_DI_TRIM_THETA + theta_tilde

    # Attitude saturation around trim
    phi_cmd = clamp(phi_cmd_unsat, OUTER_DI_TRIM_PHI - PHI_CMD_MAX, OUTER_DI_TRIM_PHI + PHI_CMD_MAX)
    theta_cmd = clamp(theta_cmd_unsat, OUTER_DI_TRIM_THETA - THETA_CMD_MAX, OUTER_DI_TRIM_THETA + THETA_CMD_MAX)

    # Vertical speed and yaw-rate commands
    vz_cmd = clamp(ref.vz, -OL_MAX_VZ, OL_MAX_VZ)
    psi_dot_cmd = clamp(ref.psi_dot, -OL_MAX_PSI_DOT, OL_MAX_PSI_DOT)

    return [phi_cmd, theta_cmd, vz_cmd, psi_dot_cmd], [phi_cmd, theta_cmd]
end

"""
innerloop_uol_to_udelta(state_curr, u_ol)

Convert outer-loop commands u_ol = [phi_cmd, theta_cmd, vz_cmd, psi_dot_cmd]
into GenHel_DI control increments [lat, lon, col, ped].
"""
function innerloop_uol_to_udelta(state_curr, u_ol)
    if !isdefined(@__MODULE__, :k_lat) || !isdefined(@__MODULE__, :k_lon) || !isdefined(@__MODULE__, :k_ped)
        error("k_lat/k_lon/k_ped not set; load DI.jld parameters before running innerloop_uol_to_udelta!")
    end

    phi_cmd, theta_cmd, vz_cmd, psi_dot_cmd = u_ol

    # Attitude command -> rate command
    p_cmd = ATT_P_GAIN * (phi_cmd - state_curr.phi)
    q_cmd = ATT_Q_GAIN * (theta_cmd - state_curr.theta)
    r_cmd = psi_dot_cmd

    # Rate command -> control increments
    delta_lat = p_cmd / k_lat
    delta_lon = q_cmd / k_lon
    delta_ped = r_cmd / k_ped
    # z axis is positive down in NED
    delta_col = VZ_CMD_GAIN * (state_curr.vz - vz_cmd)

    return [delta_lat, delta_lon, delta_col, delta_ped]
end
