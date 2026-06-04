module ShipDeckMotion

export ShipMotionState, ship_motion_state, ship_quiescent

const D2R = pi / 180.0

Base.@kwdef struct ShipMotionState
    h_s_m::Float64
    h_s_dot_mps::Float64
    h_s_ddot_mps2::Float64
    theta_s_rad::Float64
    theta_s_dot_radps::Float64
    theta_s_ddot_radps2::Float64
    phi_s_rad::Float64
    phi_s_dot_radps::Float64
    phi_s_ddot_radps2::Float64
    h_p_m::Float64
    h_p_dot_mps::Float64
    h_p_ddot_mps2::Float64
    y_p_m::Float64
    y_p_dot_mps::Float64
    y_p_ddot_mps2::Float64
end

@inline sin_term(a, w, t) = a * sin(w * t)
@inline d_sin_term(a, w, t) = a * w * cos(w * t)
@inline dd_sin_term(a, w, t) = -a * w^2 * sin(w * t)

function ship_motion_state(t::Real)
    tt = float(t)

    # Ship heave motion [m].
    h_s = sin_term(0.2172, 0.4, tt) +
          sin_term(0.4714, 0.5, tt) +
          sin_term(0.3592, 0.6, tt) +
          sin_term(0.2227, 0.7, tt)
    h_s_dot = d_sin_term(0.2172, 0.4, tt) +
              d_sin_term(0.4714, 0.5, tt) +
              d_sin_term(0.3592, 0.6, tt) +
              d_sin_term(0.2227, 0.7, tt)
    h_s_ddot = dd_sin_term(0.2172, 0.4, tt) +
               dd_sin_term(0.4714, 0.5, tt) +
               dd_sin_term(0.3592, 0.6, tt) +
               dd_sin_term(0.2227, 0.7, tt)

    # Ship pitch motion [rad].
    theta_s = sin_term(0.00500, 0.46, tt) +
              sin_term(0.00946, 0.58, tt) +
              sin_term(0.00725, 0.70, tt) +
              sin_term(0.00845, 0.82, tt)
    theta_s_dot = d_sin_term(0.00500, 0.46, tt) +
                  d_sin_term(0.00946, 0.58, tt) +
                  d_sin_term(0.00725, 0.70, tt) +
                  d_sin_term(0.00845, 0.82, tt)
    theta_s_ddot = dd_sin_term(0.00500, 0.46, tt) +
                   dd_sin_term(0.00946, 0.58, tt) +
                   dd_sin_term(0.00725, 0.70, tt) +
                   dd_sin_term(0.00845, 0.82, tt)

    # Ship roll motion [rad].
    phi_s = sin_term(0.0210, 0.46, tt) +
            sin_term(0.0431, 0.54, tt) +
            sin_term(0.0290, 0.62, tt) +
            sin_term(0.0220, 0.67, tt)
    phi_s_dot = d_sin_term(0.0210, 0.46, tt) +
                d_sin_term(0.0431, 0.54, tt) +
                d_sin_term(0.0290, 0.62, tt) +
                d_sin_term(0.0220, 0.67, tt)
    phi_s_ddot = dd_sin_term(0.0210, 0.46, tt) +
                 dd_sin_term(0.0431, 0.54, tt) +
                 dd_sin_term(0.0290, 0.62, tt) +
                 dd_sin_term(0.0220, 0.67, tt)

    # Deck landing-point motion.
    #
    # Deck vertical motion confirmed by the user:
    # h_p(t) = 57.11*sin(theta_s(t)) + 13.2*sin(phi_s(t))^2 + h_s(t)
    # y_p(t) = 6.6*sin(phi_s(t))
    sphi = sin(phi_s)
    cphi = cos(phi_s)
    h_p = 57.11 * sin(theta_s) + 13.2 * sphi^2 + h_s
    h_p_dot = 57.11 * cos(theta_s) * theta_s_dot +
              26.4 * sphi * cphi * phi_s_dot +
              h_s_dot
    h_p_ddot = 57.11 * (-sin(theta_s) * theta_s_dot^2 + cos(theta_s) * theta_s_ddot) +
               26.4 * ((cphi^2 - sphi^2) * phi_s_dot^2 + sphi * cphi * phi_s_ddot) +
               h_s_ddot

    y_p = 6.6 * sin(phi_s)
    y_p_dot = 6.6 * cos(phi_s) * phi_s_dot
    y_p_ddot = 6.6 * (-sin(phi_s) * phi_s_dot^2 + cos(phi_s) * phi_s_ddot)

    return ShipMotionState(
        h_s, h_s_dot, h_s_ddot,
        theta_s, theta_s_dot, theta_s_ddot,
        phi_s, phi_s_dot, phi_s_ddot,
        h_p, h_p_dot, h_p_ddot,
        y_p, y_p_dot, y_p_ddot,
    )
end

function ship_quiescent(state::ShipMotionState)
    return abs(state.phi_s_rad) <= 2.5 * D2R &&
           abs(state.theta_s_rad) <= 2.0 * D2R &&
           abs(state.h_p_dot_mps) <= 0.5 &&
           state.h_p_dot_mps < 0.0 &&
           abs(state.h_p_m) <= 0.8
end

end
