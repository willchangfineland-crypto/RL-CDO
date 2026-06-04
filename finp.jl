# DESCRIPTION
# Control input time history.
#
# ------------------------------------------------------------------------------

function finp_axis(t, axis)
    # amplitude of perturbation from trim controls
    amp=1
    u = [0.0; 0.0; 0.0; 0.0]
    # controls history
    if t < 1
        return u
    elseif t < 3
        step = amp
    elseif t < 5
        step = -amp
    else
        return u
    end
    if axis == :p
        u[1] = step
    elseif axis == :q
        u[2] = step
    elseif axis == :r
        u[4] = step
    end
    return u
end

finp_p(t) = finp_axis(t, :p)
finp_q(t) = finp_axis(t, :q)
finp_r(t) = finp_axis(t, :r)

finp(t) = finp_p(t)
