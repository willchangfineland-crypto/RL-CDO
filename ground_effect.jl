# Cheeseman and Bennett static ground-effect scaling.
# k_G = 1 - (R/(4h))^2, applied to induced inflow.

if !isdefined(@__MODULE__, :GE_ENABLED)
    GE_ENABLED = false
end
if !isdefined(@__MODULE__, :GE_GROUND_Z_NED)
    GE_GROUND_Z_NED = 0.0
end
if !isdefined(@__MODULE__, :GE_MIN_H_OVER_R)
    GE_MIN_H_OVER_R = 0.5
end
if !isdefined(@__MODULE__, :GE_MIN_SCALE)
    GE_MIN_SCALE = 0.2
end

function ground_effect_scale(h_agl, rotor_radius)
    h_min = GE_MIN_H_OVER_R * rotor_radius
    h_eff = max(h_agl, h_min)
    k_g = 1.0 - (rotor_radius / (4.0 * h_eff))^2
    return clamp(k_g, GE_MIN_SCALE, 1.0)
end

