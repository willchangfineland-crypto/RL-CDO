function build_trim_init_state()
    xf0 = zeros(NFSTATES)
    xr0 = zeros(NRSTATES)
    xtr0 = zeros(NTRSTATES)
    u0 = [50.0; 50.0; 50.0; 50.0]

    xr0[17] = 0.05
    xr0[21] = WEIGHT / NB
    xtr0 = 0.05

    xf0[1] = VXTRIM
    xf0[2] = VYTRIM
    xf0[3] = VZTRIM
    xf0[9] = PSITRIM
    xf0[10] = XNTRIM
    xf0[11] = YETRIM
    xf0[12] = -ALTTRIM
    x0 = [xf0; xr0; xtr0]

    xfdot0 = zeros(NFSTATES)
    xfdot0[9] = PSIDTRIM
    xfdot0[10:12] = [
        VXTRIM * cos(PSITRIM) - VYTRIM * cos(PSITRIM);
        VXTRIM * sin(PSITRIM) + VYTRIM * cos(PSITRIM);
        VZTRIM
    ]
    xrdot0 = zeros(NRSTATES)
    xtrdot0 = zeros(NTRSTATES)
    xdot0 = [xfdot0; xrdot0; xtrdot0]
    xdot_targ = xdot0[TRIMTARG]

    if VXTRIM >= 60 * 1.688
        if PSIDTRIM == 0
            x0[7] = 0.0
            TRIMVARS[7:8] = [8; 9]
        else
            x0[9] = atan2(VYTRIM, VXTRIM)
            TRIMVARS[7:8] = [7; 8]
            speed = sqrt(VXTRIM^2 + VYTRIM^2 + VZTRIM^2)
            x0[7] = atan(PSIDTRIM * speed / G)
            x0[6] = G / speed * sin(x0[7])
            x0[5] = x0[6] * tan(x0[7])
        end
    else
        x0[9] = atan2(VYTRIM, VXTRIM)
        TRIMVARS[7:8] = [7; 8]
    end

    return x0, u0, xdot0, xdot_targ
end
