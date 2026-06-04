if pwd() != @__DIR__
    cd(@__DIR__)
end

using Test

include("run_shmpc_case_cde.jl")
include("lstm_shmpc_bridge.jl")

function ensure_dummy_checkpoint(path::AbstractString)
    sys = pyimport("sys")
    root_dir = normpath(@__DIR__)
    path_list = pyconvert(Vector{String}, sys.path)
    if !(root_dir in path_list)
        sys.path.insert(0, root_dir)
    end
    infer = pyimport("predictor.deck_lstm.infer")
    infer.create_dummy_checkpoint(path)
    return path
end

@testset "LSTM SHMPC bridge smoke" begin
    checkpoint = joinpath(@__DIR__, "outputs", "lstm_shmpc_smoke", "dummy.pt")
    mkpath(dirname(checkpoint))
    ensure_dummy_checkpoint(checkpoint)

    cfg = default_case_config("A")
    predictor_cfg = lstm_shmpc_default_predictor_config(
        enabled=true,
        mode="lstm_shmpc_v1",
        checkpoint_path=checkpoint,
        history_steps=4,
        predictor_horizon_steps=5,
        mc_samples=2,
    )
    rt = lstm_shmpc_initialize_bridge(predictor_cfg)
    @test rt.checkpoint_loaded

    model = build_case_model(cfg)
    x_abs = initial_state_abs(cfg, model)
    for i in 1:4
        t = (i - 1) * cfg.dt_s
        y_now_abs = shmpc_output_from_state_si(x_abs)
        lstm_shmpc_append_observation!(rt, cfg, t, y_now_abs, model.theta_trim_deg)
    end

    y_now_abs = shmpc_output_from_state_si(x_abs)
    ref, bounds, info = lstm_shmpc_reference_and_bounds(cfg, y_now_abs, model.theta_trim_deg, 0.15, 5, rt)
    @test size(ref.y_ref) == (12, 5)
    @test size(ref.u_ref) == (4, 5)
    @test size(bounds.y_max) == (12, 5)
    @test info.preview_horizon_steps >= 0

    fallback_cfg = lstm_shmpc_default_predictor_config(
        enabled=true,
        mode="lstm_shmpc_v1",
        checkpoint_path=joinpath(@__DIR__, "outputs", "lstm_shmpc_smoke", "missing.pt"),
        history_steps=4,
        predictor_horizon_steps=5,
    )
    fallback_rt = lstm_shmpc_initialize_bridge(fallback_cfg)
    for i in 1:4
        t = (i - 1) * cfg.dt_s
        y_now_abs = shmpc_output_from_state_si(x_abs)
        lstm_shmpc_append_observation!(fallback_rt, cfg, t, y_now_abs, model.theta_trim_deg)
    end
    ref_fb, bounds_fb, info_fb = lstm_shmpc_reference_and_bounds(cfg, y_now_abs, model.theta_trim_deg, 0.15, 5, fallback_rt)
    @test size(ref_fb.y_ref) == (12, 5)
    @test size(bounds_fb.y_max) == (12, 5)
    @test info_fb.fallback_used
end
