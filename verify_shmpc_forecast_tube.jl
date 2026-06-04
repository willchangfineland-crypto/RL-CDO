if pwd() != @__DIR__
    cd(@__DIR__)
end

using LinearAlgebra
using Test

include("shmpc_core.jl")
include("shmpc_forecast_tube.jl")
include("shmpc_modified_core.jl")

function toy_forecast_problem(; horizon_steps::Int=3)
    Ad = Matrix{Float64}(I, 12, 12)
    Bd = zeros(12, 4)
    Bd[1, 1] = 0.10
    Bd[2, 2] = 0.10
    Bd[3, 3] = 0.10
    Bd[12, 4] = 0.10
    Cd = Matrix{Float64}(I, 12, 12)
    weights = SHMPCWeights(
        q_stage_diag=fill(1.0, 12),
        q_terminal_diag=fill(5.0, 12),
        r_input_diag=fill(0.1, 4),
        r_delta_diag=fill(0.2, 4),
    )
    return SHMPCProblem(
        Ad=Ad,
        Bd=Bd,
        Cd=Cd,
        weights=weights,
        max_horizon_steps=horizon_steps,
        solver=SHMPCSolverConfig(verbose=false, max_iter=200, regularization=1.0e-9),
    )
end

function toy_ref(H::Int)
    return SHMPCReference(
        y_ref=zeros(12, H),
        u_ref=zeros(4, H),
    )
end

function toy_bounds(H::Int; y_width::Float64=10.0)
    return shmpc_uniform_bounds(
        fill(-5.0, 4),
        fill(5.0, 4),
        fill(-2.0, 4),
        fill(2.0, 4),
        fill(-y_width, 12),
        fill(y_width, 12),
        H,
    )
end

function tube_cfg(; enabled=true, z=0.0, pos=0.0, vel=0.0, att=0.0, rate=0.0)
    return ForecastErrorTubeConfig(
        enabled=enabled,
        mode=enabled ? :fixed_tube : :off,
        source=:manual_envelope,
        static_bounds=(
            position_m=[pos, pos, z],
            velocity_mps=[vel, vel, vel],
            attitude_rad=[att, att, att],
            angular_rate_radps=[rate, rate, rate],
        ),
    )
end

@testset "forecast tube SHMPC utilities" begin
    H = 3
    problem = toy_forecast_problem(horizon_steps=H)
    x0 = fill(0.1, 12)
    u_prev = zeros(4)
    ky = zeros(4, 12)

    @testset "feature off is a no-op" begin
        bounds = toy_bounds(H)
        original = deepcopy(bounds)
        diag = apply_forecast_error_tightening!(
            bounds,
            tube_cfg(enabled=false),
            nothing,
            1,
            H;
            problem=problem,
            Ky=ky,
            terminal_steps=1,
        )
        @test !diag.enabled
        @test diag.commit_allowed
        @test bounds.u_min == original.u_min
        @test bounds.u_max == original.u_max
        @test bounds.du_min == original.du_min
        @test bounds.du_max == original.du_max
        @test bounds.y_min == original.y_min
        @test bounds.y_max == original.y_max
    end

    @testset "baseline solver feature off regression" begin
        ref = toy_ref(H)
        bounds_base = toy_bounds(H)
        bounds_off = toy_bounds(H)
        cache_base = SHMPCCache(problem=problem)
        cache_off = SHMPCCache(problem=problem)
        diag = apply_forecast_error_tightening!(
            bounds_off,
            tube_cfg(enabled=false),
            nothing,
            1,
            H;
            problem=problem,
            Ky=ky,
            terminal_steps=1,
        )
        @test !diag.enabled
        res_base = shmpc_solve!(cache_base, x0, u_prev, ref, bounds_base)
        res_off = shmpc_solve!(cache_off, x0, u_prev, ref, bounds_off)
        @test res_base.feasible
        @test res_off.feasible
        @test isapprox(res_off.u_sequence, res_base.u_sequence; atol=1.0e-8, rtol=1.0e-8)
        @test isapprox(res_off.y_sequence, res_base.y_sequence; atol=1.0e-8, rtol=1.0e-8)
    end

    @testset "zero forecast error preserves modified solve" begin
        ref = toy_ref(H)
        bounds_base = toy_bounds(H)
        bounds_zero = toy_bounds(H)
        cache_base = SHMPCModifiedCache(problem=problem)
        cache_zero = SHMPCModifiedCache(problem=problem)
        diag = apply_forecast_error_tightening!(
            bounds_zero,
            tube_cfg(enabled=true),
            nothing,
            1,
            H;
            problem=problem,
            Ky=ky,
            terminal_steps=1,
        )
        @test diag.enabled
        @test diag.commit_allowed
        res_base = shmpc_modified_solve!(cache_base, x0, u_prev, ref, bounds_base)
        res_zero = shmpc_modified_solve!(cache_zero, x0, u_prev, ref, bounds_zero)
        @test res_base.feasible
        @test res_zero.feasible
        @test isapprox(res_zero.u_sequence, res_base.u_sequence; atol=1.0e-8, rtol=1.0e-8)
        @test isapprox(res_zero.y_sequence, res_base.y_sequence; atol=1.0e-8, rtol=1.0e-8)
    end

    @testset "larger envelope never loosens constraints" begin
        small = toy_bounds(H)
        large = toy_bounds(H)
        small_diag = apply_forecast_error_tightening!(
            small,
            tube_cfg(enabled=true, z=0.05, pos=0.03, vel=0.02, att=0.001, rate=0.002),
            nothing,
            1,
            H;
            problem=problem,
            Ky=ky,
            terminal_steps=1,
        )
        large_diag = apply_forecast_error_tightening!(
            large,
            tube_cfg(enabled=true, z=0.20, pos=0.12, vel=0.08, att=0.004, rate=0.008),
            nothing,
            1,
            H;
            problem=problem,
            Ky=ky,
            terminal_steps=1,
        )
        @test forecast_tightening_monotone(small_diag, large_diag)
        @test all(large.y_min .>= small.y_min)
        @test all(large.y_max .<= small.y_max)
        @test all(large.u_min .>= small.u_min)
        @test all(large.u_max .<= small.u_max)
        @test all(large.du_min .>= small.du_min)
        @test all(large.du_max .<= small.du_max)
    end

    @testset "huge terminal envelope denies commit" begin
        bounds = toy_bounds(H; y_width=0.1)
        diag = apply_forecast_error_tightening!(
            bounds,
            tube_cfg(enabled=true, z=1.0, pos=1.0, vel=0.0, att=0.0, rate=0.0),
            nothing,
            1,
            H;
            problem=problem,
            Ky=ky,
            terminal_steps=1,
        )
        @test diag.terminal_set_empty
        @test !diag.commit_allowed
        @test diag.terminal_empty_step == H
    end

    @testset "time-varying tube returns propagated radii" begin
        bounds = toy_bounds(H)
        cfg = tube_cfg(enabled=true, z=0.02, pos=0.02, vel=0.01, att=0.001, rate=0.001)
        cfg.mode = :timevarying_tube
        diag = apply_forecast_error_tightening!(
            bounds,
            cfg,
            nothing,
            1,
            H;
            problem=problem,
            Ky=ky,
            terminal_steps=1,
        )
        @test diag.enabled
        @test diag.commit_allowed
        @test size(diag.output_radius) == (12, H)
        @test all(diag.output_radius .>= 0.0)
        @test maximum(diag.output_radius[4:6, :]) >= 0.02
    end

    @testset "time-varying tube rejects bad dimensions" begin
        bounds = toy_bounds(H)
        cfg = tube_cfg(enabled=true, z=0.02, pos=0.02)
        cfg.mode = :timevarying_tube
        @test_throws ErrorException apply_forecast_error_tightening!(
            bounds,
            cfg,
            nothing,
            1,
            H;
            problem=problem,
            Ky=zeros(3, 12),
            terminal_steps=1,
        )
    end
end

println("forecast tube SHMPC verification passed")
