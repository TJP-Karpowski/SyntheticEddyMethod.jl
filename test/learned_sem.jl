using Test
using SyntheticEddyMethod
using Zygote
using ComponentArrays
using Random
using StaticArrays
using LinearAlgebra

@testset "Learned SEM" begin

    rng = Xoshiro(7)
    T   = Float64

    # Tiny domain and network for fast tests
    Y  = collect(range(-1.0, 1.0, 10))
    Z  = collect(range(-π, π, 10))
    δ  = 1.0
    u_rms = 0.05
    R_iso = ConstantReynoldsStress(T[u_rms^2 0 0; 0 u_rms^2 0; 0 0 u_rms^2])
    mv    = ConstantMeanVelocity(T(1.0))

    box, ps, st = LearnedSEMBox(Y, Z, δ;
                                 N_eddies=12, hidden=8,
                                 mean_velocity=mv, reynolds_stress=R_iso,
                                 rng=Xoshiro(1))

    # -----------------------------------------------------------------------
    @testset "LearnedEddies struct" begin
        e = box.eddies
        @test e isa LearnedEddies{T}
        @test size(e.positions)  == (3, 12)
        @test size(e.amplitudes) == (3, 12)
        @test size(e.scales)     == (3, 12)
        @test all(isfinite, e.positions)
        @test all(isfinite, e.amplitudes)
        @test all(>(0), e.scales)
    end

    # -----------------------------------------------------------------------
    @testset "LearnedSEMBox constructor" begin
        @test ps isa ComponentArray
        @test haskey(ps, :adv)
        @test haskey(ps, :init)
        @test length(ps) > 0
        @test eltype(ps) == T        # parameters must be Float64, not Float32
        @test box.δ == δ
    end

    # -----------------------------------------------------------------------
    @testset "compute_u_lsem" begin
        x_pt = SVector{3,T}(0.0, 0.3, 0.0)
        u = compute_u_lsem(x_pt, box.eddies.positions, box.eddies.amplitudes, box.eddies.scales)
        @test u isa SVector{3,T}
        @test length(u) == 3
        @test all(isfinite, u)
    end

    # -----------------------------------------------------------------------
    @testset "divergence_lsem" begin
        x_pt = SVector{3,T}(0.0, 0.3, 0.0)
        div0 = divergence_lsem(x_pt, box.eddies.positions, box.eddies.amplitudes, box.eddies.scales)
        @test div0 isa T
        @test isfinite(div0)
    end

    # -----------------------------------------------------------------------
    @testset "Zygote gradients" begin
        x_pt = SVector{3,T}(0.0, 0.2, 0.1)

        # gradient through compute_u_lsem w.r.t. amplitudes
        val1, grads1 = Zygote.withgradient(box.eddies.amplitudes) do amp
            u = compute_u_lsem(x_pt, box.eddies.positions, amp, box.eddies.scales)
            sum(u)
        end
        @test isfinite(val1)
        @test grads1[1] !== nothing
        @test norm(grads1[1]) > 0

        # gradient through divergence_lsem w.r.t. amplitudes
        val2, grads2 = Zygote.withgradient(box.eddies.amplitudes) do amp
            divergence_lsem(x_pt, box.eddies.positions, amp, box.eddies.scales)
        end
        @test isfinite(val2)
        @test norm(grads2[1]) > 0

        # gradient through a 3-step rollout w.r.t. network parameters
        inlet_pts = zeros(T, 3, 8)
        inlet_pts[2, :] = range(-0.8, 0.8, 8)
        noise = presample_noise(Xoshiro(42), length(box.eddies), 3, T)

        val3, grads3 = Zygote.withgradient(ps) do ps_
            u_s, _ = rollout_lsem(box, ps_, st, inlet_pts, T(0.05), 3, noise)
            total = zero(T)
            for t in 1:3, j in 1:8
                total += sum(u_s[t][j])
            end
            total
        end
        @test isfinite(val3)
        @test norm(grads3[1].adv)  > 0
        @test norm(grads3[1].init) > 0
    end

    # -----------------------------------------------------------------------
    @testset "presample_noise" begin
        n  = presample_noise(rng, 12, 5, T)
        @test length(n) == 5
        @test size(n[1].noise_a) == (3, 12)
        @test size(n[1].noise_σ) == (3, 12)
        @test length(n[1].y_rand) == 12
        @test eltype(n[1].noise_a) == T
    end

    # -----------------------------------------------------------------------
    @testset "rollout_lsem" begin
        inlet_pts = zeros(T, 3, 6)
        inlet_pts[2, :] = range(-0.8, 0.8, 6)
        noise = presample_noise(Xoshiro(10), length(box.eddies), 5, T)
        u_series, (pos_f, amp_f, scl_f) = rollout_lsem(box, ps, st, inlet_pts, T(0.02), 5, noise)

        @test length(u_series) == 5
        @test length(u_series[1]) == 6
        @test u_series[1][1] isa SVector{3,T}
        @test all(isfinite(u_series[t][j][i]) for t in 1:5, j in 1:6, i in 1:3)
        @test size(pos_f)  == (3, 12)
        @test size(amp_f)  == (3, 12)
        @test size(scl_f)  == (3, 12)
        @test all(isfinite, pos_f)
        @test all(>(0), scl_f)
    end

    # -----------------------------------------------------------------------
    @testset "Loss types" begin
        inlet_pts = zeros(T, 3, 6)
        inlet_pts[2, :] = range(-0.8, 0.8, 6)
        noise = presample_noise(Xoshiro(20), length(box.eddies), 4, T)
        u_s, _ = rollout_lsem(box, ps, st, inlet_pts, T(0.02), 4, noise)

        div_pts = zeros(T, 3, 5)
        div_pts[2, :] = range(-0.5, 0.5, 5)

        rs_loss  = ReynoldsStressLoss(R_iso, range(-0.5, 0.5, 5); weight=1.0)
        rs_tight = ReynoldsStressLoss(R_iso, range(-0.5, 0.5, 5); weight=1.0, sigma_match=0.1)
        div_loss = DivergenceFreeLoss(div_pts; weight=0.1)
        mv_loss  = MeanVelocityLoss(mv, range(-0.5, 0.5, 5); weight=0.5)

        lrs  = eval_loss(rs_loss,  u_s, inlet_pts, box.eddies.positions, box.eddies.amplitudes, box.eddies.scales, box)
        ldiv = eval_loss(div_loss, u_s, inlet_pts, box.eddies.positions, box.eddies.amplitudes, box.eddies.scales, box)
        lmv  = eval_loss(mv_loss,  u_s, inlet_pts, box.eddies.positions, box.eddies.amplitudes, box.eddies.scales, box)
        ltot = total_loss([rs_loss, div_loss, mv_loss], u_s, inlet_pts,
                          box.eddies.positions, box.eddies.amplitudes, box.eddies.scales, box)

        ltight = eval_loss(rs_tight, u_s, inlet_pts, box.eddies.positions, box.eddies.amplitudes, box.eddies.scales, box)

        @test isfinite(lrs)   && lrs   >= 0
        @test isfinite(ldiv)  && ldiv  >= 0
        @test isfinite(lmv)   && lmv   >= 0
        @test isfinite(ltight) && ltight >= 0
        # tight sigma_match (0.1 half-width) still finds points since inlet spans [-0.8,0.8]
        # and y_eval spans [-0.5,0.5] with spacing 0.25 — each target has ≥1 inlet point within 0.1
        @test ltot ≈ 1.0*lrs + 0.1*ldiv + 0.5*lmv
    end

    # -----------------------------------------------------------------------
    @testset "train_lsem! runs and updates parameters" begin
        inlet_pts = zeros(T, 3, 8)
        inlet_pts[2, :] = range(-0.8, 0.8, 8)

        div_pts = zeros(T, 3, 5)
        div_pts[2, :] = range(-0.4, 0.4, 5)

        losses = AbstractSEMLoss[
            ReynoldsStressLoss(R_iso, range(-0.5, 0.5, 4); weight=1.0),
            DivergenceFreeLoss(div_pts; weight=0.05),
        ]

        ps0 = copy(ps)
        ps_trained = train_lsem!(box, copy(ps), st, losses, inlet_pts;
                                  dt=T(0.05), T_sim=4, epochs=3, lr=1e-3)

        @test ps_trained isa ComponentArray
        @test haskey(ps_trained, :adv)
        @test haskey(ps_trained, :init)
        # parameters must have changed after gradient steps
        @test norm(ps_trained.adv .- ps0.adv) > 0
    end

    # -----------------------------------------------------------------------
    @testset "convect_eddies_lsem! (inference path)" begin
        box2, ps2, st2 = LearnedSEMBox(Y, Z, δ; N_eddies=10, hidden=8,
                                        mean_velocity=mv, reynolds_stress=R_iso,
                                        rng=Xoshiro(5))
        pos_before = copy(box2.eddies.positions)
        st2_new = convect_eddies_lsem!(box2, ps2, st2, 0.05)
        @test st2_new isa NamedTuple
        @test pos_before != box2.eddies.positions
    end

    # -----------------------------------------------------------------------
    @testset "compute_u_lsem_batched matches scalar loop" begin
        pts = zeros(T, 3, 8)
        pts[2, :] = range(-0.8, 0.8, 8)
        pos = box.eddies.positions
        amp = box.eddies.amplitudes
        scl = box.eddies.scales

        # Batched result
        vel_batched = compute_u_lsem_batched(pts, pos, amp, scl)   # 3×8
        @test vel_batched isa Matrix{T}
        @test size(vel_batched) == (3, 8)

        # Reference: scalar loop
        vel_ref = zeros(T, 3, 8)
        for j in 1:8
            u = compute_u_lsem(SVector{3,T}(pts[1,j], pts[2,j], pts[3,j]), pos, amp, scl)
            vel_ref[:, j] .= u
        end

        @test vel_batched ≈ vel_ref  # should match to machine epsilon

        # Gradient flows through batched form
        val, g = Zygote.withgradient(amp) do a
            sum(compute_u_lsem_batched(pts, pos, a, scl))
        end
        @test isfinite(val)
        @test g[1] !== nothing
        @test norm(g[1]) > 0
    end

    # -----------------------------------------------------------------------
    @testset "divergence_lsem_batched matches scalar loop" begin
        pts = zeros(T, 3, 5)
        pts[2, :] = range(-0.5, 0.5, 5)
        pos = box.eddies.positions
        amp = box.eddies.amplitudes
        scl = box.eddies.scales

        div_batched = divergence_lsem_batched(pts, pos, amp, scl)  # length 5
        @test length(div_batched) == 5
        @test all(isfinite, div_batched)

        for j in 1:5
            ref = divergence_lsem(SVector{3,T}(pts[1,j], pts[2,j], pts[3,j]), pos, amp, scl)
            @test div_batched[j] ≈ ref
        end
    end

    # -----------------------------------------------------------------------
    @testset "multi-scale LearnedSEMBox" begin
        box_ms, _, _ = LearnedSEMBox(Y, Z, δ;
                                      N_eddies=20, hidden=8,
                                      n_scales=3, σ_min=T(0.05), σ_max=T(0.4),
                                      mean_velocity=mv, reynolds_stress=R_iso,
                                      rng=Xoshiro(99))
        scl = box_ms.eddies.scales
        @test size(scl) == (3, 20)
        @test all(>(0), scl)
        # With 3 scale levels the scale values should not all be identical
        @test length(unique(round.(scl[1,:], digits=6))) > 1
    end

end
