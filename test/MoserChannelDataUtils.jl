using Test
using LinearAlgebra

@testset "MoserChannelUtils" begin
    ChannelDataMoser = SyntheticEddyMethod.ChannelDataMoser

    @testset "metadata dictionaries" begin
        @test Set(keys(ChannelDataMoser)) ==
              Set(SyntheticEddyMethod.MOSER_CHANNEL_RETAU_IDS)

        for re_tau_id in SyntheticEddyMethod.MOSER_CHANNEL_RETAU_IDS
            @test haskey(ChannelDataMoser[re_tau_id], "Re_b")
            @test haskey(ChannelDataMoser[re_tau_id], "u_τ")
            @test haskey(ChannelDataMoser[re_tau_id], "nu")

            @test ChannelDataMoser[re_tau_id]["Re_b"] > 0
            @test ChannelDataMoser[re_tau_id]["u_τ"] > 0
            @test ChannelDataMoser[re_tau_id]["nu"] > 0
        end
    end

    @testset "mean filename and URL construction" begin
        @test moser_channel_mean_profile_filename(180) ==
              "LM_Channel_0180_mean_prof.dat"
        @test moser_channel_mean_profile_filename(550) ==
              "LM_Channel_0550_mean_prof.dat"
        @test moser_channel_mean_profile_filename(1000) ==
              "LM_Channel_1000_mean_prof.dat"
        @test moser_channel_mean_profile_filename(5200) ==
              "LM_Channel_5200_mean_prof.dat"

        @test moser_channel_mean_profile_url(1000) ==
              SyntheticEddyMethod.MOSER_CHANNEL_BASE_URL *
              "/LM_Channel_1000_mean_prof.dat"

        @test_throws ErrorException moser_channel_mean_profile_filename(999)
    end

    @testset "Reynolds-stress filename and URL construction" begin
        @test moser_channel_reynolds_stress_filename(180) ==
              "LM_Channel_0180_vel_fluc_prof.dat"
        @test moser_channel_reynolds_stress_filename(550) ==
              "LM_Channel_0550_vel_fluc_prof.dat"
        @test moser_channel_reynolds_stress_filename(1000) ==
              "LM_Channel_1000_vel_fluc_prof.dat"
        @test moser_channel_reynolds_stress_filename(5200) ==
              "LM_Channel_5200_vel_fluc_prof.dat"

        @test moser_channel_reynolds_stress_url(1000) ==
              SyntheticEddyMethod.MOSER_CHANNEL_BASE_URL *
              "/LM_Channel_1000_vel_fluc_prof.dat"

        @test_throws ErrorException moser_channel_reynolds_stress_filename(999)
    end

    @testset "load Moser channel mean profile from local file" begin
        mktempdir() do dir
            filepath = joinpath(dir, moser_channel_mean_profile_filename(1000))

            open(filepath, "w") do io
                write(io, """
                % Mock Moser channel profile
                % y/delta y+ Umean/u_tau dUmean/dy
                0.0 0.0 0.0 0.0
                0.5 500.0 18.0 1.0
                1.0 1000.0 20.0 0.0
                """)
            end

            profile_plus = load_moser_channel_profile(
                re_tau_id = 1000,
                cache_directory = dir,
                velocity_scaling = :plus,
            )

            @test profile_plus(1.0) ≈ 0.0
            @test profile_plus(0.0) ≈ 20.0
            @test profile_plus(-1.0) ≈ 0.0
            @test profile_plus(0.5) ≈ 18.0
            @test profile_plus(-0.5) ≈ 18.0

            profile_physical = load_moser_channel_profile(
                re_tau_id = 1000,
                cache_directory = dir,
                velocity_scaling = :physical,
            )

            uτ = ChannelDataMoser[1000]["u_τ"]

            @test profile_physical(1.0) ≈ 0.0
            @test profile_physical(0.0) ≈ uτ * 20.0
            @test profile_physical(0.5) ≈ uτ * 18.0
            @test profile_physical(-0.5) ≈ uτ * 18.0
        end
    end

    @testset "load Moser channel mean profile with non-unit delta" begin
        mktempdir() do dir
            filepath = joinpath(dir, moser_channel_mean_profile_filename(180))

            open(filepath, "w") do io
                write(io, """
                % Mock Moser channel profile
                0.0 0.0 0.0
                0.5 90.0 10.0
                1.0 180.0 15.0
                """)
            end

            profile = load_moser_channel_profile(
                re_tau_id = 180,
                cache_directory = dir,
                delta = 2.0,
                velocity_scaling = :plus,
            )

            @test profile(2.0) ≈ 0.0
            @test profile(-2.0) ≈ 0.0
            @test profile(0.0) ≈ 15.0
            @test profile(1.0) ≈ 10.0
            @test profile(-1.0) ≈ 10.0
        end
    end

    @testset "invalid mean profile options" begin
        mktempdir() do dir
            filepath = joinpath(dir, moser_channel_mean_profile_filename(1000))

            open(filepath, "w") do io
                write(io, """
                0.0 0.0 0.0
                1.0 1000.0 20.0
                """)
            end

            @test_throws ErrorException load_moser_channel_profile(
                re_tau_id = 1000,
                cache_directory = dir,
                velocity_scaling = :nonsense,
            )
        end
    end
end

@testset "InterpolatedChannelReynoldsStressTensor" begin
    @testset "constructor" begin
        y = [0.0, 0.5, 1.0]
        values = [
            0.0 0.0 0.0  0.0 0.0 0.0
            4.0 2.0 3.0 -1.0 0.1 0.2
            2.0 1.0 1.5  0.0 0.0 0.0
        ]

        model = InterpolatedChannelReynoldsStressTensor(1.0, y, values)

        @test model.y == y
        @test model.values == values
        @test size(model.values) == (3, 6)
        @test size(model.tensor) == (3, 3)
        @test size(model.A) == (3, 3)
        @test length(model.ReL) == 3
        @test model.delta === 1.0
    end

    @testset "tensor interpolation and symmetry" begin
        y = [0.0, 0.5, 1.0]
        values = [
            0.0 0.0 0.0  0.0 0.0 0.0
            4.0 2.0 3.0 -1.0 0.1 0.2
            2.0 1.0 1.5  0.0 0.0 0.0
        ]

        model = InterpolatedChannelReynoldsStressTensor(1.0, y, values)

        R_upper = reynolds_stress_tensor(model, 0.0, 0.5, 0.0, 0.0)

        @test R_upper[1, 1] ≈ 4.0
        @test R_upper[2, 2] ≈ 2.0
        @test R_upper[3, 3] ≈ 3.0
        @test R_upper[1, 2] ≈ -1.0
        @test R_upper[2, 1] ≈ -1.0
        @test R_upper[1, 3] ≈ 0.1
        @test R_upper[3, 1] ≈ 0.1
        @test R_upper[2, 3] ≈ 0.2
        @test R_upper[3, 2] ≈ 0.2

        R_lower = reynolds_stress_tensor(model, 0.0, -0.5, 0.0, 0.0)

        @test R_lower[1, 1] ≈ 4.0
        @test R_lower[2, 2] ≈ 2.0
        @test R_lower[3, 3] ≈ 3.0
        @test R_lower[1, 2] ≈ 1.0
        @test R_lower[2, 1] ≈ 1.0
        @test R_lower[1, 3] ≈ 0.1
        @test R_lower[3, 1] ≈ 0.1
        @test R_lower[2, 3] ≈ -0.2
        @test R_lower[3, 2] ≈ -0.2

        @test R_upper === model.tensor
        @test R_lower === model.tensor
    end

    @testset "linear interpolation between tabulated points" begin
        y = [0.0, 0.5, 1.0]
        values = [
            0.0 0.0 0.0  0.0 0.0 0.0
            4.0 2.0 3.0 -1.0 0.1 0.2
            2.0 1.0 1.5  0.0 0.0 0.0
        ]

        model = InterpolatedChannelReynoldsStressTensor(1.0, y, values)

        R = reynolds_stress_tensor(model, 0.0, 0.75, 0.0, 0.0)

        @test R[1, 1] ≈ 2.0
        @test R[2, 2] ≈ 1.0
        @test R[3, 3] ≈ 1.5
        @test R[1, 2] ≈ -0.5
        @test R[1, 3] ≈ 0.05
        @test R[2, 3] ≈ 0.1
    end

    @testset "centerline and walls" begin
        y = [0.0, 0.5, 1.0]
        values = [
            0.0 0.0 0.0  0.0 0.0 0.0
            4.0 2.0 3.0 -1.0 0.1 0.2
            2.0 1.0 1.5  0.0 0.0 0.0
        ]

        model = InterpolatedChannelReynoldsStressTensor(1.0, y, values)

        R_center = reynolds_stress_tensor(model, 0.0, 0.0, 0.0, 0.0)
        @test R_center[1, 1] ≈ 2.0
        @test R_center[2, 2] ≈ 1.0
        @test R_center[3, 3] ≈ 1.5
        @test R_center[1, 2] ≈ 0.0
        @test R_center[2, 3] ≈ 0.0

        R_wall = reynolds_stress_tensor(model, 0.0, 1.0, 0.0, 0.0)
        @test R_wall[1, 1] ≈ 0.0
        @test R_wall[2, 2] ≈ 0.0
        @test R_wall[3, 3] ≈ 0.0
        @test R_wall[1, 2] ≈ 0.0
    end

    @testset "non-unit delta" begin
        y = [0.0, 0.5, 1.0]
        values = [
            0.0 0.0 0.0  0.0 0.0 0.0
            4.0 2.0 3.0 -1.0 0.1 0.2
            2.0 1.0 1.5  0.0 0.0 0.0
        ]

        model = InterpolatedChannelReynoldsStressTensor(2.0, y, values)

        R_mid = reynolds_stress_tensor(model, 0.0, 1.0, 0.0, 0.0)
        @test R_mid[1, 1] ≈ 4.0
        @test R_mid[1, 2] ≈ -1.0

        R_center = reynolds_stress_tensor(model, 0.0, 0.0, 0.0, 0.0)
        @test R_center[1, 1] ≈ 2.0

        R_wall = reynolds_stress_tensor(model, 0.0, 2.0, 0.0, 0.0)
        @test R_wall[1, 1] ≈ 0.0
    end

    @testset "left vector accessor reuses storage" begin
        y = [0.0, 0.5, 1.0]
        values = [
            0.0 0.0 0.0  0.0 0.0 0.0
            4.0 2.0 3.0 -1.0 0.1 0.2
            2.0 1.0 1.5  0.0 0.0 0.0
        ]

        model = InterpolatedChannelReynoldsStressTensor(1.0, y, values)

        ReL1 = reynolds_stress_left_vector(model, 0.0, 0.5, 0.0, 0.0)
        ReL2 = reynolds_stress_left_vector(model, 0.0, -0.5, 0.0, 0.0)

        @test ReL1 === model.ReL
        @test ReL2 === model.ReL
        @test length(ReL1) == 3
    end

    @testset "cholesky accessor reuses storage" begin
        y = [0.0, 0.5, 1.0]

        values = [
            1.0 1.0 1.0 0.0 0.0 0.0
            4.0 3.0 2.0 0.2 0.1 0.1
            5.0 4.0 3.0 0.0 0.0 0.0
        ]

        model = InterpolatedChannelReynoldsStressTensor(1.0, y, values)

        A1 = reynolds_stress_cholesky_decomp(model, 0.0, 0.5, 0.0, 0.0)
        A2 = reynolds_stress_cholesky_decomp(model, 0.0, -0.5, 0.0, 0.0)

        @test A1 === model.A
        @test A2 === model.A
        @test size(A1) == (3, 3)
        @test all(isfinite, A1)
    end

    @testset "loader from local mock file" begin
        mktempdir() do dir
            filepath = joinpath(dir, moser_channel_reynolds_stress_filename(1000))

            open(filepath, "w") do io
                write(io, """
                % Mock Moser velocity fluctuation profile
                % y/delta y+ uu vv ww uv uw vw k
                0.0 0.0    0.0 0.0 0.0  0.0 0.0 0.0 0.0
                0.5 500.0  4.0 2.0 3.0 -1.0 0.1 0.2 4.5
                1.0 1000.0 2.0 1.0 1.5  0.0 0.0 0.0 2.25
                """)
            end

            model = load_moser_channel_reynolds_stress_tensor(
                re_tau_id = 1000,
                cache_directory = dir,
                velocity_scaling = :plus,
            )

            R = reynolds_stress_tensor(model, 0.0, 0.5, 0.0, 0.0)

            @test R[1, 1] ≈ 4.0
            @test R[2, 2] ≈ 2.0
            @test R[3, 3] ≈ 3.0
            @test R[1, 2] ≈ -1.0
            @test R[1, 3] ≈ 0.1
            @test R[2, 3] ≈ 0.2
        end
    end

    @testset "loader physical scaling" begin
        mktempdir() do dir
            filepath = joinpath(dir, moser_channel_reynolds_stress_filename(180))

            open(filepath, "w") do io
                write(io, """
                0.0 0.0   0.0 0.0 0.0 0.0 0.0 0.0 0.0
                1.0 180.0 4.0 2.0 3.0 1.0 0.0 0.0 4.5
                """)
            end

            model = load_moser_channel_reynolds_stress_tensor(
                re_tau_id = 180,
                cache_directory = dir,
                velocity_scaling = :physical,
            )

            uτ = ChannelDataMoser[180]["u_τ"]
            R = reynolds_stress_tensor(model, 0.0, 0.0, 0.0, 0.0)

            @test R[1, 1] ≈ uτ^2 * 4.0
            @test R[2, 2] ≈ uτ^2 * 2.0
            @test R[3, 3] ≈ uτ^2 * 3.0
            @test R[1, 2] ≈ uτ^2 * 0.0
            @test R[1, 3] ≈ uτ^2 * 0.0
            @test R[2, 3] ≈ uτ^2 * 0.0


            R = reynolds_stress_tensor(model, 0.0, 0.5, 0.0, 0.0)
            @test R[1, 2] ≈ uτ^2 * 0.5
        end
    end

    @testset "invalid Reynolds-stress input" begin
        y = [0.0, 0.5, 1.0]

        values_wrong_columns = ones(3, 5)
        @test_throws AssertionError InterpolatedChannelReynoldsStressTensor(
            1.0, y, values_wrong_columns,
        )

        values_wrong_rows = ones(2, 6)
        @test_throws AssertionError InterpolatedChannelReynoldsStressTensor(
            1.0, y, values_wrong_rows,
        )

        y_unsorted = [0.0, 1.0, 0.5]
        values = ones(3, 6)
        @test_throws AssertionError InterpolatedChannelReynoldsStressTensor(
            1.0, y_unsorted, values,
        )
    end
end