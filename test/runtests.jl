using SyntheticEddyMethod
using Test
using HDF5
using KernelAbstractions



#@testset "VirtualBox" begin include("TestDrivers/driver_virtualbox.jl") end

include("learned_sem.jl")

@testset "Fluctuations" begin include("fluctuations_HIT.jl")
    fluctuations_test(0.1)
    fluctuations_test(0.01)
    fluctuations_test(0.05)
    fluctuations_test(0.01; s_fun = StepFunction())
    fluctuations_test(0.01; s_fun = TruncatedGaussianFunction())
    fluctuations_test(0.01; s_fun = DFSEMFunction(), DFSEM = true)
    test_div_null(1e-3)
end


include("MoserChannelDataUtils.jl")

# @testset "ReynoldsStress" begin include("TestDrivers/driver_reynoldsstress.jl") 
#     read_re_test()
#     test_anisotropic_reynolds()
# end 


# @testset "Utilities" begin include("TestDrivers/driver_utilities.jl") end


@testset "H5Export threading" begin
    Y = collect(range(0.0, 1.0; length=5))
    Z = collect(range(-0.5, 0.5; length=5))
    box = VirtualBox(Y, Z, 0.2)

    n_pts   = 20
    pts     = zeros(Float64, 3, n_pts)
    for i in 1:n_pts
        pts[2, i] = (i - 1) / (n_pts - 1)
    end

    n_steps = 4
    fname   = tempname() * ".h5"
    sample_timeVaryingH5!(fname, box, pts, 0.01, n_steps)

    h5open(fname, "r") do f
        @test size(f["coordinates"]) == (3, n_pts)
        @test size(f["times"])       == (n_steps,)
        @test size(f["data"])        == (3, n_pts, n_steps)
    end
    rm(fname)
end


@testset "KernelAbstractions CPU backend" begin
    Y = collect(range(0.0, 1.0; length=5))
    Z = collect(range(-0.5, 0.5; length=5))
    box = VirtualBox(Y, Z, 0.2)

    n_pts = 8
    pts   = zeros(Float64, 3, n_pts)
    for i in 1:n_pts
        pts[2, i] = (i - 1) / (n_pts - 1)
    end

    # Precompute mean velocities (host side)
    u_mean = zeros(Float64, 3, n_pts)
    for i in 1:n_pts
        mv = mean_velocity(box.mean_velocity, pts[1, i], pts[2, i], pts[3, i], box.t)
        u_mean[1, i] = mv[1];  u_mean[2, i] = mv[2];  u_mean[3, i] = mv[3]
    end

    vel_ka = zeros(Float64, 3, n_pts)
    compute_snapshot_ka!(
        vel_ka,
        box.eddies.positions,
        box.eddies.intensities,
        box.eddies.length_scales,
        pts,
        u_mean,
        box,
        KernelAbstractions.CPU(),
    )

    # Reference via compute_uSEM!
    u_buf   = zeros(3)
    vel_ref = zeros(Float64, 3, n_pts)
    for i in 1:n_pts
        compute_uSEM!(u_buf, view(pts, :, i), box)
        vel_ref[:, i] .= u_buf
    end

    @test vel_ka ≈ vel_ref
end