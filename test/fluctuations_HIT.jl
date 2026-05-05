using Test
using Statistics
using LinearAlgebra

function fluctuations_test(TI::Float64; Nt = 10000, s_fun = TentFunction() , DFSEM = false)
    σ = 0.1
    b = 5.0
    a = 0.0

    y = collect(a:0.1:b)
    z = collect(a:0.1:b)

    dt = 0.01
    U₀ = 1.0

    up = (U₀ * TI)^2

    R = [
        up  0.0 0.0
        0.0 up  0.0
        0.0 0.0 up
    ]

    mean_profile = ConstantMeanVelocity(U₀)
    reynolds_profile = ConstantReynoldsStress(R)

    box = VirtualBox(
        y,
        z,
        σ;
        shape_fun = DFSEM ? DFSEMFunction() : s_fun,
        mean_velocity = mean_profile,
        reynolds_stress = reynolds_profile,
    )

    point = [0.0, b / 2, b / 2]
    u = zeros(3)
    U = zeros(Nt, 3)

    if DFSEM
        compute_uDFSEM!(u, point, box)
    else
        compute_uSEM!(u, point, box)
    end

    @test u isa Vector{Float64}
    @test length(u) == 3

    @info "Convecting eddies for $Nt time steps"

    for i in 1:Nt
        if DFSEM
            compute_uDFSEM!(u, point, box)
        else
            compute_uSEM!(u, point, box)
        end

        U[i, :] .= u .- mean_velocity(mean_profile, point[1], point[2], point[3], box.t)

        convect_eddies!(box, dt)
    end


    s1 = std(U[:, 1])
    s2 = std(U[:, 2])
    s3 = std(U[:, 3])

    TI_computed = mean((s1, s2, s3)) / U₀

    @test isapprox(TI_computed, TI; rtol = 15e-2)

    # --- Allocation tests ---
    if DFSEM
        alloc_dfsem = @allocated compute_uDFSEM!(u, point, box)
        @test alloc_dfsem == 0
    else
         alloc_sem = @allocated compute_uSEM!(u, point, box)
        @test alloc_sem == 0
    end
   
    
    alloc_conv = @allocated convect_eddies!(box, dt)
    @test alloc_conv == 0

    return TI_computed
end

function test_div_null(tol = 0.1)
    σ = 0.1
    b = 5.0
    a = 0.0

    y = collect(a:0.1:b)
    z = collect(a:0.1:b)

    dt = 0.001
    U₀ = 1.0
    TI = 0.01

    up = (U₀ * TI)^2

    R = [
        up  0.0 0.0
        0.0 up  0.0
        0.0 0.0 up
    ]

    mean_profile = ConstantMeanVelocity(U₀)
    reynolds_profile = ConstantReynoldsStress(R)

    norm_div = 1.0
    iter = 0
    iter_max = 1000

    Vboxinfo = VirtualBox(
        y,
        z,
        σ;
        shape_fun = DFSEMFunction(),
        mean_velocity = mean_profile,
        reynolds_stress = reynolds_profile,
    )

    initialize_eddies!(Vboxinfo)

    while (norm_div > tol || isnan(norm_div)) && iter < iter_max
        

        dl = 1e-4

        points = (
            [0.0, b / 2, b / 2],
            [dl, b / 2, b / 2],
            [0.0, b / 2 + dl, b / 2],
            [0.0, b / 2, b / 2 + dl],
        )

        u0 = zeros(3)
        ux = zeros(3)
        uy = zeros(3)
        uz = zeros(3)

        compute_uDFSEM!(u0, points[1], Vboxinfo)
        compute_uDFSEM!(ux, points[2], Vboxinfo)
        compute_uDFSEM!(uy, points[3], Vboxinfo)
        compute_uDFSEM!(uz, points[4], Vboxinfo)

        dudx = (ux[1] - u0[1]) / dl
        dvdy = (uy[2] - u0[2]) / dl
        dwdz = (uz[3] - u0[3]) / dl

        grad_norm = norm((dudx, dvdy, dwdz))
        div_val = dudx + dvdy + dwdz

        norm_div = abs(div_val / grad_norm)

        convect_eddies!(Vboxinfo, dt)

        iter += 1
    end

    @info "iter = $iter for satisfying requirement $tol"
    @test norm_div < tol

    return norm_div
end