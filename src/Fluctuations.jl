"""
    compute_uSEM(vec_points::Vector{AbstractVector}, Eddies::Vector{SemEddy}, Vbinfo::VirtualBox, Re::Union{Matrix,Reynolds_stress_interpolator})

It computes the velocity fluctuations using the SEM. In order it computes
- Each j-eddy is convected of a distance dt⋅U₀ in the x direction
- The distance between each point and the centre of the eddy x - xⱼ
- It is normalised using σ for each direction
- qσ using the shape function and taking into account the intensity ϵᵢ in each direction
-  Reynolds stress and the Cholesky decomposition
- total contribution of the j-eddy

At the end the total contribution is rescaled by a factor B
"""
function compute_uSEM!(u, point, box)
    u[1] = 0
    u[2] = 0
    u[3] = 0

    pos = box.eddies.positions
    eps = box.eddies.intensities
    σ   = box.eddy_length_scales

    x1 = point[1]
    x2 = point[2]
    x3 = point[3]

    A = reynolds_stress_cholesky_decomp(box.reynolds_stress, x1, x2, x3, box.t)
    for i in axes(pos, 2)
        rk1 = x1 - pos[1, i]
        rk2 = x2 - pos[2, i]
        rk3 = x3 - pos[3, i]

        ξ1 = rk1 / σ[1]
        ξ2 = rk2 / σ[2]
        ξ3 = rk3 / σ[3]

        f = box.shape_fun(ξ1, ξ2, ξ3) 
        q1 = f * eps[1, i]
        q2 = f * eps[2, i]
        q3 = f * eps[3, i]

        u[1] +=  A[1,1] * q1 + A[1,2] * q2 + A[1,3] * q3
        u[2] +=  A[2,1] * q1 + A[2,2] * q2 + A[2,3] * q3
        u[3] +=  A[3,1] * q1 + A[3,2] * q2 + A[3,3] * q3
    end

    σ_mean = σ[1] * σ[2] * σ[3]
    B = sqrt(box.V_b / σ_mean) / sqrt(size(pos, 2))
    u[1] *= B
    u[2] *= B
    u[3] *= B
    u[1] += mean_velocity(box.mean_velocity, x1,x2,x3, box.t)
    return u
end

struct SemEddy
    xᵢ::SVector{3,Float64}
    ϵᵢ::SVector{3,Int8}
end
"""
    compute_fluct(vec_points::Vector{AbstractVector}, dt::Float64, Eddies::Vector{SemEddy}, U₀::Float64, Vbinfo::VirtualBox, Re::Union{Matrix,Reynolds_stress_interpolator}; DFSEM = false)

Compute the velocity fluctuations accordingly to the Reynolds Stress `Re`. It can be selected the DFSEM that impose also the divergence free condition.
"""
function compute_fluct(point::AbstractVector, T::Float64, Eddies::Vector{SemEddy}, U₀::Float64, Vbinfo::VirtualBox, Re::Union{Matrix,Reynolds_stress_interpolator}; DFSEM=false)

    #Convect Eddies
    if T > Vbinfo.T
        #@info "convecting eddies"
        dt = T-Vbinfo.T
        Eddies = map(ej -> convect_eddy(dt, ej, U₀, Vbinfo), Eddies)
        Vbinfo.T = T
    end

    if DFSEM
        U, Eddies = compute_uDFSEM(point, Eddies, Vbinfo, Re)
    else
        U, Eddies = compute_uSEM(point, Eddies, Vbinfo, Re)
    end

    # Add U₀, convective velocity, to the component in the x direction. Save the results back to U
    u_ =[U[1] + U₀, U[2], U[3]] 

    return u_
end

function compute_fluct(vec_points::Vector{AbstractVector}, dt::Float64, Eddies::Vector{SemEddy}, U₀::Float64, Vbinfo::VirtualBox, Re::Union{Matrix,Reynolds_stress_interpolator}; DFSEM=false)
    return map(x-> compute_fluct(x, dt, Eddies, U₀, Vbinfo, Re; DFSEM=DFSEM), vec_points)
end

### DFSEM


#Compute a vector for the left term of the DFSEM
function compute_RL(Re::Matrix{Float64})
    eig_vals, eig_vec = eigen(Re)
    ReL = eig_vec.*eig_vals'
    #compute k 
    k = compute_kp(eig_vals)
    map!(ev -> verify_real_sqrt(k, ev), eig_vals, eig_vals)

    #Obtaining a Vector
    ReL =  collect((sqrt.(2 .* (k .- eig_vals))' * eig_vec')')
    return ReL
end 

function verify_real_sqrt(k::Real, ev::Real)
    if k - ev < 0
        @warn "Cannot reproduce the exact Reynolds stress for this point: k - ev <0, reducing ev from $ev tp $(0.5.*k)"
        ev = 0.5 .* k
    end

    return ev
end

#Compute the left side vector of the cross product in DFSEM
function compute_α(RL::AbstractVector, epsi::Vector)
    alpha = RL .* epsi
    return alpha
end

#Compute turbulent kinetic energy from the Reynols stress extracting the trace
function compute_kp(Re::Matrix{Float64})
    k = 0.5 * tr(Re)
    return k
end

#Compute turbulent kinetic energy from the Reynols stress extracting the trace
function compute_kp(eig_val::AbstractVector)
    k = 0.5 * sum(eig_val)
    return k
end


#Compute the distance between a point and the centre of the eddy
function compute_rk(x::AbstractVector, xk::AbstractVector)
    vec_rk = x - xk

    return vec_rk
end


"""
    compute_uDFSEM(vec_points::Vector{AbstractVector}, Eddies::Vector{SemEddy}, Vbinfo::VirtualBox, Re::Union{Matrix,Reynolds_stress_interpolator})

    It computes the velocity fluctuations using the DFSEM. In order it computes
- Each j-eddy is convected of a distance dt⋅U₀ in the x direction
- The distance between each point and the centre of the eddy x - xⱼ
- It is normalised using σ for each direction, takes the norm
- qσ using the specifically designed shape function
- eigenvalues of Reynolds stress in principal axes and its eigenvectors
- a rotation from Local (principal axes) to Global coordinates system, based on eigenvectors of Reynolds stress tensor and the eddy intensity ϵᵢ
- total contribution of the j-eddy

At the end the total contribution is rescaled by a factor B
"""
function compute_uDFSEM(point::AbstractVector, Eddies::Vector{SemEddy}, Vbinfo::VirtualBox, Re::Union{Matrix,Reynolds_stress_interpolator})
    # @assert Vbinfo.σ[1] ==  Vbinfo.σ[2] 
    # @assert  Vbinfo.σ[1] == Vbinfo.σ[3]
    if Vbinfo.shape_fun != DFSEM_fun
        Vbinfo.shape_fun = DFSEM_fun
        println("Set the shape functions a DFSEM_fun")
    end
    # @assert Vbinfo.shape_fun == DFSEM_fun
    @assert typeof(Re) == Matrix{Float64} #Not supported point defined reynolds for DFSEM

    # σ = Vbinfo.σ[1]
    #Using improperly the create_vector_points function, just to intialize the contribution of the eddies
    vec_rk = map(E -> compute_rk(point, E.xᵢ), Eddies)
    #compute rk/σ
    rk_σ = map(x -> norm(x ./ Vbinfo.σ), vec_rk)

    #Compute qσ
    qσ = map(x -> DFSEM_fun(x), rk_σ)

    r_vec = map((qσk, rk_σk, vec_rkk) -> qσk / (rk_σk^3) .* (vec_rkk ./ Vbinfo.σ), qσ, rk_σ, vec_rk)


    ReL = compute_RL(Re)

    l_vec = map(E -> compute_α(ReL, E.ϵᵢ), Eddies)
    uk = map((r_x, l_x) -> cross(r_x, l_x), r_vec, l_vec)
    contribution = sum(uk)

    σ_mean3 = Vbinfo.σ[1] * Vbinfo.σ[2] * Vbinfo.σ[3]
    B = (15 * Vbinfo.V_b / (16 * pi * σ_mean3))^0.5

    return B .* (1 ./ (Vbinfo.N)^0.5) .* contribution, Eddies
end

#compute_uDFSEM function for vec_points::Vector{AbstractVector}
function compute_uDFSEM(vec_points::Vector{AbstractVector}, Eddies::Vector{SemEddy}, Vbinfo::VirtualBox, Re::Union{Matrix,Reynolds_stress_interpolator})
    return map(x-> compute_uDFSEM(x, Eddies, Vbinfo, Re), vec_points)
end