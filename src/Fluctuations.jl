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
    length_scales   = box.eddies.length_scales

    x1 = point[1]
    x2 = point[2]
    x3 = point[3]

    A = reynolds_stress_cholesky_decomp(box.reynolds_stress, x1, x2, x3, box.t)
    for i in axes(pos, 2)
        rk1 = x1 - pos[1, i]
        rk2 = x2 - pos[2, i]
        rk3 = x3 - pos[3, i]

        ξ1 = rk1 / length_scales[1, i]
        ξ2 = rk2 / length_scales[2, i]
        ξ3 = rk3 / length_scales[3, i]

        f = box.shape_fun(ξ1, ξ2, ξ3) 
        q1 = f * eps[1, i]
        q2 = f * eps[2, i]
        q3 = f * eps[3, i]

        u[1] +=  A[1,1] * q1 + A[1,2] * q2 + A[1,3] * q3
        u[2] +=  A[2,1] * q1 + A[2,2] * q2 + A[2,3] * q3
        u[3] +=  A[3,1] * q1 + A[3,2] * q2 + A[3,3] * q3
    end
    
    B  = box.B
    mv = mean_velocity(box.mean_velocity, x1, x2, x3, box.t)
    u[1] = B * u[1] + mv[1]
    u[2] = B * u[2] + mv[2]
    u[3] = B * u[3] + mv[3]
    return u
end


### DFSEM
function compute_uDFSEM!(u, point, box)
    u[1] = 0
    u[2] = 0
    u[3] = 0

    pos = box.eddies.positions
    eps = box.eddies.intensities
    length_scales   = box.eddies.length_scales

    x1 = point[1]
    x2 = point[2]
    x3 = point[3]

    reynolds_stress_left_vector!(box.reynolds_stress, x1, x2, x3, box.t)

    

    for i in axes(pos, 2)
        rk1 = x1 - pos[1, i]
        rk2 = x2 - pos[2, i]
        rk3 = x3 - pos[3, i]

        ξ1 = rk1 / length_scales[1, i]
        ξ2 = rk2 / length_scales[2, i]
        ξ3 = rk3 / length_scales[3, i]

        rnorm = sqrt(ξ1^2 + ξ2^2 + ξ3^2)

        if rnorm > 0
            q = DFSEM_fun(rnorm)
            fac = q / rnorm^3

            r1 = fac * ξ1
            r2 = fac * ξ2
            r3 = fac * ξ3

            e1 = eps[1, i]
            e2 = eps[2, i]
            e3 = eps[3, i]

            # l = ReL .* eps[:, i]
            l1 = box.reynolds_stress.ReL[1] * e1
            l2 = box.reynolds_stress.ReL[2] * e2
            l3 = box.reynolds_stress.ReL[3] * e3

            # u += cross(r, l)
            u[1] += r2 * l3 - r3 * l2
            u[2] += r3 * l1 - r1 * l3
            u[3] += r1 * l2 - r2 * l1
        end
    end

    # DFSEM normalization differs from SEM by the factor sqrt(15/(16π))
    B  = box.B * sqrt(eltype(pos)(15) / (16 * eltype(pos)(π)))
    mv = mean_velocity(box.mean_velocity, x1, x2, x3, box.t)
    u[1] = B * u[1] + mv[1]
    u[2] = B * u[2] + mv[2]
    u[3] = B * u[3] + mv[3]

    return u
end

