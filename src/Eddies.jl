"""
    AbstractEddy

Abstract type defining an Eddy object.
"""
abstract type AbstractEddies end

"""
    SEMEddies

It identify the properties of the eddies used in the SEM method.\\
 - positions::AbstractMatrix : Eddy's position in the computational box as 3xN Matrix
 - intensities::AbstractMatrix{Int8}  : Eddy's intensity (+1 or -1) in [x,y,z]
"""
struct SEMEddies{T, PT<:AbstractMatrix{T}, IT<:AbstractMatrix{Int8}} <: AbstractEddies
    positions::PT
    intensities::IT
end


function SEMEddies(N::Integer, ::Type{T}=Float64) where {T}
    positions   = Matrix{T}(undef, 3, N)
    intensities = Matrix{Int8}(undef, 3, N)
    return SEMEddies{T, typeof(positions), typeof(intensities)}(positions, intensities)
end
Base.length(eddies::SEMEddies) = size(eddies.positions, 2)
Base.eachindex(eddies::SEMEddies) = axes(eddies.positions, 2)
"""
    VirtualBox

Virtual Volume box where the eddies are created.
 - eddy_length_scales::SVector{3,T} : 3 elements vector, to have different σ in different directions
 - t::T : current time
 - shape_fun::SF : shape function
 - V_b::T : volume of the virtual box
 - x_lim::NTuple{2,T} : limits in x direction (start, end)
 - y_lim::NTuple{2,T} : limits in y direction (start, end)
 - z_lim::NTuple{2,T} : limits in z direction (start, end)
 - eddies::ED : eddies in the box
 - rng::RNG : random number generator
 - mean_velocity::MV : mean velocity
 - reynolds_stress::RS : Reynolds stress
"""
mutable struct VirtualBox{
    T,
    RNG<:AbstractRNG,
    SF<:AbstractShapeFunction,
    ED<:AbstractEddies,
    MV<:AbstractMeanVelocity,
    RS<:AbstractReynoldsStress
}
    eddy_length_scales::SVector{3,T}
    t::T
    shape_fun::SF
    V_b::T
    x_lim::NTuple{2,T}
    y_lim::NTuple{2,T}
    z_lim::NTuple{2,T}
    eddies::ED
    rng::RNG
    mean_velocity::MV
    reynolds_stress::RS
end
#Virtual Box constructor
"""
If not specified, in the x direction the dimension in from -σ to + σ
"""
function VirtualBox(
    Y::AbstractVector{T},
    Z::AbstractVector{T},
    σ::T;
    shape_fun = TentFunction(),
    rng = Xoshiro(1234),
    mean_velocity = ConstantMeanVelocity(one(T)),
    reynolds_stress = nothing,
) where {T<:Real}
    X = T[zero(T)]
    return VirtualBox(X, Y, Z, σ;
                      shape_fun=shape_fun,
                      rng=rng,
                      mean_velocity=mean_velocity,
                      reynolds_stress=reynolds_stress)
end

function VirtualBox(
    X::AbstractVector{T},
    Y::AbstractVector{T},
    Z::AbstractVector{T},
    σ::T;
    shape_fun = TentFunction(),
    rng = Xoshiro(1234),
    mean_velocity = ConstantMeanVelocity(one(T)),
    reynolds_stress = nothing,
) where {T<:Real}
    σvec = SVector{3,T}(σ, σ, σ)
    return VirtualBox(X, Y, Z, σvec;
                      shape_fun=shape_fun,
                      rng=rng,
                      mean_velocity=mean_velocity,
                      reynolds_stress=reynolds_stress)
end

function VirtualBox(
    X::AbstractVector{T},
    Y::AbstractVector{T},
    Z::AbstractVector{T},
    σ::SVector{3,T};
    shape_fun = TentFunction(),
    rng = Xoshiro(1234),
    mean_velocity = ConstantMeanVelocity(one(T)),
    reynolds_stress = nothing,
) where {T<:Real}

    x_lim = (X[begin] - σ[1], X[end] + σ[1])
    y_lim = (Y[begin] - σ[2], Y[end] + σ[2])
    z_lim = (Z[begin] - σ[3], Z[end] + σ[3])

    S_p = (y_lim[2] - y_lim[1]) *
          (z_lim[2] - z_lim[1]) *
          ((x_lim[2] - x_lim[1]) / (2 * σ[1]))

    S_s = σ[2] * σ[3]
    N   = Int(round(S_p / S_s))

    V_b = (x_lim[2] - x_lim[1]) *
          (y_lim[2] - y_lim[1]) *
          (z_lim[2] - z_lim[1])

    eddies = SEMEddies(N, T)

    if reynolds_stress === nothing
        # placeholder identity-based default; probably replaced in higher-level constructor
        Re = Matrix{T}(I, 3, 3)
        reynolds_stress = ConstantReynoldsStress(Re)
    end

    box = VirtualBox{
        T,
        typeof(rng),
        typeof(shape_fun),
        typeof(eddies),
        typeof(mean_velocity),
        typeof(reynolds_stress)
    }(
        σ,
        zero(T),
        shape_fun,
        V_b,
        x_lim,
        y_lim,
        z_lim,
        eddies,
        rng,
        mean_velocity,
        reynolds_stress,
    )
    initialize_eddies!(box)
    return box
end


function VirtualBox(
    X::AbstractVector{T},
    Y::AbstractVector{T},
    Z::AbstractVector{T},
    σ::SVector{3,T},
    U0::T,
    TI::T;
    turbulence_type = :hom_is,
    shape_fun = TentFunction(),
    rng = Xoshiro(1234),
) where {T<:Real}

    mean_velocity = ConstantMeanVelocity(U0)

    reynolds_stress =
        if turbulence_type == :hom_is
            u_p = (U0 * TI)^2
            ConstantReynoldsStress(T[u_p 0   0;
                                     0   u_p 0;
                                     0   0   u_p])
        else
            error("Only turbulence_type = :hom_is is currently supported")
        end

    box = VirtualBox(X, Y, Z, σ;
                     shape_fun=shape_fun,
                     rng=rng,
                     mean_velocity=mean_velocity,
                     reynolds_stress=reynolds_stress)

    initialize_eddies!(box)
    return box
end



"""
    initialize_eddies(Vbinfo::VirtualBox)

Initialize Eddy position and intensity
"""
function initialize_eddies!(box::VirtualBox)
    pos = box.eddies.positions
    eps = box.eddies.intensities
    rng = box.rng

    x_range = box.x_lim[2] - box.x_lim[1]
    y_range = box.y_lim[2] - box.y_lim[1]
    z_range = box.z_lim[2] - box.z_lim[1]
    @inbounds for i in axes(pos, 2)
        pos[1, i] = rand(rng) * x_range + box.x_lim[1]
        pos[2, i] = rand(rng) * y_range + box.y_lim[1]
        pos[3, i] = rand(rng) * z_range + box.z_lim[1]

        eps[1, i] = rand(rng, Bool) ? Int8(1) : Int8(-1)
        eps[2, i] = rand(rng, Bool) ? Int8(1) : Int8(-1)
        eps[3, i] = rand(rng, Bool) ? Int8(1) : Int8(-1)
    end

    return box
end




"""
    convect_eddy!(box::VirtualBox, dt::Real)

The eddies are convected, shifted in the `x` direction of a distance `dt * mean_velocity(box.mean_velocity, x1, x2, x3, t)`.\\
If one eddy exits the Virtual Box, it is re-generated randomly inside the Virtual Box.
"""
function convect_eddies!(box::VirtualBox,dt::Real)

    pos = box.eddies.positions
    eps = box.eddies.intensities
    rng = box.rng

    x_min, x_max = box.x_lim
    y_min, y_max = box.y_lim
    z_min, z_max = box.z_lim

    x_range = x_max - x_min
    y_range = y_max - y_min
    z_range = z_max - z_min

   @inbounds for i in axes(pos, 2)
        U = mean_velocity(
            box.mean_velocity,
            pos[1, i], pos[2, i], pos[3, i],
            box.t,
        )
        pos[1, i] += dt * U[1]
        pos[2, i] += dt * U[2]
        pos[3, i] += dt * U[3]

        if pos[1, i] > x_max
            pos[1, i] = rand(rng) * x_range + x_min
            pos[2, i] = rand(rng) * y_range + y_min
            pos[3, i] = rand(rng) * z_range + z_min

            eps[1, i] = rand(rng, Bool) ? Int8(1) : Int8(-1)
            eps[2, i] = rand(rng, Bool) ? Int8(1) : Int8(-1)
            eps[3, i] = rand(rng, Bool) ? Int8(1) : Int8(-1)
        end
    end

    box.t += dt
    return nothing
end