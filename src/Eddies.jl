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
    length_scales::PT
end


function SEMEddies(N::Integer, ::Type{T}=Float64) where {T}
    positions   = Matrix{T}(undef, 3, N)
    intensities = Matrix{Int8}(undef, 3, N)
    length_scales = Matrix{T}(undef, 3, N)
    return SEMEddies{T, typeof(positions), typeof(intensities)}(positions, intensities, length_scales)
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
    t::T
    shape_fun::SF
    V_b::T
    B::T    # precomputed normalization sqrt(V_b / mean(σ³)) / sqrt(N)
    x_lim::NTuple{2,T}
    y_lim::NTuple{2,T}
    z_lim::NTuple{2,T}
    eddies::ED
    rng::RNG
    mean_velocity::MV
    reynolds_stress::RS
end

function _compute_B(V_b::T, eddies::SEMEddies{T}) where {T}
    ls = eddies.length_scales
    N  = size(ls, 2)
    σ_mean = zero(T)
    @inbounds for i in 1:N
        σ_mean += ls[1, i] * ls[2, i] * ls[3, i]
    end
    σ_mean /= N
    return sqrt(V_b / σ_mean) / sqrt(T(N))
end

"""
    recompute_B!(box::VirtualBox)

Recompute and cache `box.B` from the current `length_scales`.
Call this after any operation that modifies eddy sizes.
Standard `convect_eddies!` keeps scales fixed, so it never needs to call this.
Dynamic / learned update functions that mutate scales should call this at the end.
"""
recompute_B!(box::VirtualBox) = (box.B = _compute_B(box.V_b, box.eddies); box)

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
    for i in axes(eddies.length_scales, 2)
        eddies.length_scales[:, i] .= σ
    end

    if reynolds_stress === nothing
        # placeholder identity-based default; probably replaced in higher-level constructor
        Re = Matrix{T}(I, 3, 3)
        reynolds_stress = ConstantReynoldsStress(Re)
    end

    B_val = _compute_B(V_b, eddies)

    box = VirtualBox{
        T,
        typeof(rng),
        typeof(shape_fun),
        typeof(eddies),
        typeof(mean_velocity),
        typeof(reynolds_stress)
    }(
        zero(T),
        shape_fun,
        V_b,
        B_val,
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


"""
    VirtualBox(X, Y, Z, (σ_min, σ_max); n_scales, energy_spectrum, ...)

Multi-scale constructor.  Eddies are split across `n_scales` log-spaced length
scales from `σ_min` to `σ_max`.  The box extents are set by `σ_max`; the number
of eddies at each scale follows the chosen `energy_spectrum`:

| `energy_spectrum` | `N_m` scaling | resulting `E_m` per scale |
|:------------------|:--------------|:--------------------------|
| `:kolmogorov`     | σ_m^{-4/3}   | ∝ σ_m^{5/3} (Kolmogorov inertial range) |
| `:standard`       | σ_m^{-2}     | ∝ σ_m  (original single-scale SEM density) |
| `:uniform`        | σ_m^{-3}     | equal energy per decade    |

The total Reynolds stress is still exactly `reynolds_stress` regardless of choice
because the existing `B = sqrt(V_b/(N·mean(σ³)))` normalization in `compute_uSEM!`
accounts for the mixed-size eddy population automatically.
"""
function VirtualBox(
    X::AbstractVector{T},
    Y::AbstractVector{T},
    Z::AbstractVector{T},
    σ_range::NTuple{2,T};
    n_scales::Int    = 5,
    energy_spectrum::Symbol = :kolmogorov,
    shape_fun        = TentFunction(),
    rng              = Xoshiro(1234),
    mean_velocity    = ConstantMeanVelocity(one(T)),
    reynolds_stress  = nothing,
) where {T<:Real}

    σ_min, σ_max = σ_range
    @assert σ_min > 0 && σ_max > σ_min "σ_range must satisfy 0 < σ_min < σ_max"
    @assert n_scales >= 1

    # Box extents driven by σ_max so every scale fits inside
    x_lim = (X[begin] - σ_max, X[end] + σ_max)
    y_lim = (Y[begin] - σ_max, Y[end] + σ_max)
    z_lim = (Z[begin] - σ_max, Z[end] + σ_max)
    V_b   = (x_lim[2] - x_lim[1]) *
            (y_lim[2] - y_lim[1]) *
            (z_lim[2] - z_lim[1])

    Ly_box = y_lim[2] - y_lim[1]
    Lz_box = z_lim[2] - z_lim[1]

    # Log-spaced scales
    σ_scales = T[σ_min * (σ_max / σ_min)^((m - 1) / max(n_scales - 1, 1))
                 for m in 1:n_scales]

    # Reference eddy count at σ_max from the standard SEM density formula
    N_ref = Ly_box * Lz_box / σ_max^2

    # N_m per scale according to the chosen spectrum
    # The exponent α satisfies: E_m ∝ N_m·σ_m³  →  N_m ∝ σ_m^(target_exp - 3)
    #   :kolmogorov → E_m ∝ σ^(5/3) → N_m ∝ σ^(-4/3)
    #   :standard   → E_m ∝ σ       → N_m ∝ σ^(-2)
    #   :uniform    → E_m = const   → N_m ∝ σ^(-3)
    α = if energy_spectrum == :kolmogorov
            T(4 / 3)
        elseif energy_spectrum == :standard
            T(2)
        elseif energy_spectrum == :uniform
            T(3)
        else
            error("Unknown energy_spectrum $energy_spectrum; use :kolmogorov, :standard, or :uniform")
        end

    N_per_scale = [max(1, Int(round(N_ref * (σ_max / σ_m)^α))) for σ_m in σ_scales]
    N_total     = sum(N_per_scale)

    eddies = SEMEddies(N_total, T)

    # Assign length scales block-by-block
    idx = 1
    for (m, σ_m) in enumerate(σ_scales)
        for _ in 1:N_per_scale[m]
            eddies.length_scales[1, idx] = σ_m
            eddies.length_scales[2, idx] = σ_m
            eddies.length_scales[3, idx] = σ_m
            idx += 1
        end
    end

    if reynolds_stress === nothing
        Re = Matrix{T}(I, 3, 3)
        reynolds_stress = ConstantReynoldsStress(Re)
    end

    B_val = _compute_B(V_b, eddies)

    box = VirtualBox{
        T,
        typeof(rng),
        typeof(shape_fun),
        typeof(eddies),
        typeof(mean_velocity),
        typeof(reynolds_stress)
    }(
        zero(T),
        shape_fun,
        V_b,
        B_val,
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

# 2-arg convenience (no explicit X vector)
function VirtualBox(
    Y::AbstractVector{T},
    Z::AbstractVector{T},
    σ_range::NTuple{2,T};
    n_scales::Int           = 5,
    energy_spectrum::Symbol = :kolmogorov,
    shape_fun               = TentFunction(),
    rng                     = Xoshiro(1234),
    mean_velocity           = ConstantMeanVelocity(one(T)),
    reynolds_stress         = nothing,
) where {T<:Real}
    X = T[zero(T)]
    return VirtualBox(X, Y, Z, σ_range;
                      n_scales=n_scales,
                      energy_spectrum=energy_spectrum,
                      shape_fun=shape_fun,
                      rng=rng,
                      mean_velocity=mean_velocity,
                      reynolds_stress=reynolds_stress)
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