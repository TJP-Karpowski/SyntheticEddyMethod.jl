abstract type AbstractMeanVelocity end

struct ConstantMeanVelocity{T,VT<:SVector{3,T}} <: AbstractMeanVelocity
    U::VT
end
@inline mean_velocity(model::ConstantMeanVelocity, x, t) = model.U
@inline mean_velocity(model::ConstantMeanVelocity, x1, x2, x3, t) = model.U
function ConstantMeanVelocity(U::T) where {T} 
    return ConstantMeanVelocity(SVector{3,T}(U, 0.0, 0.0))
    
end


struct InterpolatedChannelMeanVelocity{I,T}  <: AbstractMeanVelocity
    interpolation::I
    delta::T
end

function (profile::InterpolatedChannelMeanVelocity)(y)
    # Assumes channel y ∈ [-δ, δ]
    η = 1 - abs(y / profile.delta)
    η = clamp(η, 0, 1)

    return profile.interpolation(η)
end
function InterpolatedChannelMeanVelocity(delta::T,
                                        y::AbstractVector{T},
                                        u::AbstractVector{T}) where {T}
    @assert length(y) == length(u)
    @assert issorted(y)

    itp = linear_interpolation(y, u; extrapolation_bc = Flat())

    return InterpolatedChannelMeanVelocity{typeof(itp), T}(itp, delta)
end
@inline function mean_velocity(model::InterpolatedChannelMeanVelocity, x1, x2, x3, t)
   return SVector(model(x2), 0.0, 0.0)
end


"""
    StepMeanVelocity

Mean velocity that steps from zero to `U_above` at `y_threshold` in the y direction.
Below the threshold the mean is zero; at or above it the mean is `(U_above, 0, 0)`.
Useful for near-wall regions where the mean velocity is suppressed.
"""
struct StepMeanVelocity{T, VT<:SVector{3,T}} <: AbstractMeanVelocity
    y_threshold::T
    U_above::VT
end

function StepMeanVelocity(y_threshold::T, U_above::T) where {T<:Real}
    return StepMeanVelocity(y_threshold, SVector{3,T}(U_above, zero(T), zero(T)))
end

@inline function mean_velocity(model::StepMeanVelocity, _x1, x2, _x3, _t)
    return x2 < model.y_threshold ? zero(model.U_above) : model.U_above
end
