abstract type AbstractMeanVelocity end

struct ConstantMeanVelocity{T} <: AbstractMeanVelocity
    U::T
end
@inline mean_velocity(model::ConstantMeanVelocity, x, t) = model.U
@inline mean_velocity(model::ConstantMeanVelocity, x1, x2, x3, t) = model.U



