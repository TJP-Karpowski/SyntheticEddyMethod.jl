
abstract type AbstractReynoldsStress end


"""
    Reynolds_stress_tensor

Struct hosting the Reynolds stress tensor informations
"""
struct ConstantReynoldsStress{T,MT<:AbstractMatrix{T}, VT <: AbstractVector{T}} <: AbstractReynoldsStress
    tensor::MT
    A::MT
    ReL::VT
end


function reynolds_stress_left_vector(R::AbstractMatrix{T}) where {T}
    eig = eigen(Symmetric(R))
    λ = eig.values
    V = eig.vectors

    k = 0.5 * sum(λ)

    λ1 = min(λ[1], 0.5k)
    λ2 = min(λ[2], 0.5k)
    λ3 = min(λ[3], 0.5k)

    a1 = sqrt(max(2 * (k - λ1), 0.0))
    a2 = sqrt(max(2 * (k - λ2), 0.0))
    a3 = sqrt(max(2 * (k - λ3), 0.0))

    return [
        a1 * V[1, 1] + a2 * V[1, 2] + a3 * V[1, 3],
        a1 * V[2, 1] + a2 * V[2, 2] + a3 * V[2, 3],
        a1 * V[3, 1] + a2 * V[3, 2] + a3 * V[3, 3],
    ]
end

function reynolds_stress_left_vector!(Rl::AbstractVector{T}, R::AbstractMatrix{T}) where {T}
    #eig = eigen(Symmetric(R))
    Rs = SMatrix{3,3}(R)
    eig = eigen(Symmetric(Rs))
    λ = eig.values
    V = eig.vectors

    k = 0.5 * sum(λ)

    λ1 = min(λ[1], 0.5k)
    λ2 = min(λ[2], 0.5k)
    λ3 = min(λ[3], 0.5k)

    a1 = sqrt(max(2 * (k - λ1), 0.0))
    a2 = sqrt(max(2 * (k - λ2), 0.0))
    a3 = sqrt(max(2 * (k - λ3), 0.0))

    Rl[1] = a1 * V[1, 1] + a2 * V[1, 2] + a3 * V[1, 3]
    Rl[2] = a1 * V[2, 1] + a2 * V[2, 2] + a3 * V[2, 3]
    Rl[3] = a1 * V[3, 1] + a2 * V[3, 2] + a3 * V[3, 3]
    return nothing
end


function reynolds_stress_left_vector(model, x, y, z, t)
    R = reynolds_stress_tensor(model, x, y, z, t)
    return reynolds_stress_left_vector(R)
end

function reynolds_stress_left_vector!(model, x, y, z, t)
    reynolds_stress_tensor(model, x, y, z, t)
    reynolds_stress_left_vector!(model.ReL, model.tensor)
    return nothing 
end

function ConstantReynoldsStress(R::AbstractMatrix{T}) where {T}
    A = cholesky_decomposition(Matrix{T}(R))
    Rl = reynolds_stress_left_vector(R)
    return ConstantReynoldsStress{T, typeof(Matrix{T}(R)), Vector{T}}(Matrix{T}(R), A, Rl)
end
@inline reynolds_stress_cholesky_decomp(model::ConstantReynoldsStress, x1,x2,x3, t) = model.A
@inline reynolds_stress_tensor(model::ConstantReynoldsStress, x1,x2,x3, t) = model.tensor
@inline reynolds_stress_left_vector(model::ConstantReynoldsStress, x1,x2,x3, t) = model.ReL






struct InterpolatedChannelReynoldsStressTensor{T, VT, MT} <: AbstractReynoldsStress
    y::VT
    values::MT
    tensor::MT
    A::MT
    ReL::VT
    delta::T
end

function InterpolatedChannelReynoldsStressTensor(delta::Real,
                                                 y::AbstractVector,
                                                 values::AbstractMatrix)
    T = promote_type(typeof(float(delta)), eltype(y), eltype(values))

    y_T = collect(T, y)
    values_T = Matrix{T}(values)

    @assert size(values_T, 1) == length(y_T)
    @assert size(values_T, 2) == 6
    @assert issorted(y_T)

    tensor = zeros(T, 3, 3)
    A = zeros(T, 3, 3)
    ReL = zeros(T, 3)

    return InterpolatedChannelReynoldsStressTensor{
        T, typeof(y_T), typeof(values_T)
    }(y_T, values_T, tensor, A, ReL, T(delta))
end

@inline function interpolate_rst_tensor!(R, model::InterpolatedChannelReynoldsStressTensor, η)
    y = model.y
    values = model.values

    if η <= y[1]
        i = 1
        θ = zero(η)
    elseif η >= y[end]
        i = length(y) - 1
        θ = one(η)
    else
        i = searchsortedlast(y, η)
        θ = (η - y[i]) / (y[i + 1] - y[i])
    end

    @inbounds begin
        R[1, 1] = muladd(θ, values[i + 1, 1] - values[i, 1], values[i, 1])
        R[2, 2] = muladd(θ, values[i + 1, 2] - values[i, 2], values[i, 2])
        R[3, 3] = muladd(θ, values[i + 1, 3] - values[i, 3], values[i, 3])

        R[1, 2] = muladd(θ, values[i + 1, 4] - values[i, 4], values[i, 4])
        R[1, 3] = muladd(θ, values[i + 1, 5] - values[i, 5], values[i, 5])
        R[2, 3] = muladd(θ, values[i + 1, 6] - values[i, 6], values[i, 6])
    end

    return R
end

@inline function reynolds_stress_tensor(model::InterpolatedChannelReynoldsStressTensor,
                                                x1, x2, x3, t)
    y = x2
    η = 1 - abs(y / model.delta)
    η = clamp(η, zero(η), one(η))

    interpolate_rst_tensor!(model.tensor, model, η)
    s = sign(y)

    @inbounds begin
        model.tensor[1, 2] *= s
        model.tensor[2, 3] *= s

        model.tensor[2, 1] = model.tensor[1, 2]
        model.tensor[3, 1] = model.tensor[1, 3]
        model.tensor[3, 2] = model.tensor[2, 3]
    end

    return model.tensor
end

@inline function reynolds_stress_cholesky_decomp(model::InterpolatedChannelReynoldsStressTensor,
                                                 x1, x2, x3, t)
    reynolds_stress_tensor(model, x1, x2, x3, t)
    cholesky_decomposition!(model.A, model.tensor)
    return model.A
end
@inline function reynolds_stress_left_vector(model::InterpolatedChannelReynoldsStressTensor,
                                             x1, x2, x3, t)
    reynolds_stress_tensor(model, x1, x2, x3, t)
    reynolds_stress_left_vector!(model.ReL,model.tensor)
    return model.ReL
end